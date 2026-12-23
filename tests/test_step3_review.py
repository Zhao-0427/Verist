"""Synthetic, CPU-only Stage 2.5/4 contracts; no real books or services."""

from contextlib import redirect_stderr, redirect_stdout
from collections import deque
from difflib import SequenceMatcher
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import time
import unittest
from unittest.mock import MagicMock, Mock, patch
import uuid
import zipfile

import anyio
from lxml import etree
import numpy as np

from golden_epub import (CORRECTED, IMAGE_PATH, NS, PLAIN, RESTORED, SECRET,
                         SECRET_PATH, SHARED_PATH, build_epub, xhtml)
from verist.align import align_run
from verist.cli import main
from verist.config import DEFAULTS, canonical_json, load_config
from verist.epub import export_epub, extract_epub, file_sha256, init_run_from_epub
from verist.glossary import list_glossary, mine_glossary
from verist.llm import LlamaServerLLM
from verist.mcp_server import create_server
from verist.review import (STAGE_A_SCHEMA, STAGE_B_SCHEMA, STAGE_C_SCHEMA, CHECKER_SCHEMA, MAKER_SCHEMA, _is_false_cross_paragraph_quote_closure,
                           review_run)
from verist.runtime import PausedError
from verist.store import Store
from verist.triage import export_tasks, run_triage


class FakeLLM:
    """Translate the existing scenario fixtures to explicit A/B/C test replies.

    Production accepts no Maker/Checker fallback. A's request remains blind;
    prepared scenarios determine replies, as with any scripted model fixture.
    """
    model_id = "synthetic-llm"

    def __init__(self, *answers):
        self.answers = deque(answers)
        self.calls = []
        self.proposal = None
        self.checked = None

    def complete_json(self, system_prompt, user_prompt, *, json_schema, **kwargs):
        payload = json.loads(user_prompt)
        self.calls.append((payload, json_schema))
        if json_schema == STAGE_C_SCHEMA:
            checked = self.checked
            good = checked["verdict"] == "APPROVE" and checked["confidence"] >= .80
            return dict(checks=[dict(claim_id="fixture", result="PASS" if good else "FAIL", reason_code="NO_DEFECT")],
                        extra_content_detected=False, factual_drift_detected=not good, unresolved=[])
        answer = self.answers.popleft() if self.answers else None
        if isinstance(answer, Exception):
            raise answer
        if json_schema == STAGE_A_SCHEMA:
            if not isinstance(answer, dict) or "decision" not in answer:
                return answer
            self.proposal = answer
            all_zh = [n for c in [*payload["context_before"], payload, *payload["context_after"]] for n in c["zh_nodes"]]
            node = next((n for n in all_zh if n["node_id"] == answer["target_node_id"]), None)
            keep = answer["decision"] == "KEEP_ORIGINAL" or not answer["new_text"].strip() or (node and node["raw_text"].strip() == answer["new_text"].strip())
            if node and payload["zh_nodes"] and answer["op"] == "replace_text" and _is_false_cross_paragraph_quote_closure(payload, node["raw_text"], answer):
                keep = True
            path = "RESTORE" if answer["category"] == "omission_restore" else "ATOMIC"
            if node:
                changes = [node["raw_text"][a:b] + answer["new_text"][c:d] for tag,a,b,c,d in SequenceMatcher(None,node["raw_text"],answer["new_text"],autojunk=False).get_opcodes() if tag != "equal"]
                if changes and all(not v.strip('「」『』“”‘’') for v in changes): path = "QUOTE"
            if self.answers and isinstance(self.answers[0],dict) and self.answers[0].get("verdict") and (self.answers[0]["verdict"] != "APPROVE" or self.answers[0]["confidence"] < .8):
                path = "HARD_INVERSION"
            refs = payload["en_nodes"] if path in {"RESTORE", "HARD_INVERSION"} and payload["en_nodes"] else [node] if node else []
            ref = refs[0] if refs else None
            source = [dict(side="en" if "en_node_id" in ref else "zh",node_id=ref.get("en_node_id",ref.get("node_id")),
                           start=0,end=len(ref["raw_text"]),exact_text=ref["raw_text"])] if ref else []
            return dict(finding="KEEP_ORIGINAL" if keep else "DEFECT_CONFIRMED",reason_code="NO_DEFECT" if keep else "VERIFIED_LOCAL_CORRECTION",
                repair_path="NONE" if keep else path,claims=[] if keep else [dict(event_id="fixture",source_refs=source,
                    coverage_state="CONFIRMED_MISSING" if path == "RESTORE" else "HARD_FACT_CONFLICT",zh_carriers=[],
                    conflict_type="fixture",target_node_id=answer["target_node_id"],insert_mode=answer["op"])],speaker_transitions=[],unresolved=[])
        if json_schema == STAGE_B_SCHEMA:
            if not isinstance(answer,dict) or "verdict" not in answer:
                return answer
            self.checked = answer
            proposal = self.proposal
            old = next((n["raw_text"] for c in [*payload["context_before"],payload,*payload["context_after"]]
                        for n in c["zh_nodes"] if n["node_id"] == proposal["target_node_id"]), "")
            edits = [dict(start=a,end=b,replacement=proposal["new_text"][c:d],claim_ids=["fixture"])
                     for tag,a,b,c,d in SequenceMatcher(None,old,proposal["new_text"],autojunk=False).get_opcodes() if tag != "equal"] if proposal["op"] == "replace_text" else []
            return {**{k:proposal[k] for k in ("op","category","target_node_id","new_text","reason")},"edits":edits}
        return answer


class FakeEmbedder:
    model_id = "synthetic-ordered-pairs"

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return np.eye(len(texts), dtype=np.float32)


def maker(node_id, text="", *, decision="PROPOSE_PATCH", op="replace_text", category="typo"):
    return dict(decision=decision, op=op, category=category,
                target_node_id=node_id, new_text=text, reason="Synthetic correction")


def checker(verdict="APPROVE", confidence=0.95):
    return dict(verdict=verdict, confidence=confidence, reason="Synthetic comparison")


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1] / ".runtime" / "tests" / (
            "step3-" + uuid.uuid4().hex)
        self.root.mkdir(parents=True)
        self.config_path = self.root / "verist.toml"
        self.config_path.write_text('[paths]\nworkspace_dir = "workspace"\n', encoding="utf-8")
        self.config = load_config(self.config_path)
        self.store = Store(self.config.workspace_dir)
        self.addCleanup(self.store.close)
        # A tripwire prevents accidental subprocess/GPU startup even on regressions.
        for target in ("verist.runtime.subprocess.Popen", "verist.runtime.subprocess.run"):
            guard = patch(target, side_effect=AssertionError("Real process forbidden"))
            guard.start()
            self.addCleanup(guard.stop)

    def book(self, name, blocks):
        return build_epub(self.root / name, overrides={
            SHARED_PATH: xhtml("".join(blocks)), IMAGE_PATH: xhtml(""), SECRET_PATH: xhtml("")})

    def fixture(self, blocks=None, english=None, authorize=True):
        blocks = blocks or [f'<p id="plain">{PLAIN}</p>',
                            '<p id="complex">她讀著<em>古老的書</em>，聽見風聲，於是放下書本慢慢走到了門前。</p>',
                            f'<p id="hidden">{SECRET}</p>']
        self.source = self.book(uuid.uuid4().hex + ".epub", blocks)
        en = self.book(uuid.uuid4().hex + ".epub", [f"<p>{s}</p>" for s in
                       (english or ["A traveller watched the quiet garden."] * len(blocks))])
        self.run = init_run_from_epub(self.store, self.config, self.source, en)["run_id"]
        self.store.save_en_nodes(self.run, [{**n, "en_node_id": n["node_id"]}
                                          for n in extract_epub(en)["nodes"]])
        self.nodes = [n for n in self.store._internal_list_zh_nodes(self.run) if n["raw_text"].strip()]
        self.en = [n for n in self.store._internal_list_en_nodes(self.run) if n["raw_text"].strip()]
        self.alignments = [dict(align_id=f"a{i}", seq=i, relation="1:1",
                               zh_node_ids=[n["node_id"]], en_node_ids=[self.en[i]["en_node_id"]],
                               score=0.99, confidence="high", length_ratio=1.0)
                           for i, n in enumerate(self.nodes)]
        self.store.save_alignments(self.run, self.alignments)
        if authorize:
            self.store.grant_scope(self.run, nodes=",".join(n["node_id"] for n in self.nodes[:-1]))

    def tasks(self, indices):
        self.store.save_triage_items(self.run, [dict(
            task_id=f"t{i}", align_id=self.alignments[i]["align_id"], kind="alignment_drift",
            severity="medium", zh_node_ids=self.alignments[i]["zh_node_ids"],
            en_node_ids=self.alignments[i]["en_node_ids"], metrics={"score": 0.1}) for i in indices])

    def records(self):
        return self.store.list_review_records_internal(self.run)

    def test_grant_all_and_ambiguous_scope_specs(self):
        self.fixture(authorize=False)
        for options in ({}, {"grant_all": False},
                        {"nodes": self.nodes[0]["node_id"], "grant_all": True},
                        {"spine_indices": "0", "grant_all": True},
                        {"nodes": "", "spine_indices": ""},
                        {"nodes": "", "spine_indices": "", "grant_all": True}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "^ERR_SCOPE_SPEC$"):
                self.store.grant_scope(self.run, **options)
        self.assertFalse(self.store.list_authorized_node_ids(self.run))
        result = self.store.grant_scope(self.run, grant_all=True)
        all_ids = {n["node_id"] for n in self.store._internal_list_zh_nodes(self.run)}
        self.assertEqual(result["granted_count"], len(all_ids))
        self.assertEqual(set(self.store.list_authorized_node_ids(self.run)), all_ids)

    def test_empty_scope_and_review_validation_order(self):
        self.fixture(authorize=False)
        self.tasks([0])
        for options, error in (({}, "ERR_SCOPE_EMPTY"), ({"kinds": []}, "ERR_TRIAGE_KIND"),
                               ({"limit": True}, "ERR_TASK_LIMIT")):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, f"^{error}$"):
                review_run(self.store, self.run, llm=FakeLLM(), **options)
        self.store.pause(self.run, "PAUSED_INSUFFICIENT_VRAM", {})
        with self.assertRaisesRegex(ValueError, "^ERR_RUN_PAUSED$"):
            review_run(self.store, self.run, kinds=[], limit=-1)
        with self.assertRaisesRegex(ValueError, "^ERR_RUN_PAUSED$"):
            self.store.mark_reviewed(self.run)
        self.store.resume(self.run, "handoff_external_agent")
        self.store.save_alignments(self.run, [])
        with self.assertRaisesRegex(ValueError, "^ERR_NOT_ALIGNED$"):
            review_run(self.store, self.run, kinds=[], limit=-1)

    def test_keep_original_advances_review_and_preserves_exported(self):
        self.fixture()
        self.tasks([0])
        self.assertEqual(self.store.get_run(self.run)["status"], "SLICED")
        llm = FakeLLM(maker(self.nodes[0]["node_id"], decision="KEEP_ORIGINAL"))
        result = review_run(self.store, self.run, llm=llm)
        self.assertEqual((result["status"], result["approved_patches_count"]), ("PATCHED", 0))
        export_epub(self.store, self.run, "clean", "reviewed.epub")
        self.assertEqual(review_run(self.store, self.run, llm=FakeLLM())["status"], "EXPORTED")
        # A newly discovered task must also preserve EXPORTED when kept unchanged.
        self.tasks([0, 2])
        self.store.grant_scope(self.run, nodes=self.nodes[2]["node_id"])
        result = review_run(self.store, self.run, llm=FakeLLM(
            maker(self.nodes[2]["node_id"], decision="KEEP_ORIGINAL")))
        self.assertEqual(result["status"], "EXPORTED")

    def test_authorized_scope_without_tasks_advances_review(self):
        self.fixture()
        self.tasks([2])
        result = review_run(self.store, self.run, llm=FakeLLM())
        self.assertEqual((result["status"], result["reviewed_count"]), ("PATCHED", 0))

    def test_kinds_filter_export_review_and_invalid_inputs(self):
        self.fixture(["<p>第一段。</p>", "<p>第二段。</p>", "<p>第三段。</p>", "<p>隐藏。</p>"])
        kinds = ["suspected_omission", "surface_anomaly"]
        self.store.save_triage_items(self.run, [dict(
            task_id=f"t{i}", align_id=f"a{i}", kind=kind, severity="medium",
            zh_node_ids=self.alignments[i]["zh_node_ids"],
            en_node_ids=self.alignments[i]["en_node_ids"], metrics={})
            for i, kind in enumerate([*kinds, "alignment_drift"])])
        exported = export_tasks(self.store, self.run, kinds=kinds)
        self.assertEqual([t["kind"] for t in exported["tasks"]], kinds)
        result = review_run(self.store, self.run, kinds=kinds, llm=FakeLLM(*[
            maker(n["node_id"], decision="KEEP_ORIGINAL") for n in self.nodes[:2]]))
        self.assertEqual(result["reviewed_count"], 2)
        self.assertEqual([r["task_id"] for r in self.records()], ["t0", "t1"])
        self.assertEqual(export_tasks(self.store, self.run, kinds=tuple(kinds))["returned_count"], 2)
        for options in ({"kind": kinds[0], "kinds": kinds}, {"kinds": []},
                        {"kinds": "surface_anomaly"}, {"kinds": 1}, {"kinds": {}},
                        {"kinds": ["unknown"]}, {"kinds": [[]]}, {"kind": []}):
            for operation in (export_tasks, review_run):
                with self.subTest(options=options, operation=operation.__name__), \
                        self.assertRaisesRegex(ValueError, "^ERR_TRIAGE_KIND$"):
                    operation(self.store, self.run, **options)

    def test_pending_counts_share_omission_and_payload_scope_guards(self):
        self.fixture()
        omission = dict(align_id="missing", seq=1, relation="1:0", zh_node_ids=[],
                        en_node_ids=[self.en[0]["en_node_id"]], score=0.0,
                        confidence="low", length_ratio=0.0)
        for a in self.alignments[1:]:
            a["seq"] += 1
        self.store.save_alignments(self.run, [self.alignments[0], omission, *self.alignments[1:]])
        self.store.save_triage_items(self.run, [dict(
            task_id=tid, align_id=aid, kind=kind, severity="medium", zh_node_ids=ids,
            en_node_ids=[self.en[0]["en_node_id"]], metrics={})
            for tid, aid, kind, ids in (
                ("done", "a0", "surface_anomaly", [self.nodes[0]["node_id"]]),
                ("omission", "missing", "suspected_omission", []),
                ("hidden", "a2", "surface_anomaly", [self.nodes[2]["node_id"]]),
                ("payload", "a2", "alignment_drift", [self.nodes[0]["node_id"]]))])
        self.store.save_review_record(self.run, dict(task_id="done", engine="external_agent",
                                                    maker_decision="KEEP_ORIGINAL", checker_verdict="SKIPPED"))
        pending = self.store.get_run_overview(self.run)["pending_tasks"]
        self.assertEqual(pending, {"authorized_total": 2, "authorized_pending": 1,
                                  "pending_by_kind": {"suspected_omission": 1},
                                  "hidden_out_of_scope_count": 2})
        exported = export_tasks(self.store, self.run)
        self.assertEqual(exported["total_authorized_tasks"], pending["authorized_total"])
        self.assertEqual(exported["hidden_out_of_scope_count"], pending["hidden_out_of_scope_count"])
        for text in (PLAIN, SECRET, self.nodes[0]["node_id"], "raw_text", "title"):
            self.assertNotIn(text, json.dumps(pending, ensure_ascii=False))
        # Revoking either omission anchor hides the empty-Chinese task too.
        with self.store._db:
            self.store._db.execute("DELETE FROM scope_grants WHERE run_id=? AND node_id=?",
                                   (self.run, self.nodes[1]["node_id"]))
        self.assertEqual(self.store.get_pending_review_summary(self.run), {
            "authorized_total": 1, "authorized_pending": 0, "pending_by_kind": {},
            "hidden_out_of_scope_count": 3})

    def test_legacy_config_defaults_are_read_only_and_review_compatible(self):
        legacy = json.loads(canonical_json(self.config.data))
        del legacy["llm"]
        del legacy["glossary"]
        del legacy["align"]["ctx_size"]
        legacy["align"]["batch_size"] = 7
        snapshot = canonical_json(legacy)
        digest = hashlib.sha256(snapshot.encode("utf-8")).hexdigest()
        self.config = replace(self.config, data=legacy, config_sha256=digest)
        self.fixture()
        self.tasks([0])
        effective = self.store.get_config(self.run)
        self.assertEqual(effective["llm"], DEFAULTS["llm"])
        self.assertEqual(effective["glossary"], DEFAULTS["glossary"])
        self.assertEqual(effective["align"]["ctx_size"], DEFAULTS["align"]["ctx_size"])
        self.assertEqual(effective["align"]["batch_size"], 7)
        effective["llm"]["max_tokens"] = 1
        self.assertEqual(self.store.get_config(self.run)["llm"]["max_tokens"],
                         DEFAULTS["llm"]["max_tokens"])
        llm = FakeLLM(maker(self.nodes[0]["node_id"], decision="KEEP_ORIGINAL"))
        with patch("verist.review.Path.is_file", return_value=True), \
                patch("verist.review.LlamaServerLLM") as server:
            server.return_value.__enter__.return_value = llm
            result = review_run(self.store, self.run, free_vram_mb=100000)
        self.assertEqual(result["reviewed_count"], 1)
        server.assert_called_once_with(self.config.data["tools"]["llama_server"], **DEFAULTS["llm"])
        row = self.store._db.execute("SELECT config_json,config_sha256 FROM runs WHERE run_id=?",
                                     (self.run,)).fetchone()
        self.assertEqual(tuple(row), (snapshot, digest))

    def test_response_errors_are_isolated_and_metrics_reach_both_models(self):
        for failure in (ValueError("ERR_LLM_RESPONSE"), {}):
            with self.subTest(failure=failure):
                self.fixture([f'<p>{PLAIN}</p>'] * 4)
                self.tasks([0, 1, 2])
                llm = FakeLLM(failure, maker(self.nodes[1]["node_id"], CORRECTED), failure,
                              maker(self.nodes[2]["node_id"], CORRECTED), checker())
                result = review_run(self.store, self.run, llm=llm)
                self.assertEqual(result["reviewed_count"], 3)
                self.assertEqual(result["approved_patches_count"], 1)
                self.assertEqual([(r["maker_decision"], r["checker_verdict"],
                                   r["rejection_code"], r["patch_id"]) for r in self.records()],
                                 [("LLM_ERROR", "SKIPPED", "ERR_LLM_RESPONSE", None),
                                  ("PROPOSE_PATCH", "LLM_ERROR", "ERR_LLM_RESPONSE", None),
                                  ("PROPOSE_PATCH", "APPROVED", None, "rev_t2")])
                self.assertEqual([schema for _, schema in llm.calls],
                                 [STAGE_A_SCHEMA, STAGE_A_SCHEMA, STAGE_B_SCHEMA,
                                  STAGE_A_SCHEMA, STAGE_B_SCHEMA])
                for payload, _ in llm.calls:
                    self.assertEqual(payload["metrics"], {"score": 0.1})
                self.assertEqual(review_run(self.store, self.run, llm=llm), result)
                self.assertEqual(len(llm.calls), 5)

    def test_partial_legacy_llm_config_is_completed_without_rewriting_snapshot(self):
        legacy = json.loads(canonical_json(self.config.data))
        legacy["llm"] = {"ctx_size": 4096, "max_tokens": 1024, "temperature": 0.0,
                         "reasoning_budget": -1, "model_path": "legacy.gguf"}
        snapshot = canonical_json(legacy)
        digest = hashlib.sha256(snapshot.encode("utf-8")).hexdigest()
        self.config = replace(self.config, data=legacy, config_sha256=digest)
        self.fixture()
        effective = self.store.get_config(self.run)
        self.assertEqual(effective["llm"], {**DEFAULTS["llm"], **legacy["llm"]})
        self.assertEqual(effective["llm"]["flash_attn"], "on")
        effective["llm"]["flash_attn"] = "off"
        self.assertEqual(self.store.get_config(self.run)["llm"]["flash_attn"], "on")
        row = self.store._db.execute("SELECT config_json,config_sha256 FROM runs WHERE run_id=?",
                                     (self.run,)).fetchone()
        self.assertEqual(tuple(row), (snapshot, digest))

    def test_example_config_matches_key_defaults(self):
        config = load_config(Path(__file__).resolve().parents[1] / "verist.example.toml")
        self.assertEqual(config.data["vram"], DEFAULTS["vram"])
        self.assertEqual(config.data["llm"].keys(), DEFAULTS["llm"].keys())
        for key, value in DEFAULTS["llm"].items():
            with self.subTest(key=key):
                expected = str(Path(value).resolve()) if key == "model_path" else value
                self.assertEqual(config.data["llm"][key], expected)

    def test_non_response_llm_errors_still_fail_fast(self):
        for code in ("ERR_LLM_CONFIG", "ERR_LLM_START", "ERR_LLM_NOT_RUNNING", "ERR_LLM_REQUEST"):
            for stage in ("maker", "checker"):
                with self.subTest(code=code, stage=stage):
                    self.fixture([f'<p>{PLAIN}</p>'] * 3)
                    self.tasks([0, 1])
                    answers = [ValueError(code)]
                    if stage == "checker":
                        answers.insert(0, maker(self.nodes[0]["node_id"], CORRECTED))
                    llm = FakeLLM(*answers)
                    with self.assertRaisesRegex(ValueError, f"^{code}$"):
                        review_run(self.store, self.run, llm=llm)
                    self.assertEqual(len(llm.calls), len(answers))
                    self.assertEqual(self.records(), [])

    def test_g05_g06_g07_mined_variant_precision_and_shift(self):
        for preferred, variant, background_only, keep in (
                ("甲乙丙丁戊", "乙丙丁戊己", 0, False),
                ("艾莉琳", "艾莉玲", 5, False),
                ("艾莉琳", "艾莉玲", 4, True)):
            with self.subTest(variant=variant, background_only=background_only):
                texts = [preferred + "（Aelin）", preferred, preferred] + [variant] * (1 + background_only)
                self.fixture([f"<p>{t}</p>" for t in texts],
                             ["Aelin waits."] * 4 + ["no name."] * background_only, authorize=False)
                self.store.grant_scope(self.run, grant_all=True)
                mine_glossary(self.store, self.run)
                term, = self.store.list_glossary_terms_internal(self.run)
                self.assertEqual(term["preferred_zh"], preferred)
                self.assertEqual(variant in term["variants"], keep)
                if keep:
                    run_triage(self.store, self.run)
                    alerts = [t["anchor_zh_node_id"] for t in export_tasks(self.store, self.run)["tasks"]
                              if t["metrics"]["subkind"] == "glossary_variant"]
                    self.assertEqual(alerts, [self.nodes[3]["node_id"]])

    def test_r01_r02_g10_mixed_xhtml_filters_only_narrative_checks(self):
        self.fixture(["<h2>术语表</h2>", "<p>名称：艾莉玲а的的�」</p>",
                      '<p class="footnote">脚注</p>', "<p>版权所有 ISBN</p>",
                      "<figcaption>图记</figcaption>", "<nav><p>索引</p></nav>",
                      "<blockquote>题词</blockquote>",
                      "<p>艾莉玲推开院门，望见远处的树影，随后慢慢走到了桥边。</p>",
                      "<p>她听见门外传来轻轻的脚步声，于是放下书本走到窗前。</p>"],
                     ["Aelin waits."] * 9, authorize=False)
        self.store.grant_scope(self.run, grant_all=True)
        self.store.save_alignments(self.run, [dict(a, confidence="low", score=0.1) for a in self.alignments])
        ids = [n["node_id"] for n in self.nodes]
        self.store.save_glossary_terms(self.run, [dict(term_id="a", en_term="Aelin", preferred_zh="艾莉琳",
            source="inline_bilingual", en_count=5, zh_match_count=4, consensus_ratio=0.8,
            variants=["艾莉玲"], evidence_node_ids=[ids[1]])])
        summary = run_triage(self.store, self.run)
        self.assertEqual(summary["diagnostics"]["non_narrative_drift"], 6)
        tasks = export_tasks(self.store, self.run)["tasks"]
        self.assertEqual({t["anchor_zh_node_id"] for t in tasks if t["kind"] == "alignment_drift"},
                         set(ids[6:]))
        self.assertEqual([t["anchor_zh_node_id"] for t in tasks if t["metrics"]["subkind"] == "glossary_variant"],
                         [ids[7]])
        self.assertEqual({t["metrics"]["subkind"] for t in tasks if t["anchor_zh_node_id"] == ids[1]},
                         {"foreign_script_contamination", "unsafe_characters", "adjacent_duplicate", "quote_structure"})

    def test_glossary_promotes_maximal_span_without_absorbing_neighbors(self):
        for neighbor_count in (20, 70):
            with self.subTest(neighbor_count=neighbor_count):
                texts = (["長街瑞歐汀。"] * neighbor_count
                         + ["瑞歐汀。"] * (98 - neighbor_count) + ["歐汀。", "異名。"])
                self.fixture([f"<p>{s}</p>" for s in texts], ["Rioting waits."] * 100,
                             authorize=False)
                mine_glossary(self.store, self.run)
                term, = self.store.list_glossary_terms_internal(self.run)
                self.assertEqual(term["preferred_zh"], "瑞歐汀")
                self.assertEqual(term["source"], "majority_consensus")
                self.assertEqual(term["zh_match_count"], 98)
                self.assertEqual(term["consensus_ratio"], 0.98)

    def test_glossary_rejects_incidental_names_but_preserves_rare_aliases_and_anchors(self):
        # Pulling has only incidental support; Aldren and its rare alias share
        # a real translation, while the explicit anchor remains authoritative.
        texts = (["奧德倫。"] * 100 + ["莉薇娜。"] * 3 + ["奧德倫（Warden）"])
        english = (["Pulling stops."] * 3 + ["Warden waits."] * 3
                   + ["Alder waits."] * 6 + ["Aldren waits."] * 88
                   + ["Livana waits."] * 3 + ["Aldren waits."])
        self.fixture([f"<p>{s}</p>" for s in texts], english, authorize=False)
        mine_glossary(self.store, self.run)
        terms = {t["en_term"]: t for t in self.store.list_glossary_terms_internal(self.run)}
        self.assertNotIn("Pulling", terms)
        for name in ("Aldren", "Alder"):
            self.assertEqual(terms[name]["preferred_zh"], "奧德倫")
            self.assertEqual(terms[name]["source"], "majority_consensus")
        self.assertEqual(terms["Livana"]["preferred_zh"], "莉薇娜")
        self.assertEqual(terms["Warden"]["preferred_zh"], "奧德倫")
        self.assertEqual(terms["Warden"]["source"], "inline_bilingual")

    def test_glossary_consensus_anchors_variants_and_node_scope(self):
        texts = ["艾莉琳。", "艾莉琳！", "艾莉琳？", "艾麗琳。", "布莉娜（Brina）",
                 "布琳娜。", "布琳娜！", "布琳娜？", "辛德 Cinder", "幽影（Veiled）"]
        self.fixture([f"<p>{s}</p>" for s in texts],
                     ["Aelin waits."] * 4 + ["Brina waits."] * 4 + ["Cinder waits.", "Veiled waits."],
                     authorize=False)
        summary = mine_glossary(self.store, self.run)
        terms = {t["en_term"]: t for t in self.store.list_glossary_terms_internal(self.run)}
        self.assertEqual(set(terms), {"Aelin", "Brina", "Cinder", "Veiled"})
        self.assertEqual((terms["Aelin"]["preferred_zh"], terms["Aelin"]["source"]),
                         ("艾莉琳", "majority_consensus"))
        self.assertAlmostEqual(terms["Aelin"]["consensus_ratio"], 0.75)
        self.assertIn("艾麗琳", terms["Aelin"]["variants"])
        for term, preferred in (("Brina", "布莉娜"), ("Cinder", "辛德")):
            self.assertEqual((terms[term]["preferred_zh"], terms[term]["source"]),
                             (preferred, "inline_bilingual"))
        self.assertIn("布琳娜", terms["Brina"]["variants"])
        self.assertEqual(summary["hidden_out_of_scope_count"], 4)
        allowed = {self.nodes[i]["node_id"] for i in (0, 4, 8)}
        self.store.grant_scope(self.run, nodes=",".join(allowed))
        visible = list_glossary(self.store, self.run)
        self.assertEqual(visible["hidden_out_of_scope_count"], 1)
        self.assertEqual(visible["returned_count"], 3)
        for term in visible["terms"]:
            self.assertTrue(set(term["evidence_node_ids"]) <= allowed)
        self.tasks([0, 9])
        exported = export_tasks(self.store, self.run)
        self.assertEqual(exported["hidden_out_of_scope_count"], 1)
        self.assertEqual([t["en_term"] for t in exported["tasks"][0]["matched_glossary"]], ["Aelin"])
        for result in (visible, exported):
            for hidden in ("Veiled", "幽影", self.nodes[9]["node_id"]):
                self.assertNotIn(hidden, json.dumps(result, ensure_ascii=False))

    def test_nested_continuous_quotes_and_real_missing_quotes(self):
        texts = ["「『第一封信……", "「『第二封信。』」", "「『真正缺少結尾", "普通段落。"]
        self.fixture([f"<p>{s}</p>" for s in texts])
        run_triage(self.store, self.run)
        rows = self.store._db.execute("SELECT align_id,metrics_json FROM triage_items WHERE run_id=? "
                                      "AND kind='surface_anomaly'", (self.run,)).fetchall()
        anomalies = {r["align_id"]: json.loads(r["metrics_json"]) for r in rows}
        self.assertNotIn("a0", anomalies)
        self.assertNotIn("a1", anomalies)
        self.assertTrue(anomalies["a2"]["depends_on_unknown"])

    def test_extreme_length_imbalance_ignores_high_alignment_confidence(self):
        self.fixture([f"<p>{s}</p>" for s in ("文" * 95, "文" * 116, "文" * 20, "尾聲。")],
                     ["e" * 400, "e" * 423, "e" * 823, "e" * 199])
        self.alignments[0].update(relation="2:1", score=0.6263,
                                 en_node_ids=[n["en_node_id"] for n in self.en[:2]])
        self.alignments[1]["en_node_ids"] = [self.en[2]["en_node_id"]]
        self.alignments[2]["en_node_ids"] = [self.en[3]["en_node_id"]]
        for score in (0.6263, 0.99):
            with self.subTest(score=score):
                self.alignments[0]["score"] = score
                self.store.save_alignments(self.run, self.alignments[:3])
                run_triage(self.store, self.run)
                omissions = [r[0] for r in self.store._db.execute(
                    "SELECT align_id FROM triage_items WHERE run_id=? AND kind='suspected_omission'",
                    (self.run,))]
                self.assertEqual(omissions, ["a0"])

    def test_cross_paragraph_closures_rejected_before_checker(self):
        for first, following, english in (
                ("“第一段……", "“第二段。”", ['First.', 'Second.', 'End.']),
                ("「第一段……", "「第二段。」", ['First.', 'Second.', 'End.']),
                ("「『第一段……", "「第二段。』」", ['First.', 'Second.', 'End.']),
                ("「第一段……", "第二段。」", ['"First.', '"Second."', 'End.'])):
            with self.subTest(first=first, english=english):
                self.fixture([f"<p>{s}</p>" for s in (first, following, "尾聲。")], english)
                self.tasks([0])  # Alignment drift can reach Stage 4 despite balanced dialogue.
                closer = '”' if first.startswith('“') else '』」' if first.startswith('「『') else '」'
                llm = FakeLLM(maker(self.nodes[0]["node_id"], first + closer))
                review_run(self.store, self.run, llm=llm)
                self.assertEqual(len(llm.calls), 1)
                record = self.records()[0]
                self.assertEqual(record["maker_decision"], "KEEP_ORIGINAL")
                self.assertEqual(record["checker_verdict"], "SKIPPED")
                self.assertIsNone(record["rejection_code"])
                self.assertEqual(self.store.query_report(self.run)["patches"], [])

    def test_closure_within_split_alignment_rejected_before_checker(self):
        first = "「第一部分，"
        self.fixture([f"<p>{s}</p>" for s in (first, "第二部分。」", "尾聲。")])
        self.alignments[0].update(relation="1:2", zh_node_ids=[n["node_id"] for n in self.nodes[:2]])
        self.store.save_alignments(self.run, [self.alignments[0], self.alignments[2]])
        self.tasks([0])
        llm = FakeLLM(maker(self.nodes[0]["node_id"], first + "」"))
        review_run(self.store, self.run, llm=llm)
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(self.records()[0]["outcome"], "KEEP_ORIGINAL")

    def test_true_missing_closure_reaches_checker_and_patch_store(self):
        for first, closer in (("「真正缺少結尾。", "」"), ("“真正缺少結尾。", "”")):
            with self.subTest(first=first):
                self.fixture([f"<p>{s}</p>" for s in (first, "他轉身答道：「另一位說話者。」", "尾聲。")],
                             ['"Complete dialogue."', '"Another speaker."', 'End.'])
                self.store.grant_scope(self.run, grant_all=True)
                run_triage(self.store, self.run)
                llm = FakeLLM(maker(self.nodes[0]["node_id"], first + closer), checker())
                result = review_run(self.store, self.run, llm=llm)
                self.assertEqual(len(llm.calls), 2)
                self.assertEqual(result["approved_patches_count"], 1)
                self.assertEqual(self.records()[0]["checker_verdict"], "APPROVED")
                self.assertEqual(self.store.query_report(self.run)["patches"][0]["new_text"], first + closer)

    def test_cross_paragraph_guard_leaves_other_edits_and_respects_nearest_node(self):
        first = "「第一段……"
        task = {"zh_nodes": [{"node_id": "target", "raw_text": first}], "en_nodes": [],
                "context_after": [{"zh_nodes": [{"raw_text": "  "}, {"raw_text": "「續段。」"}],
                                   "en_nodes": []}]}
        for text, op in ((first, "replace_text"), (first + "』", "replace_text"),
                         (first + "補充。」", "replace_text"),
                         ("「改寫第一段……」", "replace_text"), (first + "」", "insert_after")):
            with self.subTest(text=text, op=op):
                self.assertFalse(_is_false_cross_paragraph_quote_closure(
                    task, first, maker("target", text, op=op)))
        task["zh_nodes"].append({"node_id": "next", "raw_text": "普通敘述。"})
        self.assertFalse(_is_false_cross_paragraph_quote_closure(task, first, maker("target", first + "」")))

    def test_fake_embedder_public_alignment_entry(self):
        self.fixture(["<p>風聲。</p>", "<p>燈光。</p>", "<p>長廊。</p>"],
                     ["Wind.", "Light.", "Hall."])
        worker = FakeEmbedder()
        result = align_run(self.store, self.run, embedder=worker)
        self.assertEqual(result["by_relation"], {"1:1": 3})
        self.assertEqual(len(worker.calls), 2)

    def test_vram_pause_precedes_file_checks_and_both_resume_actions(self):
        self.fixture()
        self.tasks([0])
        with patch("verist.review.Path.is_file", side_effect=AssertionError("Premature file check")):
            for action in ("handoff_external_agent", "retry_local_llm"):
                with self.assertRaises(PausedError) as raised:
                    review_run(self.store, self.run, free_vram_mb=0)
                self.assertEqual(raised.exception.code, "PAUSED_INSUFFICIENT_VRAM")
                self.assertEqual(raised.exception.state["diagnostics"]["free_vram_mb"], 0)
                self.assertGreater(raised.exception.state["diagnostics"]["estimated_vram_mb"], 0)
                self.store.resume(self.run, action)
                self.assertIsNone(self.store.get_pause(self.run))
        llm = FakeLLM(maker(self.nodes[0]["node_id"], decision="KEEP_ORIGINAL"))
        self.assertEqual(review_run(self.store, self.run, llm=llm)["reviewed_count"], 1)

    def test_unauthorized_tasks_never_reach_llm_and_keep_skips_checker(self):
        self.fixture()
        self.tasks([0, 2])
        llm = FakeLLM(maker(self.nodes[0]["node_id"], decision="KEEP_ORIGINAL"))
        result = review_run(self.store, self.run, llm=llm)
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(result["reviewed_count"], 1)
        self.assertEqual(self.records()[0]["checker_verdict"], "SKIPPED")
        self.assertNotIn(SECRET, json.dumps(llm.calls, ensure_ascii=False))
        self.assertNotIn(self.nodes[2]["node_id"], json.dumps(llm.calls))

    def test_complex_markup_skips_llm_but_omission_insertion_is_allowed(self):
        self.fixture()
        # The omission follows a complex anchor and precedes another authorized node.
        self.store.grant_scope(self.run, nodes=self.nodes[2]["node_id"])
        omission = dict(align_id="missing", seq=2, relation="1:0", zh_node_ids=[],
                        en_node_ids=[self.en[0]["en_node_id"]], score=0.0,
                        confidence="low", length_ratio=0.0)
        self.alignments[2]["seq"] = 3
        self.alignments.insert(2, omission)
        self.store.save_alignments(self.run, self.alignments)
        self.tasks([1, 2])
        llm = FakeLLM(maker(self.nodes[1]["node_id"], RESTORED,
                            op="insert_after", category="omission_restore"), checker())
        review_run(self.store, self.run, llm=llm)
        self.assertEqual(len(llm.calls), 3)
        self.assertEqual([r["checker_verdict"] for r in self.records()],
                         ["SKIPPED_COMPLEX_MARKUP", "APPROVED"])
        self.assertEqual(llm.calls[0][0]["relation"], "1:0")

    def test_checker_rejection_and_low_confidence_never_store_patches(self):
        for verdict, confidence in (("REJECT_KEEP_ORIGINAL", 0.99), ("APPROVE", 0.79)):
            with self.subTest(verdict=verdict, confidence=confidence):
                self.fixture()
                self.tasks([0])
                llm = FakeLLM(maker(self.nodes[0]["node_id"], CORRECTED), checker(verdict, confidence))
                review_run(self.store, self.run, llm=llm)
                self.assertEqual(len(llm.calls), 3)
                self.assertEqual(self.records()[0]["outcome"], "NEEDS_HUMAN_REVIEW")
                self.assertEqual(self.store.query_report(self.run)["patches"], [])

    def test_patch_hard_guards_override_maker_and_checker(self):
        for text, category, code in (
                ("以下是修正內容。", "omission_restore", "ERR_AI_CHATTER_DETECTED"),
                (PLAIN.replace("這", "这"), "omission_restore", "ERR_SCRIPT_MISMATCH"),
                ("完全不同的故事與場景。", "typo", "ERR_EXCESSIVE_REWRITE")):
            with self.subTest(code=code):
                self.fixture()
                self.tasks([0])
                llm = FakeLLM(maker(self.nodes[0]["node_id"], text, category=category), checker())
                review_run(self.store, self.run, llm=llm)
                self.assertEqual(len(llm.calls), 2)
                self.assertEqual(self.records()[0]["checker_verdict"], "GUARD_REJECTED")
                self.assertEqual(self.records()[0]["rejection_code"], code)
                self.assertEqual(self.store.query_report(self.run)["patches"], [])

    def test_approved_patch_dual_exports_and_idempotent_continuation(self):
        for op, category, text in (("insert_after", "omission_restore", RESTORED),
                                   ("replace_text", "omission_restore", PLAIN + RESTORED),
                                   ("replace_text", "typo", CORRECTED)):
            with self.subTest(op=op, category=category):
                self.fixture()
                if op == "insert_after":
                    self.alignments[0].update(relation="2:1",
                        en_node_ids=[n["en_node_id"] for n in self.en[:2]])
                    self.store.save_alignments(self.run, [self.alignments[0], self.alignments[2]])
                self.tasks([0])
                before = file_sha256(self.source)
                llm = FakeLLM(maker(self.nodes[0]["node_id"], text, op=op, category=category),
                              checker(confidence=0.80))
                first = review_run(self.store, self.run, llm=llm)
                self.assertEqual(first["approved_patches_count"], 1)
                saved = self.records()
                self.assertEqual(review_run(self.store, self.run, llm=llm), first)
                self.assertEqual(self.records(), saved)
                self.assertEqual(len(llm.calls), 3 if category == "omission_restore" else 2)
                self.assertEqual([schema for _, schema in llm.calls], [STAGE_A_SCHEMA, STAGE_B_SCHEMA, STAGE_C_SCHEMA] if category == "omission_restore" else [STAGE_A_SCHEMA, STAGE_B_SCHEMA])
                markers = {}
                for mode in ("marked", "clean"):
                    result = export_epub(self.store, self.run, mode, uuid.uuid4().hex + ".epub")
                    self.assertEqual(result["applied_patch_count"], 1)
                    with zipfile.ZipFile(self.source) as original, zipfile.ZipFile(result["output_path"]) as out:
                        tree = etree.fromstring(out.read(SHARED_PATH))
                        anchor = tree.xpath('//x:p[@id="plain"]', namespaces=NS)[0]
                        changed = anchor.getnext() if op == "insert_after" else anchor
                        self.assertEqual("".join(changed.itertext()), text)
                        if op == "insert_after":
                            self.assertEqual(anchor.text, PLAIN)
                        markers[mode] = "verist-restored" in (changed.get("class") or "")
                        self.assertEqual(set(out.namelist()), set(original.namelist()))
                        for name in original.namelist():
                            if name != SHARED_PATH and name in out.namelist():
                                self.assertEqual(out.read(name), original.read(name), name)
                        # Protected inline elements and unapproved content survive the rewritten entry.
                        self.assertEqual(etree.tostring(tree.xpath('//x:p[@id="complex"]', namespaces=NS)[0]),
                                         etree.tostring(etree.fromstring(original.read(SHARED_PATH)).xpath(
                                             '//x:p[@id="complex"]', namespaces=NS)[0]))
                        self.assertEqual(tree.xpath('//x:p[@id="hidden"]/text()', namespaces=NS), [SECRET])
                self.assertEqual(file_sha256(self.source), before)
                self.assertEqual(markers, {"marked": category == "omission_restore", "clean": False})

    def test_insert_relation_and_category_guards_precede_checker(self):
        for relation, category in (("1:1", "omission_restore"), ("1:2", "omission_restore"),
                                   ("0:1", "omission_restore"), ("2:1", "proper_noun")):
            with self.subTest(relation=relation, category=category):
                self.fixture()
                self.alignments[0]["relation"] = relation
                self.store.save_alignments(self.run, self.alignments)
                self.tasks([0])
                llm = FakeLLM(maker(self.nodes[0]["node_id"], RESTORED,
                                    op="insert_after", category=category))
                review_run(self.store, self.run, llm=llm)
                self.assertEqual(len(llm.calls), 1)
                self.assertEqual(self.records()[0]["checker_verdict"], "GUARD_REJECTED")
                self.assertEqual(self.records()[0]["reason_code"], "CONFLICTING_EVIDENCE")

    def test_omission_heading_and_wrong_task_anchors_are_rejected(self):
        for relation, op, target_index, expected in (
                ("1:1", "replace_text", 0, "ERR_INVALID_INSERT_ANCHOR"),
                ("2:1", "insert_after", 0, "ERR_INVALID_INSERT_ANCHOR"),
                ("2:1", "insert_after", 1, "ERR_NODE_NOT_FOUND"),
                ("1:0", "insert_after", 1, "ERR_NODE_NOT_FOUND"),
                ("1:0", "insert_after", 0, "ERR_INVALID_INSERT_ANCHOR")):
            with self.subTest(relation=relation, op=op, target_index=target_index):
                first = ("<p>合成正文。</p>" if relation == "2:1" and target_index == 1
                         else "<h1>合成標題</h1>")
                self.fixture([first, "<p>下一段正文。</p>", "<p>尾聲。</p>"])
                a = self.alignments[0]
                a["relation"] = relation
                if relation == "1:0":
                    # Empty-Chinese task anchored after the heading, before authorized body.
                    a.update(zh_node_ids=[], seq=1, align_id="missing")
                    heading = {**self.alignments[1], "align_id": "heading", "seq": 0,
                               "zh_node_ids": [self.nodes[0]["node_id"]]}
                    self.alignments = [a, self.alignments[1], self.alignments[2]]
                    self.store.save_alignments(self.run, [heading, a, {**self.alignments[1], "seq": 2}])
                else:
                    self.store.save_alignments(self.run, self.alignments)
                self.tasks([0])
                old = self.nodes[target_index]["raw_text"]
                llm = FakeLLM(maker(self.nodes[target_index]["node_id"], old + RESTORED,
                                    op=op, category="omission_restore"))
                review_run(self.store, self.run, llm=llm)
                self.assertEqual(len(llm.calls), 1)
                self.assertEqual(self.records()[0]["reason_code"], "CONFLICTING_EVIDENCE")

    def test_cli_three_commands_and_real_pause_path(self):
        self.fixture()
        self.tasks([0])
        def cli(command, *extra):
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                status = main([command, "--config", str(self.config_path), "--run-id", self.run, *extra])
            return status, json.loads(stdout.getvalue() or stderr.getvalue())
        self.assertEqual(cli("mine-glossary")[0], 0)
        status, result = cli("list-glossary", "--variants-only", "--limit", "1")
        self.assertEqual((status, result["returned_count"]), (0, 0))
        with patch("verist.runtime.query_free_vram_mb", return_value=0):
            status, result = cli("review", "--kind", "alignment_drift", "--limit", "1")
        self.assertEqual(status, 2)
        self.assertTrue(result["paused"])
        self.assertEqual(self.store.get_run(self.run)["status"], "PAUSED_INSUFFICIENT_VRAM")
        self.assertNotIn(SECRET, json.dumps(result))

    def test_mcp_new_tools_annotations_background_pause_and_sanitization(self):
        self.fixture()
        self.tasks([0])
        server = create_server(self.config_path)
        tools = server.verist_tools
        async def annotations():
            listed = {t.name: t for t in await server.list_tools()}
            self.assertEqual(len(listed), 18)
            for name, readonly in (("verist_list_glossary", True), ("verist_review_summary", True),
                                   ("verist_mine_glossary", False), ("verist_start_review", False)):
                self.assertEqual(listed[name].annotations.read_only_hint, readonly)
        anyio.run(annotations)
        self.assertNotIn("error", tools["verist_mine_glossary"](self.run))
        self.assertEqual(tools["verist_list_glossary"](self.run)["returned_count"], 0)
        self.assertEqual(tools["verist_review_summary"](self.run)["reviewed_count"], 0)
        def wait(job):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                result = tools["verist_job_status"](job["job_id"])
                if result["status"] not in ("PENDING", "RUNNING"):
                    return result
                time.sleep(0.01)
            self.fail("Review job did not finish")
        with patch("verist.runtime.query_free_vram_mb", return_value=0):
            job = tools["verist_start_review"](self.run)
            self.assertEqual(job["status"], "PENDING")
            result = wait(job)
        self.assertEqual((result["status"], result["error_code"]),
                         ("PAUSED", "PAUSED_INSUFFICIENT_VRAM"))
        tools["verist_resume_pause"](self.run, "retry_local_llm")
        with patch("verist.mcp_server.review_run", side_effect=RuntimeError(SECRET)):
            result = wait(tools["verist_start_review"](self.run))
        self.assertEqual((result["status"], result["error_code"]), ("FAILED", "ERR_INTERNAL"))
        self.assertNotIn(SECRET, json.dumps(result))
        self.assertNotIn("Traceback", json.dumps(result))

    def test_llm_flash_attention_validation_and_defaults(self):
        for value in ("on", "off", "auto"):
            with self.subTest(value=value):
                self.assertEqual(LlamaServerLLM("server", "model", flash_attn=value).flash_attn,
                                 value)
        for value in ("ON", "", "invalid", None, True, 1, [], {}):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "^ERR_LLM_CONFIG$"):
                    LlamaServerLLM("server", "model", flash_attn=value)
        client = LlamaServerLLM("server", "model")
        for key in DEFAULTS["llm"].keys() - {"model_path"}:
            self.assertEqual(getattr(client, key), DEFAULTS["llm"][key])

    def test_llm_launch_flash_attention_and_cleanup_on_success_or_assignment_failure(self):
        for assignment_fails in (False, True):
            with self.subTest(assignment_fails=assignment_fails), \
                    patch("verist.llm.subprocess.Popen") as popen, \
                    patch("verist.llm._WindowsJobObject") as job_class, \
                    patch("verist.llm.socket.socket") as listener, \
                    patch("verist.llm.ctypes.WinDLL", create=True) as dll:
                process, job = popen.return_value, job_class.return_value
                process.poll.return_value = None
                process._handle = 123
                listener.return_value.__enter__.return_value.getsockname.return_value = (
                    "127.0.0.1", 12345)
                dll.return_value.NtResumeProcess.return_value = 0
                client = LlamaServerLLM("server", "model")
                client._http = MagicMock()
                client._http.open.return_value.__enter__.return_value.status = 200
                if assignment_fails:
                    job.assign.side_effect = OSError(SECRET)
                    with self.assertRaisesRegex(ValueError, "^ERR_LLM_START$"):
                        client.__enter__()
                else:
                    with client as running:
                        self.assertIs(running, client)
                args = popen.call_args.args[0]
                self.assertEqual(args[args.index("-fa"):args.index("-fa") + 2], ["-fa", "on"])
                self.assertEqual(args[args.index("--ctx-size") + 1], "16384")
                self.assertEqual(args[args.index("--reasoning-budget") + 1], "3072")
                self.assertEqual(args[args.index("--fit") + 1], "on")
                self.assertNotIn("-ngl", args)
                for flag in ("-ctk", "-ctv"):
                    self.assertEqual(args[args.index(flag) + 1], "q8_0")
                job.assign.assert_called_once_with(process)
                job.close.assert_called_once_with()
                process.terminate.assert_called_once_with()
                process.wait.assert_called_once_with(timeout=5)
                self.assertIsNone(client._process)
                self.assertIsNone(client._job)

    def test_llm_fit_off_and_empty_caches(self):
        with patch("verist.llm.subprocess.Popen") as popen, \
                patch("verist.llm._WindowsJobObject"), \
                patch("verist.llm.socket.socket"), \
                patch("verist.llm.ctypes.WinDLL", create=True) as dll:
            popen.return_value.poll.return_value=None
            popen.return_value._handle=123
            dll.return_value.NtResumeProcess.return_value=0
            client=LlamaServerLLM("server","model",fit="off",cache_type_k="",cache_type_v="")
            client._http=MagicMock()
            client._http.open.return_value.__enter__.return_value.status=200
            with client: pass
            args=popen.call_args.args[0]
            self.assertEqual(args[args.index("-ngl")+1],"99")
            for flag in ("--fit","-ctk","-ctv"): self.assertNotIn(flag,args)

    def test_llm_new_parameter_validation(self):
        invalid={
            "fit": [True,False,1,None,[],{},"auto","ON",""],
            "cache_type_k": [True,1,None,[],{},"Q8_0","invalid"],
            "cache_type_v": [True,1,None,[],{},"Q8_0","invalid"],
            "top_p": [True,False,None,".5",float("nan"),float("inf"),-float("inf"),0,-.1,1.1],
            "top_k": [True,False,None,1.0,-1,float("nan"),float("inf")],
            "min_p": [True,False,None,"0",float("nan"),float("inf"),-float("inf"),-.1,1.1],
            "presence_penalty": [True,False,None,"0",float("nan"),float("inf"),-float("inf")],
            "repeat_penalty": [True,False,None,"1",float("nan"),float("inf"),-float("inf"),0,-1]}
        for key,values in invalid.items():
            for value in values:
                with self.subTest(key=key,value=value), self.assertRaisesRegex(ValueError,"^ERR_LLM_CONFIG$"):
                    LlamaServerLLM("server","model",**{key:value})
        for cache in ("","f32","f16","bf16","q8_0","q4_0","q4_1","iq4_nl","q5_0","q5_1"):
            LlamaServerLLM("server","model",cache_type_k=cache,cache_type_v=cache)
        LlamaServerLLM("server","model",top_p=1,top_k=0,min_p=0,presence_penalty=-2,repeat_penalty=.1)

    def test_llm_json_transport_and_sanitized_failures_without_server(self):
        options=dict(top_p=.8, top_k=7, min_p=.1, presence_penalty=-.2, repeat_penalty=1.2)
        client = LlamaServerLLM("unused-server", "unused.gguf", **options)
        with self.assertRaisesRegex(ValueError, "^ERR_LLM_NOT_RUNNING$"):
            client.complete_json("system", "user")
        client._process = Mock()
        client._process.poll.return_value = None
        client.port = 12345
        http = MagicMock()
        client._http = http
        response = http.open.return_value.__enter__.return_value
        response.read.return_value = json.dumps({"choices": [{"message": {
            "content": '```json\n{"decision":"KEEP_ORIGINAL"}\n```'}}]}).encode()
        self.assertEqual(client.complete_json("system", "user", json_schema=MAKER_SCHEMA),
                         {"decision": "KEEP_ORIGINAL"})
        request = http.open.call_args.args[0]
        payload = json.loads(request.data)
        for key,value in options.items(): self.assertEqual(payload[key],value)
        self.assertEqual(request.full_url, "http://127.0.0.1:12345/v1/chat/completions")
        self.assertEqual(payload["response_format"]["json_schema"]["schema"], MAKER_SCHEMA)
        response.read.return_value = SECRET.encode()
        with self.assertRaisesRegex(ValueError, "^ERR_LLM_RESPONSE$"):
            client.complete_json("system", "user")
        http.open.side_effect = OSError(SECRET)
        with self.assertRaisesRegex(ValueError, "^ERR_LLM_REQUEST$"):
            client.complete_json("system", "user")


if __name__ == "__main__":
    unittest.main()
