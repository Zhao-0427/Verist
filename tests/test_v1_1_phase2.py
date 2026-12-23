"""Phase 2 public workflows on original synthetic books and isolated databases."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import unittest
import uuid
import zipfile
import sqlite3
from unittest.mock import patch

from fastapi.testclient import TestClient
from golden_epub import build_epub, xhtml, SHARED_PATH, IMAGE_PATH, SECRET_PATH, NS
from lxml import etree
from verist.cli import main
from verist.config import load_config
from verist.epub import extract_epub, init_run_from_epub, export_epub, file_sha256
from verist.mcp_server import build_tools, create_server
from verist.patch import import_patches, evidence_context_fingerprint, _profiles
from verist.glossary import glossary_epoch
from verist.store import Store
from verist.web import create_app


BODY = ("他推开院门，望见远处的树影，随后慢慢走到了桥边。",
        "她听见门外传来轻轻的脚步声，于是放下书本走到窗前。",
        "我们沿着小路继续向前，直到暮色落下才回到安静的屋里。")
RESTORE = "随后他走进安静的小院，抬头看见了熟悉的窗户。"


class Phase2Tests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1] / ".runtime/tests" / ("phase2-" + uuid.uuid4().hex)
        self.root.mkdir(parents=True)
        self.cfg_path = self.root / "verist.toml"
        self.cfg_path.write_text('[paths]\nworkspace_dir = "workspace"\n', encoding="utf-8")
        self.cfg = load_config(self.cfg_path)
        self.store = Store(self.cfg.workspace_dir)
        self.addCleanup(self.store.close)
        self.fixture()

    def book(self, text):
        return build_epub(self.root / (uuid.uuid4().hex + ".epub"), overrides={
            SHARED_PATH: xhtml("".join(f"<p>{s}</p>" for s in text)), IMAGE_PATH: xhtml(""), SECRET_PATH: xhtml("")})

    def fixture(self, texts=BODY, *, authorized=True, english_texts=None):
        self.source = self.book(texts)
        run = init_run_from_epub(self.store, self.cfg, self.source)
        self.run, self.sha = run["run_id"], run["zh_sha256"]
        self.nodes = [n for n in self.store._internal_list_zh_nodes(self.run) if n["raw_text"]]
        english = extract_epub(self.book(english_texts or ["A synthetic source passage."] * len(self.nodes)))
        self.store.save_en_nodes(self.run, [dict(n, en_node_id=n["node_id"]) for n in english["nodes"]])
        self.en = [n for n in self.store._internal_list_en_nodes(self.run) if n["raw_text"]]
        self.alignments = [dict(align_id=f"a{i}", seq=i, relation="1:1", zh_node_ids=[n["node_id"]],
            en_node_ids=[self.en[i]["en_node_id"]], score=0.99, confidence="high", length_ratio=1.0) for i, n in enumerate(self.nodes)]
        self.store.save_alignments(self.run, self.alignments)
        if authorized:
            self.store.grant_scope(self.run, grant_all=True)

    def witness(self, index=0):
        en = self.en[index]
        return dict(en_node_ids=[en["en_node_id"]], en_text_sha256={en["en_node_id"]: en["text_sha256"]}, align_id=f"a{index}")

    def patch(self, new=None, *, index=0, pid="p0", **extra):
        n = self.nodes[index]
        return dict(patch_id=pid, run_id=self.run, book_sha256=self.sha, node_id=n["node_id"],
                    op="replace_text", category="typo", old_text_sha256=n["text_sha256"],
                    new_text=new if new is not None else n["raw_text"].replace("推开", "拉开"),
                    reason="synthetic", verdict="APPROVED", **extra)

    def submit(self, patch):
        return import_patches(self.store, self.run, [patch]).results[0]

    def test_profiles_cache_only_objective_features_and_recompute_scoped_roles(self):
        from verist.epub import extract_node_features
        self.fixture(("Alpha 甲词", "Beta 乙词", "Gamma 丙词"))
        with patch("verist.epub.extract_node_features", wraps=extract_node_features) as extract, \
             patch.object(self.store, "save_node_features", wraps=self.store.save_node_features) as save:
            broad = _profiles(self.store, self.run)
            cached = self.store.get_node_features_internal(self.run)
            self.assertTrue(cached)
            self.assertTrue(all(r["region_role"] == "unknown" and not r["narrative_positive"] and not r["signals"] for r in cached))
            with self.store._db:
                self.store._db.execute("DELETE FROM scope_grants WHERE run_id=?", (self.run,))
            nid = self.nodes[1]["node_id"]
            self.store.grant_scope(self.run, nodes=nid)
            narrow = _profiles(self.store, self.run)
            self.assertEqual(broad[nid]["region_role"], "glossary_list")
            self.assertEqual(narrow[nid]["region_role"], "unknown")
            self.assertEqual(set(narrow), {nid})
            self.assertEqual(extract.call_count, 1)
            self.assertEqual(save.call_count, 1)
        with self.store._db:
            self.store._db.execute("DELETE FROM node_features WHERE run_id=?", (self.run,))
        for error in (sqlite3.OperationalError("readonly"), sqlite3.IntegrityError("missing node"), ValueError("transaction")):
            with patch.object(self.store, "save_node_features", side_effect=error):
                self.assertEqual(_profiles(self.store, self.run), narrow)

    def test_bare_boundary_closure_with_closed_source_is_held(self):
        self.fixture(("「第一段。", "「第二段。」"), english_texts=['"First speaker."', 'He shook his head. "No."'])
        result = self.submit(self.patch("「第一段。」", source_witness=self.witness()))
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["verdict"], "NEEDS_HUMAN_REVIEW")
        self.assertFalse(self.store.approved_patches(self.run))

    def test_r02_and_f07_hard_reject_even_when_self_approved(self):
        for new, code in ((BODY[0] + "а", "ERR_FOREIGN_SCRIPT_INJECTED"),
                          ("He opened the gate and went inside.", "ERR_TARGET_LANGUAGE_MISMATCH")):
            with self.subTest(code=code):
                result = self.submit(self.patch(new))
                self.assertFalse(result["stored"])
                self.assertEqual(result["errors"], [code])

    def test_r09_replace_and_insert_disallow_lexicon_toc_metadata(self):
        for texts in (("Alpha 甲词", "Beta 乙词", "Gamma 丙词"),
                      ("1. 起点 1", "2. 路途 2", "3. 终点 3"),
                      ("版权所有，禁止复制。", "出版单位：合成出版社", "ISBN 000，版次 1")):
            self.fixture(texts)
            for op in ("insert_after", "replace_text"):
                p = self.patch(RESTORE if op == "insert_after" else texts[0] + RESTORE,
                               source_witness=self.witness())
                p["op"] = op
                result = self.submit(p)
                self.assertEqual(result["errors"], ["ERR_NON_NARRATIVE_INSERT"])
                self.assertFalse(result["stored"])

    def test_missing_witness_downgrades_and_retry_is_idempotent(self):
        patch = self.patch(BODY[0] + RESTORE)
        for _ in range(2):
            result = self.submit(patch)
            self.assertTrue(result["stored"])
            self.assertEqual(result["verdict"], "NEEDS_HUMAN_REVIEW")
            self.assertEqual(result["downgrade_reason"], "MISSING_EVIDENCE")
        self.assertEqual(self.store.approved_patches(self.run), [])

    def test_verified_source_reference_allows_narrative_addition(self):
        for op in ("replace_text", "insert_after"):
            p = self.patch(BODY[0] + RESTORE if op == "replace_text" else RESTORE,
                           pid=op, source_witness=self.witness())
            p["op"] = op
            self.assertEqual(self.submit(p)["verdict"], "APPROVED")

    def test_fake_wrong_hash_and_unbound_english_witness_rejected(self):
        for witness in (dict(self.witness(), en_node_ids=["missing"], en_text_sha256={"missing": "0"*64}),
                        dict(self.witness(), en_text_sha256={self.en[0]["en_node_id"]: "0"*64}), self.witness(1)):
            self.assertEqual(self.submit(self.patch(BODY[0] + RESTORE, source_witness=witness))["errors"],
                             ["ERR_UNVERIFIED_WITNESS_REF"])

    def test_unknown_role_with_real_source_still_needs_human(self):
        self.fixture(("短句。",))
        self.assertEqual(self.submit(self.patch("短句。" + RESTORE, source_witness=self.witness()))["verdict"], "NEEDS_HUMAN_REVIEW")

    def test_evidence_reference_must_be_current_verified_and_bound(self):
        ev = dict(evidence_id="ev0", defect_key="def0", rule_version="v1.1", read_node_ids=[self.nodes[0]["node_id"]],
            writable_node_ids=[self.nodes[0]["node_id"]], boundary_flags={}, glossary_epoch=glossary_epoch([]),
            witness_checks={"verified": True}, stage_c={"decision": "APPROVE"})
        ev["context_fingerprint"] = evidence_context_fingerprint(self.store, self.run, ev)
        self.store.save_review_evidence(self.run, ev)
        self.assertEqual(self.submit(self.patch(BODY[0]+RESTORE, evidence_id="ev0"))["verdict"], "APPROVED")
        self.assertEqual(self.submit(self.patch(BODY[1]+RESTORE, index=1, pid="bad", evidence_id="ev0"))["errors"],
                         ["ERR_UNVERIFIED_WITNESS_REF"])

    def test_r04_unknown_outer_does_not_block_internal_typo(self):
        self.fixture(("前段未授权。", "「天汽转凉了。", "后段未授权。"), authorized=False)
        self.store.grant_scope(self.run, nodes=self.nodes[1]["node_id"])
        self.assertEqual(self.submit(self.patch("「天气转凉了。", index=1))["verdict"], "APPROVED")
        result = self.submit(self.patch("「天汽转凉了。」", index=1, pid="bad"))
        self.assertEqual(result["errors"], ["ERR_SCOPE_GAP_UNKNOWN_QUOTE"])

    def test_cross_slot_attack_and_repeat_ambiguity_not_auto_approved(self):
        self.fixture(("「风停了。」灯亮了。",))
        self.assertEqual(self.submit(self.patch("「风停了。灯亮了。」"))["errors"], ["ERR_QUOTE_SLOT_SHIFT"])
        self.fixture(("「风风停了。」",))
        self.assertEqual(self.submit(self.patch("「风停了。」"))["verdict"], "NEEDS_HUMAN_REVIEW")

    def test_f09_partial_repair_rejected(self):
        self.fixture(("「甲『乙“丙",))
        self.assertEqual(self.submit(self.patch("「甲『乙“丙”』"))["errors"], ["ERR_QUOTE_STYLE_BROKEN"])

    def test_legal_continuation_cannot_be_sealed(self):
        self.fixture(("「第一段。", "「最后一段。」"))
        self.assertEqual(self.submit(self.patch("「第一段。」"))["errors"], ["ERR_CROSS_PARAGRAPH_QUOTE"])

    def test_competing_source_quote_evidence_is_held_for_human(self):
        self.fixture(("「第一段。", "「最后一段。」"), english_texts=('"Complete first quotation."', '"Another quotation."'))
        result = self.submit(self.patch("「第一段。」", source_witness=self.witness()))
        self.assertEqual(result["verdict"], "NEEDS_HUMAN_REVIEW")
        self.assertEqual(result["downgrade_reason"], "AMBIGUOUS_EVIDENCE")

    def test_quote_recovery_rejects_artificial_component_boundaries(self):
        for original in ("「『甲」", "「『甲」『"):
            with self.subTest(original=original):
                self.fixture((original, "乙』」"))
                result = self.submit(self.patch("「『甲」」"))
                self.assertEqual(result["errors"], ["ERR_QUOTE_STYLE_BROKEN"])
                self.assertFalse(self.store.approved_patches(self.run))

    def test_inter_closer_space_is_local_but_exposing_opening_prefix_is_not(self):
        self.fixture(("「『甲」 」", "乙』」"))
        self.assertEqual(self.submit(self.patch("「『甲」」"))["verdict"], "APPROVED")
        self.fixture(("「甲", "乙「丙」"))
        self.assertNotEqual(self.submit(self.patch("「丙」", index=1))["verdict"], "APPROVED")
        self.fixture(("「前段", "甲乙「丙」"))
        self.assertEqual(self.submit(self.patch("乙「丙」", index=1))["verdict"], "APPROVED")
        result = self.submit(self.patch("甲「丙」", index=1, pid="second"))
        self.assertEqual(result["errors"], ["ERR_QUOTE_STYLE_BROKEN"])

    def test_recovery_import_requires_blind_coverage_of_competing_closers(self):
        self.fixture(("「『甲」乙」", "丙』」"))
        new = "「『甲』乙」"
        self.assertEqual(self.submit(self.patch(new))["errors"], ["ERR_CROSS_PARAGRAPH_QUOTE"])
        ids = [n["node_id"] for n in self.nodes]
        for size in (1, 2):
            ev = dict(evidence_id=f"blind{size}", defect_key="quote_defect", rule_version="v1.1",
                read_node_ids=ids[:size], writable_node_ids=ids[:1], boundary_flags={},
                glossary_epoch=glossary_epoch([]), witness_checks=dict(verified=True, c_skipped=False,
                    stage_b=dict(target_node_id=ids[0], new_text=new)),
                stage_c={"decision": "APPROVE", "quote_repair_verified": True})
            ev["context_fingerprint"] = evidence_context_fingerprint(self.store, self.run, ev)
            self.store.save_review_evidence(self.run, ev)
            result = self.submit(self.patch(new, evidence_id=ev["evidence_id"]))
            self.assertEqual(result["verdict"] == "APPROVED", size == 2)

    def test_spaced_recovery_without_c_is_held_even_with_source(self):
        self.fixture(("「『甲」乙」", "「正常。」", "「『独立。』」"))
        result = self.submit(self.patch("「『甲』乙」", source_witness=self.witness()))
        self.assertEqual(result["verdict"], "NEEDS_HUMAN_REVIEW")

    def test_quote_deletion_cannot_change_following_attribution(self):
        for original, replacement, following in (
                ("「甲」「", "「甲」", "乙说。"),
                ("「『甲」」", "「『甲』", "乙」")):
            with self.subTest(original=original):
                self.fixture((original, following))
                result = self.submit(self.patch(replacement))
                self.assertEqual(result["errors"], ["ERR_CROSS_PARAGRAPH_QUOTE"])
                self.assertFalse(self.store.approved_patches(self.run))

    def test_current_blind_quote_evidence_has_an_approval_path(self):
        self.fixture(("「第一段。", "「最后一段。」"))
        ev = dict(evidence_id="blind", defect_key="quote_defect", rule_version="v1.1",
            read_node_ids=[n["node_id"] for n in self.nodes], writable_node_ids=[self.nodes[0]["node_id"]],
            boundary_flags={}, glossary_epoch=glossary_epoch([]), witness_checks={"verified": True},
            stage_c={"decision": "APPROVE", "quote_repair_verified": True})
        ev["context_fingerprint"] = evidence_context_fingerprint(self.store, self.run, ev)
        self.store.save_review_evidence(self.run, ev)
        self.assertEqual(self.submit(self.patch("「第一段。」", evidence_id="blind"))["verdict"], "APPROVED")

    def test_r05_short_name_and_key_microfix(self):
        for old, new in (("张小明", "张晓明"), ("cacheTiemout", "cacheTimeout")):
            self.fixture((old,))
            self.assertEqual(self.submit(self.patch(new))["verdict"], "APPROVED")

    def test_large_rewrite_does_not_hide_behind_typo_category(self):
        result = self.submit(self.patch("完全无关的新句子，所有人物都改变了。"))
        self.assertEqual(result["errors"], ["ERR_EXCESSIVE_REWRITE"])

    def test_cross_call_orthogonal_edits_export_same_result_in_both_orders(self):
        old = "天气晴郎，远处有一盏明量的灯。"
        for order in ((0,1), (1,0)):
            self.fixture((old,))
            variants = (old.replace("郎", "朗"), old.replace("量", "亮"))
            for index in order:
                self.assertEqual(self.submit(self.patch(variants[index], pid=f"p{index}"))["verdict"], "APPROVED")
            result = export_epub(self.store, self.run, "clean", f"orthogonal-{order[0]}.epub")
            with zipfile.ZipFile(result["output_path"]) as archive:
                tree = etree.fromstring(archive.read(SHARED_PATH))
                self.assertEqual(tree.xpath("//x:p/text()", namespaces=NS), ["天气晴朗，远处有一盏明亮的灯。"])
            self.assertEqual(result["normal_edit_count"], 2)

    def test_same_batch_conflict_rolls_back_peers_cross_call_keeps_prior(self):
        a, b = self.patch(pid="a"), self.patch(BODY[0].replace("推开", "移开"), pid="b")
        report = import_patches(self.store, self.run, [a,b])
        self.assertTrue(all(r["errors"] == ["ERR_CROSS_CALL_PATCH_CONFLICT"] for r in report.results))
        self.assertFalse(self.store.approved_patches(self.run))
        self.assertEqual(self.submit(a)["verdict"], "APPROVED")
        self.assertEqual(self.submit(b)["errors"], ["ERR_CROSS_CALL_PATCH_CONFLICT"])
        self.assertEqual(len(self.store.approved_patches(self.run)), 1)

    def test_groups_cannot_split_or_partially_commit(self):
        self.assertEqual(self.submit(self.patch(group_id="g"))["errors"], ["ERR_INCOMPLETE_QUOTE_GROUP"])
        a = self.patch(group_id="g")
        b = self.patch(BODY[1]+"а", pid="p1", index=1, group_id="g")
        results = import_patches(self.store, self.run, [a,b]).results
        self.assertTrue(all(not r["stored"] for r in results))
        self.assertFalse(self.store.approved_patches(self.run))

    def test_insert_order_is_stable_and_restore_receipts_match_file(self):
        for pid, order, text in (("b", 1, "他随后走到了门外。"), ("a", 0, "她轻轻放下手中的书。")):
            p = self.patch(text, pid=pid, insert_order=order, source_witness=self.witness())
            p["op"] = "insert_after"
            self.assertEqual(self.submit(p)["verdict"], "APPROVED")
        result = export_epub(self.store, self.run, "marked", "ordered.epub")
        with zipfile.ZipFile(result["output_path"]) as archive:
            texts = etree.fromstring(archive.read(SHARED_PATH)).xpath("//x:p/text()", namespaces=NS)
            self.assertEqual(texts[1:3], ["她轻轻放下手中的书。", "他随后走到了门外。"])
        receipt = self.store.list_export_receipts(self.run)[-1]
        self.assertEqual(receipt["out_sha256"], file_sha256(result["output_path"]))
        self.assertEqual(result["restore_edit_count"], 2)

    def test_coverage_transitions_dedupe_and_partial_completion(self):
        self.store.save_triage_items(self.run, [])
        self.assertEqual(self.submit(self.patch())["verdict"], "APPROVED")
        state = self.store.get_coverage_and_outcomes(self.run)
        self.assertEqual(state["outcomes"]["auto_approved"], 1)
        self.assertEqual(state["outcomes"]["auto_applied"], 0)
        result = export_epub(self.store, self.run, "clean", "coverage.epub")
        state = self.store.get_coverage_and_outcomes(self.run)
        self.assertEqual(state["outcomes"]["auto_applied"], 1)
        self.assertEqual(state["outcomes"]["auto_approved"], 0)
        self.assertEqual(state["coverage"]["scope_message_code"], "SCOPE_FULL_DONE")
        self.assertEqual(result["coverage"]["normal_edits_applied"], 1)
        self.submit(self.patch(BODY[1]+RESTORE, index=1, pid="pending"))
        self.store.save_review_record(self.run, dict(task_id="t1", engine="test", maker_decision="PROPOSE_PATCH",
            checker_verdict="GUARD_REJECTED", patch_id="pending", outcome="NEEDS_HUMAN_REVIEW", reason_code="MISSING_EVIDENCE"))
        self.assertEqual(self.store.get_coverage_and_outcomes(self.run)["outcomes"]["needs_human_review"], 1)
        with self.store._db:
            self.store._db.execute("DELETE FROM scope_grants WHERE run_id=? AND node_id=?", (self.run, self.nodes[2]["node_id"]))
        self.assertEqual(self.store.get_coverage_and_outcomes(self.run)["coverage"]["scope_status"], "PARTIAL")

    def test_unresolved_is_anonymous_detail_requires_scope_and_human_decision_is_audited(self):
        self.submit(self.patch(BODY[0]+RESTORE))
        rows = self.store.list_unresolved_items(self.run)
        self.assertNotIn(BODY[0], json.dumps(rows, ensure_ascii=False))
        self.assertEqual(self.store.get_unresolved_detail(self.run, rows[0]["item_id"])["proposed_text"], BODY[0]+RESTORE)
        with self.store._db:
            self.store._db.execute("DELETE FROM scope_grants WHERE run_id=?", (self.run,))
        with self.assertRaisesRegex(ValueError, "ERR_OUT_OF_SCOPE"):
            self.store.get_unresolved_detail(self.run, rows[0]["item_id"])
        self.store.grant_scope(self.run, grant_all=True)
        self.assertEqual(self.store.resolve_human_review(self.run, "p0", "APPROVE")["verdict"], "APPROVED")
        self.assertFalse(self.store.list_unresolved_items(self.run))
        self.assertEqual(self.store._db.execute("SELECT count(*) FROM events WHERE run_id=? AND code='HUMAN_REVIEW_RESOLVED'", (self.run,)).fetchone()[0], 1)

    def test_human_approval_still_checks_book_hash_conflicts_and_layout(self):
        self.submit(self.patch(BODY[0]+RESTORE))
        self.source.write_bytes(b"changed synthetic source")
        with self.assertRaisesRegex(ValueError, "ERR_BOOK_HASH_MISMATCH"):
            self.store.resolve_human_review(self.run, "p0", "APPROVE")

    def test_human_cannot_approve_conflicting_or_legacy_unsafe_markup(self):
        self.fixture(("天汽晴朗，远处有一盏安静的灯。",))
        old = self.nodes[0]["raw_text"]
        self.assertEqual(self.submit(self.patch(old.replace("汽", "气") + RESTORE, pid="pending"))["verdict"], "NEEDS_HUMAN_REVIEW")
        self.assertEqual(self.submit(self.patch(old.replace("汽", "气"), pid="safe"))["verdict"], "APPROVED")
        with self.assertRaisesRegex(ValueError, "ERR_CROSS_CALL_PATCH_CONFLICT"):
            self.store.resolve_human_review(self.run, "pending", "APPROVE")
        self.fixture(("她读着<em>古老的书</em>，听见窗外的风声。",))
        legacy = self.patch("不可覆盖的复杂段落。")
        legacy["verdict"] = "NEEDS_HUMAN_REVIEW"
        self.store._save_validated_patch(self.run, legacy)  # emulate a historical pending row
        with self.assertRaisesRegex(ValueError, "ERR_COMPLEX_MARKUP_PROTECTED"):
            self.store.resolve_human_review(self.run, "p0", "APPROVE")

    def test_orthogonal_safe_subedit_survives_unrelated_bad_submission(self):
        safe = self.patch(pid="safe")
        bad = self.patch(BODY[0]+"а", pid="bad")
        results = import_patches(self.store, self.run, [safe, bad]).results
        self.assertEqual(results[0]["verdict"], "APPROVED")
        self.assertEqual(results[1]["errors"], ["ERR_FOREIGN_SCRIPT_INJECTED"])

    def test_pending_group_human_decision_is_atomic(self):
        patches = [self.patch(BODY[i]+RESTORE, index=i, pid=f"g{i}", group_id="linked") for i in (0,1)]
        report = import_patches(self.store, self.run, patches)
        self.assertTrue(all(r["verdict"] == "NEEDS_HUMAN_REVIEW" for r in report.results))
        resolved = self.store.resolve_human_review(self.run, "g0", "APPROVE")
        self.assertEqual(set(resolved["resolved_patch_ids"]), {"g0", "g1"})
        self.assertEqual(len(self.store.approved_patches(self.run)), 2)

    def test_missing_epub_uses_authorized_snapshot_role_fallback(self):
        self.source.unlink()
        result = self.submit(self.patch(BODY[0]+RESTORE))
        self.assertEqual(result["verdict"], "NEEDS_HUMAN_REVIEW")
        self.assertEqual(result["downgrade_reason"], "MISSING_EVIDENCE")

    def test_english_only_task_requires_both_current_scope_anchors(self):
        alignment = dict(self.alignments[1], relation="1:0", zh_node_ids=[])
        self.store.save_alignments(self.run, [self.alignments[0], alignment, self.alignments[2]])
        self.store.save_triage_items(self.run, [dict(task_id="hole", align_id=alignment["align_id"],
            kind="suspected_omission", severity="high", zh_node_ids=[], en_node_ids=alignment["en_node_ids"], metrics={})])
        self.assertEqual(len(self.store.get_unresolved_detail(self.run, "task:hole")["bilingual"]), 1)
        self.assertEqual(self.store.get_coverage_and_outcomes(self.run)["coverage"]["deep_reviewed"], 0)
        with self.store._db:
            self.store._db.execute("DELETE FROM scope_grants WHERE run_id=? AND node_id=?", (self.run, self.nodes[2]["node_id"]))
        with self.assertRaisesRegex(ValueError, "ERR_OUT_OF_SCOPE"):
            self.store.get_unresolved_detail(self.run, "task:hole")

    def test_cli_web_and_mcp_public_unresolved_contracts(self):
        self.submit(self.patch(BODY[0]+RESTORE))
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(["query-report", "--run-id", self.run, "--unresolved", "--config", str(self.cfg_path), "--json"])
        self.assertEqual(code, 0)
        self.assertNotIn(BODY[0], stdout.getvalue())
        tools = build_tools(self.cfg_path)
        self.assertTrue(tools["verist_list_unresolved"](self.run)["items"])
        self.assertFalse(any(name.startswith("verist_resolve") for name in tools))
        with TestClient(create_app(self.cfg_path)) as client:
            base = f"/api/runs/{self.run}"
            rows = client.get(base+"/unresolved").json()["items"]
            self.assertNotIn(BODY[0], json.dumps(rows, ensure_ascii=False))
            self.assertEqual(client.get(base+"/unresolved/"+rows[0]["item_id"]).status_code, 200)
            self.assertEqual(client.get(base+"/unresolved", headers={"host":"evil.example"}).status_code, 403)
            self.assertEqual(client.post(base+"/patches/p0/resolve", json={"decision":"FORCE"}).status_code, 400)
            self.assertEqual(client.post(base+"/patches/p0/resolve", json={"decision":"REJECT_KEEP_ORIGINAL"}).json()["verdict"], "REJECTED_KEEP_ORIGINAL")
            self.assertFalse(client.get(base+"/unresolved").json()["items"])
            exported = client.post(base+"/export", json={"mode":"clean"}).json()
            self.assertIn("coverage", exported)
            self.assertIn("normal_edit_count", exported)


if __name__ == "__main__":
    unittest.main()
