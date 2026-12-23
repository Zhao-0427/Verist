"""Original synthetic Phase 3 witnesses, budgets, discovery and OS lock tests."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time
import unittest
import uuid
from unittest.mock import patch

from golden_epub import build_epub, xhtml, SHARED_PATH, IMAGE_PATH, SECRET_PATH
from verist.config import load_config, canonical_json
from verist.epub import extract_epub, init_run_from_epub
from verist.review import (review_run, RULE_VERSION, STAGE_A_PROMPT, STAGE_A_SCHEMA, STAGE_B_SCHEMA, STAGE_C_SCHEMA,
                           validate_json_schema, validate_stage_a_witness, _proposal_precheck)
from verist.runtime import gpu_process_lock
from verist.store import Store
from verist.triage import (run_triage, export_tasks, split_virtual_clauses,
                           fact_slot_conflicts, _surface_findings)


BODY = ["天气晴郎，他推开院门，望见远处树影，随后慢慢走到了桥边。",
        "她听见门外传来轻轻的脚步声，于是放下书本走到窗前。",
        "我们沿着小路继续向前，直到暮色落下才回到安静的屋里。"]
RESTORE = "随后她走进安静的小院，抬头看见了熟悉的窗户。"
TERMS = [dict(term_id="nora",en_term="Nora",preferred_zh="诺拉",source="majority_consensus",en_count=5),
         dict(term_id="liam",en_term="Liam",preferred_zh="利安",source="majority_consensus",en_count=5)]


class ScriptedLLM:
    def __init__(self,*answers): self.answers=iter(answers);self.calls=[]
    def complete_json(self,prompt,payload,*,json_schema):
        data=json.loads(payload);self.calls.append((prompt,data,json_schema))
        answer=next(self.answers)
        if isinstance(answer,Exception): raise answer
        return deepcopy(answer(data) if callable(answer) else answer)


class Phase3Tests(unittest.TestCase):
    def setUp(self):
        self.root=Path(__file__).resolve().parents[1]/".runtime/tests"/("phase3-"+uuid.uuid4().hex)
        self.root.mkdir(parents=True)
        self.cfg_path=self.root/"verist.toml"
        self.cfg_path.write_text('[paths]\nworkspace_dir="workspace"\n',encoding="utf-8")
        self.cfg=load_config(self.cfg_path);self.store=Store(self.cfg.workspace_dir)
        self.addCleanup(self.store.close)
        self.fixture()

    def book(self,texts):
        return build_epub(self.root/(uuid.uuid4().hex+".epub"),overrides={
            SHARED_PATH:xhtml("".join("<p>"+t+"</p>" for t in texts)),IMAGE_PATH:xhtml(""),SECRET_PATH:xhtml("")})

    def fixture(self,zh=BODY,en=None,*,bilingual=True,authorize=True):
        self.source=self.book(zh)
        english=self.book(en or ["Nora opened the gate beside the quiet garden."]*len(zh)) if bilingual else None
        self.run=init_run_from_epub(self.store,self.cfg,self.source,english)["run_id"]
        self.nodes=[n for n in self.store._internal_list_zh_nodes(self.run) if n["raw_text"]]
        self.en=[];self.alignments=[]
        if english:
            self.store.save_en_nodes(self.run,[dict(n,en_node_id=n["node_id"]) for n in extract_epub(english)["nodes"]])
            self.en=[n for n in self.store._internal_list_en_nodes(self.run) if n["raw_text"]]
            self.alignments=[dict(align_id=f"a{i}",seq=i,relation="1:1",zh_node_ids=[n["node_id"]],
                en_node_ids=[self.en[min(i,len(self.en)-1)]["en_node_id"]],score=.99,confidence="high",length_ratio=1)
                for i,n in enumerate(self.nodes)]
            self.store.save_alignments(self.run,self.alignments)
        if authorize: self.store.grant_scope(self.run,grant_all=True)

    def task(self,kind="surface_anomaly",metrics=None,index=0):
        self.store.save_triage_items(self.run,[dict(task_id="t0",align_id=f"a{index}" if self.alignments else "zh_only:"+self.nodes[index]["node_id"],
            kind=kind,severity="high",zh_node_ids=[self.nodes[index]["node_id"]],
            en_node_ids=[self.en[index]["en_node_id"]] if self.en else [],metrics=metrics or {})])

    def a(self,path="ATOMIC",finding="DEFECT_CONFIRMED"):
        n=self.en[0] if path in {"RESTORE","HARD_INVERSION"} else self.nodes[0]
        side="en" if path in {"RESTORE","HARD_INVERSION"} else "zh"
        return dict(finding=finding,reason_code="NO_DEFECT" if finding=="KEEP_ORIGINAL" else "VERIFIED_LOCAL_CORRECTION",
            repair_path="NONE" if finding=="KEEP_ORIGINAL" else path,
            claims=[] if finding=="KEEP_ORIGINAL" else [dict(event_id="c0",source_refs=[dict(side=side,
                node_id=n.get("en_node_id",n.get("node_id")),start=0,end=len(n["raw_text"]),exact_text=n["raw_text"])],
                coverage_state="CONFIRMED_MISSING" if path=="RESTORE" else "HARD_FACT_CONFLICT",zh_carriers=[],
                conflict_type="typo",target_node_id=self.nodes[0]["node_id"],insert_mode="replace_text")],
            speaker_transitions=[],unresolved=[])

    def b(self,path="ATOMIC",foreign=False):
        old=self.nodes[0]["raw_text"]
        if path=="RESTORE": start=end=len(old);text=RESTORE+("а" if foreign else "")
        elif path=="QUOTE": start=end=len(old);text="」"
        else: start=old.index("郎");end=start+1;text="朗"
        return dict(op="replace_text",category="omission_restore" if path=="RESTORE" else "typo",
            target_node_id=self.nodes[0]["node_id"],edits=[dict(start=start,end=end,replacement=text,claim_ids=["c0"])],
            new_text=old[:start]+text+old[end:],reason="B_FREE_REASON_SENTINEL")

    def c(self,**changes):
        return dict(checks=[dict(claim_id="c0",result="PASS",reason_code="VERIFIED_RESTORE")],
                    extra_content_detected=False,factual_drift_detected=False,unresolved=[],**changes)

    def record(self): return self.store.list_review_records_internal(self.run)[0]

    def test_e4_plus_prompt_contract(self):
        self.assertEqual(RULE_VERSION,"v1.1")
        self.assertIn("一旦确定结论立即输出 JSON，严禁在思考中反复自我怀疑或重复复核已确认事实；",STAGE_A_PROMPT)
        self.assertIn("非漏译定位引用务必精短（8–30 字符，足以在当前节点唯一命中即可，严禁抄录整段长句以防繁简漂移）",STAGE_A_PROMPT)

    def test_english_whitespace_witness_normalization_and_rejections(self):
        self.task();task=export_tasks(self.store,self.run)["tasks"][0]
        cases=[("en","Before alpha\nbeta after","alpha beta",True),
               ("en","alpha\nbeta and alpha\tbeta","alpha beta",False),
               ("en","a\na\na","a a",False),
               ("en","word","words",False),
               ("zh","中文\n引用","中文 引用",False),
               ("zh","他說話了","他说话了",False)]
        for side,raw,sub,valid in cases:
            with self.subTest(side=side,raw=raw):
                local=deepcopy(task);a=self.a("RESTORE" if side=="en" else "ATOMIC")
                local["en_nodes" if side=="en" else "zh_nodes"][0]["raw_text"]=raw
                ref=a["claims"][0]["source_refs"][0];ref.update(start=0,end=0,exact_text=sub)
                if not valid:
                    with self.assertRaisesRegex(ValueError,"^ERR_EVIDENCE_WITNESS$"): validate_stage_a_witness(local,a)
                    continue
                checks=validate_stage_a_witness(local,a)
                normalized=a["claims"][0]["source_refs"][0]
                self.assertEqual(normalized["exact_text"],"alpha\nbeta")
                self.assertEqual((normalized["start"],normalized["end"]),(7,17))
                self.assertTrue(checks["normalized_refs"][0]["whitespace_normalized"])

    def quote_reconstruction_fixture(self):
        self.fixture(["「他推开院门，望见了远处的树影。"+"随后他沿着小路慢慢走到了安静的桥边。"*5+"」」"],bilingual=False)
        self.task();old=self.nodes[0]["raw_text"]
        a=self.a("QUOTE");a["claims"][0]["coverage_state"]="EXPRESSED"
        a["speaker_transitions"]=[dict(node_id=self.nodes[0]["node_id"],speaker_id="S1",transition="OPEN",
            source_refs=deepcopy(a["claims"][0]["source_refs"]))]
        b=dict(op="replace_text",category="typo",target_node_id=self.nodes[0]["node_id"],reason="synthetic",
            edits=[dict(start=len(old)-1,end=len(old),replacement="",claim_ids=["c0"])],
            new_text=old[:-1].replace("。","",1))
        return old,a,b

    def test_quote_reconstruction_forces_independent_c(self):
        old,a,b=self.quote_reconstruction_fixture()
        llm=ScriptedLLM(a,b,self.c());review_run(self.store,self.run,llm=llm)
        self.assertEqual(self.record()["outcome"],"AUTO_APPROVED")
        self.assertEqual(len(llm.calls),3)
        checks=self.store.get_review_evidence_internal(self.run,self.record()["evidence_id"])["witness_checks"]
        self.assertTrue(checks["stage_b_new_text_reconstructed"])
        self.assertFalse(checks["program_exhaustive"]);self.assertFalse(checks["c_skipped"])
        self.assertEqual(checks["stage_b"]["new_text"],old[:-1])
        self.assertEqual(llm.calls[2][1]["proposal"]["new_text"],old[:-1])
        self.assertEqual(self.store.approved_patches(self.run)[0]["new_text"],old[:-1])

    def test_quote_reconstruction_rejects_unsafe_edits_and_large_slips(self):
        old,a,b=self.quote_reconstruction_fixture();task=export_tasks(self.store,self.run)["tasks"][0]
        for case in ("large_slip","nonquote","overlap","bounds","noop","bool"):
            bad=deepcopy(b)
            if case=="large_slip": bad["new_text"]=old[:-1].replace("。","",3)
            elif case=="nonquote": bad["edits"][0].update(start=1,end=2)
            elif case=="overlap": bad["edits"]*=2
            elif case=="bounds": bad["edits"][0]["end"]=len(old)+1
            elif case=="noop": bad["edits"][0]["replacement"]="」"
            else: bad["edits"][0]["start"]=True
            with self.subTest(case=case), self.assertRaisesRegex(ValueError,"^ERR_PATCH_EDITS$"):
                _proposal_precheck(self.store,self.run,task,a,bad)

    def test_hard_inversion_cannot_reconstruct_snapshot_slip(self):
        self.task("fact_conflict");task=export_tasks(self.store,self.run)["tasks"][0]
        a=self.a("HARD_INVERSION");b=self.b();b["new_text"]=b["new_text"][:-1]
        with self.assertRaisesRegex(ValueError,"^ERR_PATCH_EDITS$"):
            _proposal_precheck(self.store,self.run,task,a,b)

    def test_quote_correct_snapshot_prefers_single_hunk_calibration(self):
        # An isolated interior quote avoids an inherently ambiguous double-quote deletion.
        self.fixture(["「他推开院门。」随后走到了安静的桥边。」"],bilingual=False);self.task()
        old=self.nodes[0]["raw_text"];a=self.a("QUOTE");b=self.b("QUOTE")
        start=old.index("」");b["new_text"]=old[:start]+old[start+1:]
        b["edits"]=[dict(start=start+1,end=start+2,replacement="",claim_ids=["c0"])]
        llm=ScriptedLLM(a,b,self.c());review_run(self.store,self.run,llm=llm)
        checks=self.store.get_review_evidence_internal(self.run,self.record()["evidence_id"])["witness_checks"]
        self.assertEqual(self.record()["outcome"],"AUTO_APPROVED")
        self.assertTrue(checks["stage_b_edits_calibrated"])
        self.assertNotIn("stage_b_new_text_reconstructed",checks)
        self.assertEqual(checks["stage_b"]["new_text"],b["new_text"])
        self.assertTrue(checks["precheck_passed"])

    def test_model_reason_codes_exclude_internal_states(self):
        excluded={"GUARD_REJECTED","LLM_ERROR","BUDGET_EXHAUSTED","COMPLEX_MARKUP_PROTECTED",
                  "LEGACY_KEEP_ORIGINAL","LEGACY_APPROVED","LEGACY_REJECTED","LEGACY_UNCHECKABLE",
                  "LEGACY_LAYOUT_PROTECTED","NOT_REVIEWED"}
        for code in excluded:
            a=self.a();a["reason_code"]=code
            c=self.c();c["checks"][0]["reason_code"]=code
            for value,schema in ((a,STAGE_A_SCHEMA),(c,STAGE_C_SCHEMA)):
                with self.subTest(code=code), self.assertRaisesRegex(ValueError,"^ERR_LLM_RESPONSE$"):
                    validate_json_schema(value,schema)

    def test_witness_normalization_is_audited_and_frozen_for_b_and_c(self):
        self.task("suspected_omission");a=self.a("RESTORE")
        ref=a["claims"][0]["source_refs"][0]
        ref.update(node_id="en:"+ref["node_id"],start=900,end=901,exact_text="opened the gate")
        llm=ScriptedLLM(a,self.b("RESTORE"),self.c())
        review_run(self.store,self.run,llm=llm)
        self.assertEqual(self.record()["outcome"],"AUTO_APPROVED")
        ev=self.store.get_review_evidence_internal(self.run,self.record()["evidence_id"])
        normalized=ev["stage_a"]["claims"][0]["source_refs"][0]
        start=self.en[0]["raw_text"].index(ref["exact_text"])
        self.assertEqual((normalized["node_id"],normalized["start"],normalized["end"]),
                         (self.en[0]["en_node_id"],start,start+len(ref["exact_text"])))
        for _,payload,_ in llm.calls[1:]: self.assertEqual(payload["frozen_a"],ev["stage_a"])
        audit=ev["witness_checks"]["normalized_refs"]
        self.assertEqual(audit,[dict(node_id=normalized["node_id"],side="en",old_span=[900,901],
                                     new_span=[normalized["start"],normalized["end"]],prefix_stripped=True)])
        self.assertNotIn("exact_text",json.dumps(audit));self.assertNotIn(ref["exact_text"],json.dumps(audit))

    def test_witness_failed_normalization_is_atomic_and_weak_anchors_rejected(self):
        self.task();task=export_tasks(self.store,self.run)["tasks"][0]
        for raw,sub in (("aaa","aa"),("abc abc","abc"),("正文。","。"),("正文。","正文！"),
                        ("正文。",""),("正文。","  ")):
            a=self.a();ref=a["claims"][0]["source_refs"][0]
            local=deepcopy(task);local["zh_nodes"][0]["raw_text"]=raw
            ref.update(start=900,end=901,exact_text=sub);before=deepcopy(a)
            with self.subTest(sub=sub), self.assertRaisesRegex(ValueError,"^ERR_EVIDENCE_WITNESS$"):
                validate_stage_a_witness(local,a)
            self.assertEqual(a,before)
        # An earlier successful normalization must not leak through a later failure.
        a=self.a("RESTORE");ref=a["claims"][0]["source_refs"][0]
        # Synthetic books can share locator IDs; give English a distinct ID here.
        task["en_nodes"][0]["en_node_id"]="english-only"
        task["read_node_ids"].append("en:english-only")
        ref.update(node_id="en:english-only",start=900,end=901,exact_text="opened the gate")
        a["claims"][0]["target_node_id"]="english-only"
        # Validate a normalizable ref before failing on a later claim's English target.
        bad=deepcopy(a["claims"][0]);bad["event_id"]="bad"
        a["claims"][0]["target_node_id"]=self.nodes[0]["node_id"]
        a["claims"].append(bad);before=deepcopy(a)
        with self.assertRaisesRegex(ValueError,"^ERR_EVIDENCE_WITNESS$"): validate_stage_a_witness(task,a)
        self.assertEqual(a,before)

    def test_witness_exact_single_character_and_one_way_prefix_rules(self):
        self.task();task=export_tasks(self.store,self.run)["tasks"][0]
        a=self.a();a["claims"][0]["source_refs"][0].update(start=0,end=1,exact_text=BODY[0][0])
        self.assertEqual(validate_stage_a_witness(task,a)["normalized_refs"],[])
        for path in ("ATOMIC","RESTORE"):
            a=self.a(path);ref=a["claims"][0]["source_refs"][0]
            ref["node_id"]="en:en:"+ref["node_id"] if path=="RESTORE" else "en:"+ref["node_id"]
            with self.assertRaisesRegex(ValueError,"^ERR_EVIDENCE_WITNESS$"): validate_stage_a_witness(task,a)
        task["en_nodes"][0]["en_node_id"]="english-only"
        task["read_node_ids"].append("en:english-only")
        a=self.a();a["speaker_transitions"]=[dict(node_id="english-only",speaker_id="s",
            transition="switch",source_refs=deepcopy(a["claims"][0]["source_refs"]))]
        with self.assertRaisesRegex(ValueError,"^ERR_EVIDENCE_WITNESS$"): validate_stage_a_witness(task,a)

    def test_witness_path_consistency_rejects_unrepairable_claims(self):
        self.task();task=export_tasks(self.store,self.run)["tasks"][0]
        for path,state,mode in (("RESTORE","EXPRESSED","replace_text"),
                                ("RESTORE","CONFIRMED_MISSING","NONE"),
                                ("HARD_INVERSION","EXPRESSED","replace_text"),
                                ("HARD_INVERSION","HARD_FACT_CONFLICT","NONE"),
                                ("ATOMIC","EXPRESSED","NONE"),("QUOTE","EXPRESSED","NONE")):
            a=self.a(path);a["claims"][0].update(coverage_state=state,insert_mode=mode)
            with self.subTest(path=path,state=state,mode=mode), self.assertRaisesRegex(ValueError,"^ERR_EVIDENCE_WITNESS$"):
                validate_stage_a_witness(task,a)
        for path in ("ATOMIC","QUOTE"):
            a=self.a(path);a["claims"][0]["coverage_state"]="EXPRESSED"
            self.assertTrue(validate_stage_a_witness(task,a)["verified"])

    def test_keep_sentinels_are_audited_but_confirmed_and_mixed_stay_blocked(self):
        self.task();a=self.a(finding="KEEP_ORIGINAL");a["unresolved"]=["None"," NULL ","n/a","NA","nil","无","無","暂无","暫無"," "]
        llm=ScriptedLLM(a);review_run(self.store,self.run,llm=llm)
        self.assertEqual(self.record()["outcome"],"KEEP_ORIGINAL");self.assertEqual(len(llm.calls),1)
        ev=self.store.get_review_evidence_internal(self.run,self.record()["evidence_id"])
        self.assertEqual(ev["stage_a"]["unresolved"],[])
        self.assertTrue(ev["witness_checks"]["normalized_unresolved_sentinel"])
        task=export_tasks(self.store,self.run)["tasks"][0]
        for unresolved in (["None"],[""],["None","real uncertainty"]):
            a=self.a();a["unresolved"]=unresolved;before=deepcopy(a)
            with self.assertRaisesRegex(ValueError,"^ERR_EVIDENCE_WITNESS$"): validate_stage_a_witness(task,a)
            self.assertEqual(a,before)
        a=self.a(finding="KEEP_ORIGINAL");a["unresolved"]=["None","real uncertainty"]
        checks=validate_stage_a_witness(task,a)
        self.assertEqual(a["unresolved"],["None","real uncertainty"])
        self.assertNotIn("normalized_unresolved_sentinel",checks)

    def test_single_hunk_calibration_precedes_binding_and_is_audited(self):
        self.task();a=self.a();ref=a["claims"][0]["source_refs"][0]
        start=BODY[0].index("晴郎");ref.update(start=start,end=start+2,exact_text="晴郎")
        b=self.b();b["edits"][0].update(start=20,end=22,replacement="晴朗")
        llm=ScriptedLLM(a,b);review_run(self.store,self.run,llm=llm)
        self.assertEqual(self.record()["outcome"],"AUTO_APPROVED");self.assertEqual(len(llm.calls),2)
        ev=self.store.get_review_evidence_internal(self.run,self.record()["evidence_id"])
        self.assertTrue(ev["witness_checks"]["stage_b_edits_calibrated"])
        self.assertEqual(ev["witness_checks"]["stage_b"]["edits"],self.b()["edits"])

    def test_calibration_rejects_multiple_hunks_and_incompatible_replacements(self):
        self.task();task=export_tasks(self.store,self.run)["tasks"][0];a=self.a()
        for case in ("multiple_edits","multiple_inferred","remote_change","extra_content"):
            b=self.b();b["edits"][0].update(start=20,end=21)
            if case=="multiple_edits": b["edits"].append(dict(start=23,end=24,replacement="字",claim_ids=["c0"]))
            elif case=="multiple_inferred": b["new_text"]=b["new_text"].replace("桥边","河边")
            elif case=="remote_change": b["new_text"]=BODY[0].replace("桥边","河边")
            else: b["new_text"]+="额外内容"
            with self.subTest(case=case), self.assertRaisesRegex(ValueError,"^ERR_PATCH_EDITS$"):
                _proposal_precheck(self.store,self.run,task,a,b)

    def test_calibration_rejects_actual_ambiguous_deletion(self):
        self.fixture(["他看看窗外的树影，随后推开院门走到了桥边。"],bilingual=False);self.task()
        task=export_tasks(self.store,self.run)["tasks"][0];a=self.a();old=self.nodes[0]["raw_text"]
        b=dict(op="replace_text",category="typo",target_node_id=self.nodes[0]["node_id"],reason="synthetic",
               new_text=old.replace("看看","看"),edits=[dict(start=9,end=10,replacement="",claim_ids=["c0"])])
        with self.assertRaisesRegex(ValueError,"^ERR_PATCH_EDITS$"): _proposal_precheck(self.store,self.run,task,a,b)

    def test_quote_boundary_tolerance_forces_c_and_keeps_c_sentinels_unresolved(self):
        for sentinel in (False,True):
            self.fixture(["「真正缺少结尾。"],bilingual=False);self.task()
            a=self.a("QUOTE");ref=a["claims"][0]["source_refs"][0]
            ref.update(end=ref["end"]-1,exact_text=ref["exact_text"][:-1])
            c=self.c();c["unresolved"]=["None"] if sentinel else []
            llm=ScriptedLLM(a,self.b("QUOTE"),c);review_run(self.store,self.run,llm=llm)
            self.assertEqual(len(llm.calls),3)
            self.assertEqual(self.record()["outcome"],"NEEDS_HUMAN_REVIEW" if sentinel else "AUTO_APPROVED")
            ev=self.store.get_review_evidence_internal(self.run,self.record()["evidence_id"])
            self.assertFalse(ev["witness_checks"]["stage_b_edits_calibrated"])
            if sentinel:
                self.assertEqual(ev["stage_c"]["assessment"]["unresolved"],["None"])
                self.assertFalse(self.store.approved_patches(self.run))
            else:
                self.assertFalse(ev["witness_checks"]["program_exhaustive"])
                self.assertFalse(ev["witness_checks"]["c_skipped"])

    def test_quote_rejects_nonquote_changes_and_more_than_one_character_gap(self):
        self.task();task=export_tasks(self.store,self.run)["tasks"][0]
        with self.assertRaisesRegex(ValueError,"^ERR_PATCH_EDITS$"):
            _proposal_precheck(self.store,self.run,task,self.a("QUOTE"),self.b())
        a=self.a("QUOTE");ref=a["claims"][0]["source_refs"][0]
        ref.update(end=ref["end"]-2,exact_text=ref["exact_text"][:-2])
        with self.assertRaisesRegex(ValueError,"^ERR_PATCH_EDITS$"):
            _proposal_precheck(self.store,self.run,task,a,self.b("QUOTE"))

    def test_q03_q07_recovered_components_and_anonymous_counts(self):
        texts = ["「『甲」」", "「『乙」」", "“‘丙””", "「『丁」」「『戊」」"]
        self.fixture([p for t in texts for p in [t] + ["「合法。」"] * 20], bilingual=False)
        summary = run_triage(self.store, self.run)
        quotes = [t for t in export_tasks(self.store, self.run)["tasks"]
                  if t["metrics"]["subkind"] == "quote_structure"]
        self.assertEqual(len(quotes), 4)
        self.assertEqual({tuple(n["node_id"] for n in t["zh_nodes"]): t["metrics"]["quote_errors"]
                          for t in quotes}, {(n["node_id"],): count
                          for n, count in zip(self.nodes[::21], [1, 1, 1, 2])})
        self.assertFalse(summary["bilingual_checked"])
        self.assertEqual(summary["diagnostics"], dict(
            rule_version="triage-v1.2", quote_recovered_mismatch=5, quote_largest_component_nodes=1,
            glossary_low_consensus=0, glossary_preferred_present=0, glossary_shifted_overlap=0,
            glossary_low_precision=0, omission_neighbor_carry=0, omission_weak_predicate_only=0,
            vector_unavailable=0, non_narrative_drift=0, suspected_mismatch_regions=0,
            isolated_mismatch_regions=0))

    def test_181_nodes_split_into_five_independent_nested_findings(self):
        texts = ["「正常对话。」"] * 181
        indices = [0, 37, 79, 120, 180]
        for i, width in zip(indices, (1, 14, 26, 32, 36)):
            texts[i] = "「『甲」" + "乙"*width + "」"
        self.fixture(texts, bilingual=False)
        diagnostics = run_triage(self.store, self.run)["diagnostics"]
        self.assertEqual(diagnostics["quote_recovered_mismatch"], 5)
        self.assertEqual(diagnostics["quote_largest_component_nodes"], 1)
        tasks = [t for t in export_tasks(self.store, self.run)["tasks"]
                 if t["metrics"]["subkind"] == "quote_structure"]
        self.assertCountEqual([t["writable_node_ids"] for t in tasks],
                              [[self.nodes[i]["node_id"]] for i in indices])

    def test_only_spaced_recovery_requires_c_among_local_nested_repairs(self):
        for middle in ("", "乙"*36):
            self.fixture(["「『甲」"+middle+"」"] + ["「正常。」"]*8 + ["「『独立。』」"], bilingual=False)
            self.task()
            b = self.b("QUOTE")
            b["edits"][0].update(start=3, end=4, replacement="』")
            b["new_text"] = "「『甲』"+middle+"」"
            llm = ScriptedLLM(self.a("QUOTE"), b, self.c())
            review_run(self.store, self.run, llm=llm)
            self.assertEqual(len(llm.calls), 3 if middle else 2)
            self.assertEqual(self.record()["outcome"], "AUTO_APPROVED")
            ev = self.store.get_review_evidence_internal(self.run, self.record()["evidence_id"])
            self.assertEqual(ev["witness_checks"]["c_skipped"], not middle)

    def test_q04_long_nested_recovery_keeps_entire_over_budget_task(self):
        self.fixture(["「『开头。"] + ["「『" + "他沿着小路往前走。" * 100] * 8 + ["「『末尾」」"],
                     bilingual=False)
        summary = run_triage(self.store, self.run)
        self.assertEqual(summary["diagnostics"]["quote_largest_component_nodes"], len(self.nodes))
        task, = export_tasks(self.store, self.run)["tasks"]
        self.assertEqual(task["metrics"]["quote_errors"], 1)
        self.assertEqual(task["read_node_ids"], [n["node_id"] for n in self.nodes])
        self.assertTrue(task["boundary_flags"]["window_budget_truncated"])
        llm = ScriptedLLM()
        review_run(self.store, self.run, llm=llm)
        self.assertFalse(llm.calls)
        self.assertFalse(self.store.list_review_records_internal(self.run))

    def test_q06_no_recovery_across_scope_gap_or_in_unknown_window(self):
        self.fixture(["「『甲」", "」", "」「『乙」」"], bilingual=False, authorize=False)
        allowed = [self.nodes[i]["node_id"] for i in (0, 2)]
        self.store.grant_scope(self.run, nodes=",".join(allowed))
        read = self.store.read_text
        with patch.object(self.store, "read_text", side_effect=lambda rid, nid:
                          read(rid, nid) if nid in allowed else self.fail("unauthorized read")):
            summary = run_triage(self.store, self.run)
            self.assertEqual(summary["diagnostics"]["quote_recovered_mismatch"], 0)
            tasks = export_tasks(self.store, self.run)["tasks"]
            self.assertEqual(len(tasks), 2)
            self.assertTrue(all(t["metrics"]["depends_on_unknown"] for t in tasks))
            llm = ScriptedLLM()
            review_run(self.store, self.run, llm=llm)
            self.assertFalse(llm.calls)

    def test_bilingual_continuation_recall_and_long_component_read_contract(self):
        self.fixture(["「第一段。", "「第二段。", "「第三段。", "「第四段。」"],
                     ['"First speaker."', 'He shook his head. "No."', '"Still talking', '"Finished."'])
        run_triage(self.store, self.run)
        quotes = [t for t in export_tasks(self.store, self.run)["tasks"] if t["metrics"]["subkind"] == "quote_structure"]
        self.assertEqual(len(quotes), 1)
        self.assertTrue(quotes[0]["metrics"]["continuation_mismatch"])
        self.assertTrue({n["node_id"] for n in self.nodes} <= set(quotes[0]["read_node_ids"]))
        # A 1:2 split of the same alignment is a legal continuation.
        self.fixture(["「第一段。", "「第二段。」"], ['"First speaker."'])
        self.store.save_alignments(self.run, [dict(self.alignments[0], relation="1:2",
            zh_node_ids=[n["node_id"] for n in self.nodes])])
        run_triage(self.store, self.run)
        self.assertFalse([t for t in export_tasks(self.store, self.run)["tasks"] if t["metrics"]["subkind"] == "quote_structure"])
        # R01 closes an English monologue whose previous group was unclosed.
        self.fixture(["「前文。", "「第一段。", "「第二段。」"],
                     ['"Earlier unfinished speech', '"First speaker."', 'He shook his head. "No."'])
        run_triage(self.store, self.run)
        quotes = [t for t in export_tasks(self.store, self.run)["tasks"] if t["metrics"]["subkind"] == "quote_structure"]
        self.assertEqual(len(quotes), 1)
        self.assertTrue(quotes[0]["metrics"]["continuation_mismatch"])

    def test_repeated_predicate_omission_and_literary_single_event(self):
        single = "She watched the sunset beyond the silent garden."
        repeated = "She opened the gate beside the silent garden. She opened the door beside the old house."
        for en, zh, expected in ((single, "她凝视夕阳，随后走过安静的花园，慢慢回到了屋里。", False),
                                 (repeated, "她打开推开了院门，随后望着安静的花园，慢慢走到了桥边。", True),
                                 (repeated, "她打开院门，随后推开房门，望着安静的花园，慢慢走到了桥边。", False)):
            self.fixture([zh], [en])
            run_triage(self.store, self.run)
            tasks = export_tasks(self.store, self.run, kind="suspected_omission")["tasks"]
            self.assertEqual(bool(tasks), expected)
            if expected: self.assertEqual(len(tasks[0]["metrics"]["unmatched_en_clause_spans"]), 2)
        self.fixture(["她打开院门，随后望着安静的花园，慢慢走到了桥边。", "她推开房门，回头看着窗外的树影，随后慢慢走到了院子里。"],
                     [repeated, "A quiet evening settled over the garden."])
        run_triage(self.store, self.run)
        self.assertFalse(export_tasks(self.store, self.run, kind="suspected_omission")["tasks"])

    def test_boundary_override_requires_c_and_unresolved_preserves_original(self):
        for unresolved in (False, True):
            self.fixture(["「第一段。", "「第二段。", "「第三段。", "「第四段。」"],
                         ['"First speaker."', 'He shook his head. "No."', '"Still talking', '"Finished."'])
            run_triage(self.store, self.run)
            a = self.a("QUOTE")
            a["speaker_transitions"] = [dict(node_id=self.nodes[0]["node_id"], speaker_id="speaker1",
                transition="speaker switch", source_refs=deepcopy(a["claims"][0]["source_refs"]))]
            c = self.c()
            if unresolved:
                c["checks"][0]["result"] = "UNRESOLVED"
                c["unresolved"] = ["R08 same-speaker continuation remains plausible"]
            llm = ScriptedLLM(a, self.b("QUOTE"), c)
            review_run(self.store, self.run, llm=llm)
            self.assertEqual(len(llm.calls), 3)
            self.assertIn("R08", llm.calls[2][0])
            self.assertEqual(self.record()["outcome"], "NEEDS_HUMAN_REVIEW" if unresolved else "AUTO_APPROVED")
            ev = self.store.get_review_evidence_internal(self.run, self.record()["evidence_id"])
            if unresolved:
                self.assertFalse(self.store.approved_patches(self.run))
            else:
                self.assertTrue(ev["stage_c"]["quote_repair_verified"])
                self.assertFalse(ev["witness_checks"]["c_skipped"])
                self.assertFalse(ev["witness_checks"]["program_exhaustive"])
            self.assertEqual(self.store.read_text(self.run, self.nodes[0]["node_id"]), "「第一段。")

    def test_recursive_schema_rejects_nested_extras_bool_numbers_and_bad_refs(self):
        sample=self.a()
        validate_json_schema(sample,STAGE_A_SCHEMA)
        for mutate in (lambda x:x["claims"][0]["source_refs"][0].update(start=True),
                       lambda x:x["claims"][0].update(extra="bad"),
                       lambda x:x.update(unresolved=[1]),lambda x:x.pop("finding")):
            bad=deepcopy(sample);mutate(bad)
            with self.assertRaisesRegex(ValueError,"ERR_LLM_RESPONSE"): validate_json_schema(bad,STAGE_A_SCHEMA)
        validate_json_schema(None,{"type":["string","null"]})
        with self.assertRaises(ValueError): validate_json_schema(True,{"type":"number","minimum":0,"maximum":1})

    def test_one_call_keep_is_proposal_blind_and_immutable(self):
        self.task();llm=ScriptedLLM(self.a(finding="KEEP_ORIGINAL"))
        review_run(self.store,self.run,llm=llm)
        self.assertEqual(len(llm.calls),1)
        self.assertEqual(self.record()["outcome"],"KEEP_ORIGINAL")
        self.assertEqual(self.record()["defect_detected"],0)
        self.assertNotIn("proposal",llm.calls[0][1]);self.assertNotIn("confidence",STAGE_A_SCHEMA["properties"])
        ev=self.store.get_review_evidence_internal(self.run,self.record()["evidence_id"])
        self.assertEqual(ev["stage_a"],self.a(finding="KEEP_ORIGINAL"))

    def test_two_call_atomic_and_r01_minimal_quote(self):
        self.task();llm=ScriptedLLM(self.a(),self.b())
        review_run(self.store,self.run,llm=llm)
        self.assertEqual([s for _,_,s in llm.calls],[STAGE_A_SCHEMA,STAGE_B_SCHEMA])
        self.assertEqual(self.record()["outcome"],"AUTO_APPROVED")
        self.assertEqual(self.record()["defect_detected"],1)
        self.fixture(["「真正缺少结尾。"],bilingual=False);self.task()
        llm=ScriptedLLM(self.a("QUOTE"),self.b("QUOTE"))
        review_run(self.store,self.run,llm=llm)
        self.assertEqual(len(llm.calls),2);self.assertEqual(self.record()["outcome"],"AUTO_APPROVED")
        ev=self.store.get_review_evidence_internal(self.run,self.record()["evidence_id"])
        self.assertFalse(ev["stage_c"]["quote_repair_verified"])
        self.assertTrue(ev["witness_checks"]["c_skipped"])

    def test_partial_atomic_repair_cannot_clear_another_confirmed_defect(self):
        for false_binding in (False,True):
            self.fixture(["天气晴郎，他走到一盏明量的灯下，然后推开了院门。",BODY[1]],bilingual=False)
            self.task();a=self.a();old=self.nodes[0]["raw_text"]
            ref=a["claims"][0]["source_refs"][0];start=old.index("晴郎")
            ref.update(start=start,end=start+2,exact_text="晴郎")
            other=deepcopy(a["claims"][0]);other["event_id"]="c1";start=old.index("明量")
            other["source_refs"][0].update(start=start,end=start+2,exact_text="明量")
            a["claims"].append(other);b=self.b()
            if false_binding: b["edits"][0]["claim_ids"].append("c1")
            llm=ScriptedLLM(a,b);review_run(self.store,self.run,llm=llm)
            self.assertEqual(len(llm.calls),2)
            self.assertEqual(self.record()["outcome"],"NEEDS_HUMAN_REVIEW")
            self.assertEqual(self.record()["defect_detected"],1)
            self.assertFalse(self.store.approved_patches(self.run))

    def test_three_call_restore_keeps_a_frozen_and_hides_b_reason_from_c(self):
        self.task("suspected_omission");a=self.a("RESTORE")
        llm=ScriptedLLM(a,self.b("RESTORE"),self.c())
        review_run(self.store,self.run,llm=llm)
        self.assertEqual(len(llm.calls),3)
        self.assertEqual(llm.calls[2][1]["frozen_a"],a)
        self.assertNotIn("B_FREE_REASON_SENTINEL",json.dumps(llm.calls[2][1]))
        self.assertEqual(self.record()["outcome"],"AUTO_APPROVED")
        self.assertEqual(self.store._db.execute("SELECT count(*) FROM review_evidences WHERE run_id=?",(self.run,)).fetchone()[0],2)

    def test_r02_precheck_uses_two_calls_and_preserves_detected_defect(self):
        self.task("suspected_omission")
        llm=ScriptedLLM(self.a("RESTORE"),self.b("RESTORE",foreign=True))
        review_run(self.store,self.run,llm=llm)
        self.assertEqual(len(llm.calls),2)
        self.assertEqual((self.record()["outcome"],self.record()["reason_code"],self.record()["defect_detected"]),
                         ("NEEDS_HUMAN_REVIEW","GUARD_REJECTED",1))
        self.assertFalse(self.store.approved_patches(self.run))

    def test_forged_exact_text_and_exclusive_event_carrier_rejected(self):
        self.task();a=self.a();a["claims"][0]["source_refs"][0]["exact_text"]="invented"
        llm=ScriptedLLM(a);review_run(self.store,self.run,llm=llm)
        self.assertEqual(self.record()["reason_code"],"CONFLICTING_EVIDENCE")
        task=export_tasks(self.store,self.run)["tasks"][0]
        a=self.a();ref={k:v for k,v in a["claims"][0]["source_refs"][0].items() if k!="side"}
        a["claims"][0]["zh_carriers"]=[ref]
        a["claims"].append(dict(deepcopy(a["claims"][0]),event_id="c1"))
        with self.assertRaises(ValueError): validate_stage_a_witness(task,a)

    def test_s1_same_fingerprint_does_not_vote_again_force_is_explicit(self):
        self.task();review_run(self.store,self.run,llm=ScriptedLLM(self.a(finding="KEEP_ORIGINAL")))
        silent=ScriptedLLM();review_run(self.store,self.run,llm=silent);self.assertFalse(silent.calls)
        forced=ScriptedLLM(self.a(finding="KEEP_ORIGINAL"));review_run(self.store,self.run,llm=forced,force_recheck=True)
        self.assertEqual(len(forced.calls),1)

    def test_wall_budget_and_oversized_window_leave_unprocessed(self):
        self.task();llm=ScriptedLLM()
        review_run(self.store,self.run,llm=llm,max_wall_sec=0)
        self.assertFalse(llm.calls);self.assertFalse(self.store.list_review_records_internal(self.run))
        self.fixture(["他走到了安静的小路上。"*700],bilingual=False);self.task()
        review_run(self.store,self.run,llm=llm)
        self.assertFalse(self.store.list_review_records_internal(self.run))

    def test_c_deadline_must_not_be_skipped_for_approval(self):
        self.task("suspected_omission")
        clock=[0.0]
        def slow_b(payload): clock[0]=11.0;return self.b("RESTORE")
        llm=ScriptedLLM(self.a("RESTORE"),slow_b)
        with patch("verist.review.time.monotonic",side_effect=lambda:clock[0]):
            review_run(self.store,self.run,llm=llm,max_wall_sec=10)
        self.assertEqual(len(llm.calls),2)
        self.assertEqual(self.record()["outcome"],"UNCHECKABLE")
        self.assertEqual(self.record()["reason_code"],"BUDGET_EXHAUSTED")
        self.assertEqual(self.record()["defect_detected"],1)
        self.assertFalse(self.store.approved_patches(self.run))

    def test_inflight_model_timeout_keeps_confirmed_defect_and_restores_timeout(self):
        for stage in ("b","c"):
            self.fixture();self.task("suspected_omission");clock=[0.0];observed=[]
            def fail_inflight(payload):
                observed.append(llm.request_timeout_sec);clock[0]=11.0
                raise ValueError("ERR_LLM_REQUEST")
            replies=[self.a("RESTORE")]
            if stage=="c": replies.append(self.b("RESTORE"))
            replies.append(fail_inflight);llm=ScriptedLLM(*replies);llm.request_timeout_sec=120
            with patch("verist.review.time.monotonic",side_effect=lambda:clock[0]):
                review_run(self.store,self.run,llm=llm,max_wall_sec=10)
            self.assertEqual(self.record()["outcome"],"UNCHECKABLE")
            self.assertEqual(self.record()["reason_code"],"BUDGET_EXHAUSTED")
            self.assertEqual(self.record()["defect_detected"],1)
            self.assertEqual(len(llm.calls),2 if stage=="b" else 3)
            self.assertLessEqual(observed[0],10);self.assertEqual(llm.request_timeout_sec,120)
            self.assertFalse(self.store.approved_patches(self.run))

    def test_startup_budget_timeout_leaves_task_unprocessed_and_unlocks_gpu(self):
        self.task();clock=[0.0]
        def timed_out(): clock[0]=11.0;raise ValueError("ERR_LLM_START")
        with patch("verist.review.time.monotonic",side_effect=lambda:clock[0]), \
             patch("verist.review.Path.is_file",return_value=True), \
             patch("verist.review.LlamaServerLLM") as worker:
            worker.return_value.__enter__.side_effect=timed_out
            review_run(self.store,self.run,max_wall_sec=10,free_vram_mb=100000)
        self.assertFalse(self.store.list_review_records_internal(self.run))
        with gpu_process_lock(self.store.root,deadline=time.monotonic()+1): pass

    def test_byte_budget_prevents_model_launch_before_gpu_admission(self):
        self.fixture(["他站在门前望着院子里的树影。"*350],bilingual=False);self.task()
        with patch("verist.review.check_vram_or_pause",side_effect=AssertionError("GPU admission forbidden")), \
             patch("verist.review.LlamaServerLLM",side_effect=AssertionError("worker forbidden")):
            review_run(self.store,self.run)
        self.assertFalse(self.store.list_review_records_internal(self.run))

    def test_shared_subject_carriers_and_changed_scope_fingerprint(self):
        self.fixture(["诺拉开门，然后走进屋里，抬头看到了窗外的树影。",BODY[1]],bilingual=False)
        self.task();task=export_tasks(self.store,self.run)["tasks"][0]
        task["matched_glossary"]=[dict(preferred_zh="诺拉")]
        a=self.a();old=self.nodes[0]["raw_text"]
        shared=dict(node_id=self.nodes[0]["node_id"],start=0,end=2,exact_text="诺拉")
        a["claims"][0]["zh_carriers"]=[shared,dict(node_id=shared["node_id"],start=2,end=4,exact_text=old[2:4])]
        second=deepcopy(a["claims"][0]);second["event_id"]="c1";start=old.index("走进")
        second["zh_carriers"]=[shared,dict(node_id=shared["node_id"],start=start,end=start+2,exact_text="走进")]
        a["claims"].append(second)
        self.assertTrue(validate_stage_a_witness(task,a)["verified"])
        self.fixture(authorize=False);self.store.grant_scope(self.run,nodes=self.nodes[0]["node_id"]);self.task()
        review_run(self.store,self.run,llm=ScriptedLLM(self.a(finding="KEEP_ORIGINAL")))
        prior=self.record()["context_fingerprint"]
        self.store.grant_scope(self.run,nodes=self.nodes[1]["node_id"])
        llm=ScriptedLLM(self.a(finding="KEEP_ORIGINAL"));review_run(self.store,self.run,llm=llm)
        self.assertEqual(len(llm.calls),1);self.assertNotEqual(self.record()["context_fingerprint"],prior)

    def test_bad_b_coordinates_and_c_attempted_a_override_never_approve(self):
        self.task();b=self.b();b["new_text"]+="额外内容"
        llm=ScriptedLLM(self.a(),b);review_run(self.store,self.run,llm=llm)
        self.assertEqual(self.record()["reason_code"],"GUARD_REJECTED");self.assertEqual(len(llm.calls),2)
        self.fixture();self.task("suspected_omission");c=self.c();c["finding"]="KEEP_ORIGINAL"
        llm=ScriptedLLM(self.a("RESTORE"),self.b("RESTORE"),c);review_run(self.store,self.run,llm=llm)
        self.assertEqual(self.record()["outcome"],"NEEDS_HUMAN_REVIEW")
        self.assertEqual(self.record()["defect_detected"],1);self.assertFalse(self.store.approved_patches(self.run))

    def test_c_rejection_preserves_defect_and_never_approves(self):
        self.task("suspected_omission");c=self.c();c["factual_drift_detected"]=True
        llm=ScriptedLLM(self.a("RESTORE"),self.b("RESTORE"),c)
        review_run(self.store,self.run,llm=llm)
        self.assertEqual(self.record()["outcome"],"NEEDS_HUMAN_REVIEW")
        self.assertEqual(self.record()["defect_detected"],1)

    def test_chinese_only_surface_whitelist_reduplication_and_legal_foreign_words(self):
        self.fixture(["他写下了的的两个字，然后我们我们走出门。", "她慢慢轻轻地看看窗外，人人都常常笑哈哈。",
                      "原有 cacheTimeout 与 Москва 保持原样，随后我们走到了窗前。", "中文а污染与替换符�。"],bilingual=False)
        summary=run_triage(self.store,self.run)
        self.assertFalse(summary["bilingual_checked"])
        tasks=export_tasks(self.store,self.run)["tasks"]
        self.assertTrue(any(t["metrics"]["subkind"]=="adjacent_duplicate" for t in tasks))
        self.assertFalse(any(self.nodes[1]["node_id"] in t["writable_node_ids"] for t in tasks))
        self.assertFalse(any(self.nodes[2]["node_id"] in t["writable_node_ids"] for t in tasks))
        self.assertTrue(all(t["en_nodes"]==[] for t in tasks))
        self.assertIn("script_phrase",_surface_findings("她的頭發花白了。","zh-Hant",[],""))
        self.assertFalse(_surface_findings("後面的房間非常乾燥。","zh-Hant",[],""))

    def test_g02_g09_frozen_term_thresholds_and_word_boundaries(self):
        term = dict(en_term="Aelin", preferred_zh="艾莉琳", variants=["艾莉玲"],
                    en_count=3, consensus_ratio=0.60)
        def alerts(t=term, en="AELIN spoke.", **options):
            return "glossary_variant" in _surface_findings("艾莉玲", None, [t], en, **options)

        self.assertTrue(alerts())
        self.assertTrue(alerts(en="", region_role="unknown"))
        self.assertTrue(alerts(en="(Aelin)", region_role="epigraph"))
        self.assertFalse(alerts(en="Aelinette"))
        self.assertFalse(alerts(en="preAelin"))
        self.assertFalse(alerts(dict(term, consensus_ratio=0.59)))
        self.assertFalse(alerts(min_consensus_ratio=0.61))
        self.assertFalse(alerts(dict(term, en_count=2), min_occurrences=1))
        self.assertFalse(alerts(min_occurrences=4))
        self.assertEqual(_surface_findings("艾莉玲的的房间裡面�а甲", "zh-Hans", [term], "",
                                           region_role="glossary_list"),
                         ("unsafe_characters", "foreign_script_contamination", "script_phrase", "adjacent_duplicate"))

    def test_g03_g04_same_node_cooccurrence_and_independent_terms(self):
        term = dict(en_term="Aelin", preferred_zh="艾莉琳", variants=["艾莉", "艾莉玲"],
                    en_count=5, consensus_ratio=0.8)
        other = dict(term, en_term="Brina", preferred_zh="布莉娜", variants=["布琳娜"])
        # A genuine co-occurring typo is also suppressed under the first-version rule.
        for text in ("艾莉琳又称艾莉。", "艾莉艾莉琳玲", "艾莉琳和艾莉玲。", "艾莉"):
            with self.subTest(text=text):
                self.assertNotIn("glossary_variant", _surface_findings(text, None, [term], "Aelin"))
        self.assertIn("glossary_variant", _surface_findings("艾莉琳和布琳娜。", None,
                                                           [term, other], "Aelin and Brina"))

    def test_r10_diagnostics_use_only_visible_terms_and_nodes(self):
        self.fixture(["艾莉琳和莉琳娜。", "隐蔽标题与隐藏正文。"], bilingual=False, authorize=False)
        allowed, hidden = [n["node_id"] for n in self.nodes]
        self.store.grant_scope(self.run, nodes=allowed)
        term = dict(TERMS[0], preferred_zh="艾莉琳", variants=["艾莉玲"], zh_match_count=4,
                    consensus_ratio=0.8, evidence_node_ids=[allowed])
        self.store.save_glossary_terms(self.run, [
            term, dict(term, term_id="b", en_term="Brina", preferred_zh="琳娜莉", variants=["莉琳娜"]),
            dict(term, term_id="c", en_term="HiddenTerm", consensus_ratio=0.14, evidence_node_ids=[hidden])])
        summary = run_triage(self.store, self.run)
        stats = summary["diagnostics"]
        self.assertEqual(stats["glossary_preferred_present"], 1)
        self.assertEqual(stats["glossary_shifted_overlap"], 1)
        self.assertEqual(stats["glossary_low_consensus"], 0)
        self.assertEqual(export_tasks(self.store, self.run)["tasks"], [])
        with self.assertRaises(ValueError) as error:
            self.store.read_text(self.run, hidden)
        events = [r[0] for r in self.store._db.execute("SELECT code FROM events WHERE run_id=?", (self.run,))]
        anonymous = json.dumps([summary, events, str(error.exception)], ensure_ascii=False)
        for secret in ("艾莉琳", "莉琳娜", "隐蔽标题", "隐藏正文", "HiddenTerm", "Nora", "Brina", hidden):
            self.assertNotIn(secret, anonymous)

    def test_glossary_near_form_and_cross_paragraph_component_single_task(self):
        self.fixture(["「艾莉玲的的第一段。", "「最后一段未完。"],bilingual=False)
        term=dict(TERMS[0],en_term="Aelin",preferred_zh="艾莉琳",variants=["艾莉玲"],zh_match_count=5,
                  consensus_ratio=1,evidence_node_ids=[self.nodes[0]["node_id"]])
        self.store.save_glossary_terms(self.run,[term]);run_triage(self.store,self.run)
        tasks=export_tasks(self.store,self.run)["tasks"]
        self.assertTrue(any(t["metrics"]["subkind"]=="glossary_variant" for t in tasks))
        self.assertNotIn("glossary_variant", _surface_findings("艾莉琳", None, [dict(term, variants=["艾莉", "艾"])], ""))
        self.assertNotIn("glossary_variant", _surface_findings("艾莉玲", None, [term], "An unrelated paragraph about Aelinette."))
        self.assertIn("glossary_variant", _surface_findings("艾莉玲", None, [term], "AELIN spoke."))
        quotes=[t for t in tasks if t["metrics"]["subkind"]=="quote_structure"]
        self.assertEqual(len(quotes),1);self.assertEqual(len(quotes[0]["zh_nodes"]),2)

    def test_scope_unknown_quote_is_zero_llm_and_never_reads_hidden_text(self):
        self.fixture(["未授权的前段。", "「天汽转凉了。", "未授权的后段。"],bilingual=False,authorize=False)
        self.store.grant_scope(self.run,nodes=self.nodes[1]["node_id"])
        allowed=self.nodes[1]["node_id"];read=self.store.read_text
        with patch.object(self.store,"read_text",side_effect=lambda rid,nid: read(rid,nid) if nid==allowed else self.fail("unauthorized read")):
            run_triage(self.store,self.run)
            task=export_tasks(self.store,self.run)["tasks"][0]
            self.assertTrue(task["metrics"]["depends_on_unknown"])
            self.assertTrue(task["boundary_flags"]["scope_gap_before"])
            llm=ScriptedLLM();review_run(self.store,self.run,llm=llm)
            self.assertFalse(llm.calls);self.assertEqual(self.record()["outcome"],"UNCHECKABLE")
            self.assertIsNone(self.record()["defect_detected"])

    def test_virtual_clauses_are_exact_and_find_f02_inside_high_similarity_group(self):
        text='Nora opened the gate beside the quiet garden. She opened the door beside the old house.'
        for c in split_virtual_clauses(text): self.assertEqual(text[c["start"]:c["end"]],c["text"])
        self.fixture(["诺拉打开了门，随后望着门外的树影，慢慢走到了桥边。",BODY[1]],
                     ["Nora opened the gate beside the quiet garden.","She opened the door beside the old house."])
        a=dict(self.alignments[0],relation="2:1",en_node_ids=[n["en_node_id"] for n in self.en])
        self.store.save_alignments(self.run,[a]);run_triage(self.store,self.run)
        tasks=export_tasks(self.store,self.run)["tasks"]
        omission=next(t for t in tasks if t["kind"]=="suspected_omission")
        self.assertTrue(omission["metrics"]["unmatched_en_clause_spans"])

    def test_non_narrative_omission_is_zero_model_keep(self):
        self.fixture(["Alpha 甲词","Beta 乙词","Gamma 丙词"]);self.task("suspected_omission")
        llm=ScriptedLLM();review_run(self.store,self.run,llm=llm)
        self.assertFalse(llm.calls);self.assertEqual(self.record()["outcome"],"KEEP_ORIGINAL")
        self.assertEqual(self.record()["defect_detected"],0)

    def test_fact_slot_whitelist_positive_and_adversarial_controls(self):
        def facts(en,zh,**opts):
            return fact_slot_conflicts(en,zh,terms=TERMS,narrative_positive=True,confidence="high",relation="1:1",**opts)
        self.assertEqual(facts("Nora did not open the gate.","「诺拉打开了门」"),["polarity_reversal"])
        self.assertFalse(facts("Nora found it not uncommon.","诺拉觉得屡见不鲜。"))
        self.assertFalse(facts("If Nora did not open the gate?","如果诺拉打开了门？"))
        self.assertEqual(facts("Nora carried 10 boxes.","诺拉搬了100个箱子。"),["numeric_typo"])
        self.assertFalse(facts("Nora carried about 10 boxes.","诺拉搬了大约100个箱子。"))
        self.assertFalse(facts("Nora carried 10 boxes.","诺拉搬了100个箱子。",neighbors=["诺拉搬了10个箱子。 "]))
        self.assertEqual(facts("Nora pushed Liam.","利安推了诺拉。"),["entity_role_swap"])
        self.assertFalse(facts("Nora met Liam.","利安遇见了诺拉。"))
        self.assertFalse(fact_slot_conflicts("Nora pushed Liam.","利安推了诺拉。",terms=TERMS,narrative_positive=False,confidence="high",relation="1:1"))

    def test_fact_candidates_through_real_scoped_triage_and_three_call_inversion(self):
        for en,zh,subkind in (("Nora did not open the gate.","诺拉打开了门。","polarity_reversal"),
                             ("Nora carried 10 boxes.","诺拉搬了100个箱子。","numeric_typo"),
                             ("Nora pushed Liam.","利安推了诺拉。","entity_role_swap")):
            self.fixture([zh+"随后他推开院门，望见远处的树影，慢慢走到了桥边。",BODY[1]],
                         [en,"She heard footsteps beside the old window."])
            terms=[dict(t,variants=[],zh_match_count=5,consensus_ratio=1,evidence_node_ids=[self.nodes[0]["node_id"]]) for t in TERMS]
            self.store.save_glossary_terms(self.run,terms)
            run_triage(self.store,self.run)
            tasks=export_tasks(self.store,self.run,kind="fact_conflict")["tasks"]
            self.assertEqual([t["metrics"]["subkind"] for t in tasks],[subkind])
            if subkind=="numeric_typo":
                self.task("fact_conflict",dict(subkind=subkind))
                old=self.nodes[0]["raw_text"];start=old.index("100")
                b=dict(op="replace_text",category="typo",target_node_id=self.nodes[0]["node_id"],
                    edits=[dict(start=start,end=start+3,replacement="10",claim_ids=["c0"])],
                    new_text=old[:start]+"10"+old[start+3:],reason="synthetic")
                llm=ScriptedLLM(self.a("HARD_INVERSION"),b,self.c())
                review_run(self.store,self.run,llm=llm)
                self.assertEqual(len(llm.calls),3)
                self.assertEqual(self.record()["outcome"],"AUTO_APPROVED")

    def test_fact_task_cannot_bypass_c_by_labeling_edit_atomic(self):
        self.fixture(["诺拉搬了100个箱子。随后他推开院门，望见远处的树影，慢慢走到了桥边。",BODY[1]],
                     ["Nora carried 10 boxes.","She heard footsteps beside the old window."])
        self.task("fact_conflict",dict(subkind="numeric_typo"))
        old=self.nodes[0]["raw_text"];start=old.index("100")
        b=dict(op="replace_text",category="typo",target_node_id=self.nodes[0]["node_id"],
            edits=[dict(start=start,end=start+3,replacement="10",claim_ids=["c0"])],
            new_text=old[:start]+"10"+old[start+3:],reason="synthetic")
        llm=ScriptedLLM(self.a("ATOMIC"),b,self.c())
        review_run(self.store,self.run,llm=llm)
        self.assertEqual(len(llm.calls),3)
        self.assertEqual(self.record()["outcome"],"AUTO_APPROVED")

    def test_gpu_os_lock_blocks_other_process_and_releases_on_exception(self):
        marker=self.root/"entered";ready=self.root/"ready"
        code="from pathlib import Path; import sys; from verist.runtime import gpu_process_lock; Path(sys.argv[3]).touch();\nwith gpu_process_lock(sys.argv[1]): Path(sys.argv[2]).touch()"
        with gpu_process_lock(self.root):
            child=subprocess.Popen([sys.executable,"-c",code,str(self.root),str(marker),str(ready)],
                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=="win32" else 0)
            self.addCleanup(lambda: child.kill() if child.poll() is None else None)
            end=time.monotonic()+10
            while not ready.exists() and time.monotonic()<end: time.sleep(.02)
            self.assertTrue(ready.exists());self.assertFalse(marker.exists())
            with self.assertRaises(TimeoutError):
                with gpu_process_lock(self.root,deadline=time.monotonic()+.1): pass
            self.assertFalse(marker.exists())
        self.assertEqual(child.wait(timeout=10),0);self.assertTrue(marker.exists())
        with self.assertRaises(RuntimeError):
            with gpu_process_lock(self.root): raise RuntimeError("synthetic")
        with gpu_process_lock(self.root): pass


if __name__=="__main__": unittest.main()
