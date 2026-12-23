"""Synthetic EPUB/SQLite Phase 1b contracts; no books, services, or GPUs."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch
import uuid

from golden_epub import build_epub, xhtml, SHARED_PATH, IMAGE_PATH, SECRET_PATH
from verist.config import load_config
from verist.epub import (extract_epub, extract_node_features, file_sha256,
                         init_run_from_epub, profile_run_regions)
from verist.glossary import glossary_epoch, mine_glossary
from verist.guards import profile_region_roles
from verist.store import Store, REVIEW_OUTCOMES, REVIEW_REASON_CODES, infer_review_outcome
from verist.triage import run_triage, export_tasks


class Phase1bTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1] / ".runtime/tests" / ("phase1b-" + uuid.uuid4().hex)
        self.root.mkdir(parents=True)
        config_path = self.root / "verist.toml"
        config_path.write_text('[paths]\nworkspace_dir = "workspace"\n', encoding="utf-8")
        self.config = load_config(config_path)
        self.store = Store(self.config.workspace_dir)
        self.addCleanup(self.store.close)

    def book(self, body="<p>这是没有版权的合成段落。</p>", *, extras=None):
        overrides = {SHARED_PATH: xhtml(body), IMAGE_PATH: xhtml(""), SECRET_PATH: xhtml("")}
        overrides.update(extras or {})
        return build_epub(self.root / (uuid.uuid4().hex + ".epub"), overrides=overrides)

    def fixture(self, body="<p>这是没有版权的合成段落。</p>"):
        self.source = self.book(body)
        self.run = init_run_from_epub(self.store, self.config, self.source)["run_id"]
        self.nodes = self.store._internal_list_zh_nodes(self.run)
        return self.run

    def record(self, task_id="t0", **fields):
        return dict(task_id=task_id, engine="synthetic", maker_decision="PROPOSE_PATCH",
                    checker_verdict="GUARD_REJECTED", **fields)

    def evidence(self, evidence_id="ev_01"):
        ids = [self.nodes[0]["node_id"]]
        return dict(evidence_id=evidence_id, defect_key="defect:01", rule_version="v1.1",
                    context_fingerprint="ctx:0123", read_node_ids=ids, writable_node_ids=ids,
                    boundary_flags={"entry_unknown": True}, glossary_epoch="123abc",
                    stage_a={"private_text": "PRIVATE_EVIDENCE_SENTINEL"},
                    witness_checks={"snapshot": True}, stage_c=None)

    def test_features_match_ingestion_order_and_are_read_only(self):
        source = self.book('<ul><li class="entry short entry" id="entry"><p class="leaf">'
                           '文<a href="#x"><em>链接</em></a>字<a id="local"/></p></li></ul>'
                           '<table><tr><td><p>表格条目</p></td></tr></table>'
                           '<div epub:type="toc"><p>目录条目</p></div>'
                           '<nav><p><a href="#entry">起点</a></p></nav>')
        original = source.read_bytes()
        extraction = extract_epub(source)
        features = extract_node_features(source, extraction["book_sha256"])
        self.assertEqual(list(features), [n["node_id"] for n in extraction["nodes"]])
        first, table, toc, nav = list(features.values())[:4]
        self.assertEqual(first["tag"], "p")
        self.assertEqual(first["class_tokens"], ("leaf",))
        self.assertEqual(first["link_count"], 1)
        self.assertEqual(first["link_char_ratio"], 0.5)
        self.assertTrue(first["in_list"])
        self.assertTrue(first["has_anchor_id"])
        self.assertFalse(first["in_table"])
        self.assertTrue(table["in_table"])
        self.assertTrue(toc["in_nav"])
        self.assertTrue(nav["in_nav"])
        self.assertEqual(nav["link_char_ratio"], 1.0)
        self.assertEqual(list(features.values())[-1]["tag"], "body")  # empty-page fallback
        self.assertEqual(source.read_bytes(), original)

    def test_features_reject_wrong_hash_before_parsing(self):
        source = self.root / "not-an-epub.epub"
        source.write_bytes(b"synthetic invalid archive")
        with self.assertRaisesRegex(ValueError, "^ERR_BOOK_HASH_MISMATCH$"):
            extract_node_features(source, "0" * 64)
        with self.assertRaisesRegex(ValueError, "^ERR_INVALID_EPUB$"):
            extract_node_features(source, file_sha256(source))

    def test_features_recheck_hash_after_reading(self):
        source = self.book()
        digest = file_sha256(source)
        from verist import epub
        real = epub.hashlib.file_digest
        calls = 0

        def changed_digest(stream, algorithm):
            nonlocal calls
            calls += 1
            return real(stream, algorithm) if calls == 1 else type("Digest", (), {"hexdigest": lambda self: "0" * 64})()

        with patch("verist.epub.hashlib.file_digest", side_effect=changed_digest):
            with self.assertRaisesRegex(ValueError, "^ERR_BOOK_HASH_MISMATCH$"):
                extract_node_features(source, digest)

    def test_real_epub_features_feed_role_profiles_and_cache_idempotently(self):
        self.fixture('<p>Alpha 甲词</p><p>Beta 乙词</p>'
                     '<nav><p><a href="#one">起点</a></p><p><a href="#two">路途</a></p></nav>'
                     '<h2>合成正文边界</h2>'
                     '<p>他推开院门，望见远处的树影，随后慢慢走到了桥边。</p>'
                     '<p>她听见门外传来轻轻的脚步声，于是放下书本走到窗前。</p>')
        features = extract_node_features(self.source, file_sha256(self.source))
        profiles = profile_region_roles(self.nodes, features_by_node=features)
        self.assertEqual([p.functional_role for p in profiles[:7]],
                         ["glossary_list", "glossary_list", "toc_index", "toc_index", "heading",
                          "narrative_body", "narrative_body"])
        original = self.store._internal_list_zh_nodes(self.run)
        summary = profile_run_regions(self.store, self.run)
        cached = self.store.get_node_features_internal(self.run)
        with patch("verist.epub.extract_node_features", side_effect=AssertionError("cache should be reused")):
            self.assertEqual(profile_run_regions(self.store, self.run), summary)
        self.assertEqual(cached, self.store.get_node_features_internal(self.run))
        self.assertEqual(original, self.store._internal_list_zh_nodes(self.run))
        self.assertEqual(summary["by_role"]["narrative_body"], 2)
        self.assertNotIn("合成正文边界", json.dumps(summary, ensure_ascii=False))
        profile_run_regions(self.store, self.run, feature_version="v1.1.test")
        self.assertEqual(len(self.store.get_node_features_internal(self.run, feature_version="v1.1.test")), len(cached))

    def test_feature_cache_foreign_key_and_batch_rollback(self):
        self.fixture()
        item = dict(node_id=self.nodes[0]["node_id"], features={"tag": "p"},
                    region_role="unknown", narrative_positive=0, signals=[])
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.save_node_features(self.run, [item, dict(item, node_id="nonexistent")])
        self.assertEqual(self.store.get_node_features_internal(self.run), [])
        self.store.save_node_features(self.run, [item])
        self.store.save_node_features(self.run, [dict(item, features={"tag": "p", "in_list": True})])
        rows = self.store.get_node_features_internal(self.run, self.nodes[0]["node_id"])
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["features"]["in_list"])

    def test_review_legacy_call_preserves_null_new_fields(self):
        self.fixture()
        self.store.save_review_record(self.run, self.record())
        row, = self.store.list_review_records_internal(self.run)
        for name in ("outcome", "reason_code", "defect_detected", "evidence_id", "rule_version",
                     "context_fingerprint", "defect_key"):
            self.assertIsNone(row[name])
        self.assertEqual(infer_review_outcome(row), "NEEDS_HUMAN_REVIEW")

    def test_review_three_state_defect_and_new_identifier_fields(self):
        self.fixture()
        for index, defect in enumerate((None, 0, 1)):
            self.store.save_review_record(self.run, self.record(f"t{index}", outcome="NEEDS_HUMAN_REVIEW",
                reason_code="AMBIGUOUS_EVIDENCE", defect_detected=defect, rule_version="v1.1",
                evidence_id="ev_01", context_fingerprint="ctx:abc-123", defect_key="defect:01"))
        self.assertEqual([r["defect_detected"] for r in self.store.list_review_records_internal(self.run)], [None, 0, 1])
        self.store.save_review_record(self.run, self.record("t2"))
        self.assertIsNone(self.store.list_review_records_internal(self.run)[2]["outcome"])

    def test_review_enums_defect_and_free_text_identifiers_rejected(self):
        self.fixture()
        self.assertEqual(REVIEW_OUTCOMES, ("KEEP_ORIGINAL", "AUTO_APPROVED", "NEEDS_HUMAN_REVIEW",
                                          "UNCHECKABLE", "SKIPPED_LAYOUT_PROTECTED"))
        for name, values in {
            "outcome": ["APPROVED", "这是自由文本"],
            "reason_code": ["ERR_ARBITRARY_NEW_CODE", "原文中的秘密内容", "AMBIGUOUS_EVIDENCE followed by text"],
            "defect_detected": [-1, 2, True, 0.0, "1"],
            **{k: ["正文泄漏", "has spaces", "../path", "x\ny", ""] for k in
               ("rule_version", "context_fingerprint", "defect_key", "evidence_id")},
        }.items():
            for value in values:
                with self.subTest(field=name, value=value), self.assertRaisesRegex(ValueError, "^ERR_REVIEW_RECORD$"):
                    self.store.save_review_record(self.run, self.record(**{name: value}))
        self.assertEqual(self.store.list_review_records_internal(self.run), [])

    def test_legacy_outcome_mapping_is_conservative_and_read_only(self):
        base = self.record()
        for fields, expected in (({}, "NEEDS_HUMAN_REVIEW"),
                ({"checker_verdict": "REJECTED_KEEP_ORIGINAL"}, "NEEDS_HUMAN_REVIEW"),
                ({"checker_verdict": "LLM_ERROR"}, "UNCHECKABLE"),
                ({"checker_verdict": "SKIPPED_COMPLEX_MARKUP"}, "SKIPPED_LAYOUT_PROTECTED"),
                ({"maker_decision": "KEEP_ORIGINAL", "checker_verdict": "SKIPPED"}, "KEEP_ORIGINAL"),
                ({"checker_verdict": "APPROVED", "patch_id": "p1"}, "AUTO_APPROVED"),
                ({"outcome": "UNCHECKABLE"}, "UNCHECKABLE")):
            record = {**base, **fields}
            before = dict(record)
            self.assertEqual(infer_review_outcome(record), expected)
            self.assertEqual(before, record)

    def test_review_evidence_roundtrip_and_all_mutation_paths_blocked(self):
        self.fixture()
        self.store.grant_scope(self.run, grant_all=True)
        evidence = self.evidence()
        self.store.save_review_evidence(self.run, evidence)
        row = self.store.get_review_evidence_internal(self.run, "ev_01")
        for key, value in evidence.items():
            self.assertEqual(row[key], value)
        for sql in ("UPDATE review_evidences SET stage_a_json='{}' WHERE evidence_id='ev_01'",
                    "DELETE FROM review_evidences WHERE evidence_id='ev_01'",
                    "INSERT OR REPLACE INTO review_evidences SELECT * FROM review_evidences WHERE evidence_id='ev_01'"):
            with self.subTest(sql=sql), self.assertRaisesRegex(sqlite3.IntegrityError, "ERR_IMMUTABLE_EVIDENCE"):
                with self.store._db:
                    self.store._db.execute(sql)
        self.assertEqual(row, self.store.get_review_evidence_internal(self.run, "ev_01"))
        other_run = init_run_from_epub(self.store, self.config, self.source)["run_id"]
        with self.assertRaisesRegex(ValueError, "ERR_REVIEW_EVIDENCE_NOT_FOUND"):
            self.store.get_review_evidence_internal(other_run, "ev_01")

    def test_evidence_requires_scope_and_writable_subset(self):
        self.fixture()
        with self.assertRaisesRegex(ValueError, "ERR_OUT_OF_SCOPE"):
            self.store.save_review_evidence(self.run, self.evidence())
        self.store.grant_scope(self.run, grant_all=True)
        with self.assertRaisesRegex(ValueError, "ERR_REVIEW_EVIDENCE$"):
            self.store.save_review_evidence(self.run, dict(self.evidence(), read_node_ids=[]))

    def test_unresolved_projection_is_zero_spoiler_with_legacy_and_unprocessed(self):
        self.fixture('<h1>PRIVATE_TITLE_SENTINEL</h1><p>PRIVATE_BODY_SENTINEL</p>')
        self.store.save_triage_items(self.run, [dict(task_id=f"t{i}", align_id="a0", kind="surface_anomaly",
                severity="low", zh_node_ids=[self.nodes[i % 2]["node_id"]], en_node_ids=[], metrics={}) for i in range(5)])
        self.store.save_review_record(self.run, self.record("t0", outcome="NEEDS_HUMAN_REVIEW",
                                     reason_code="AMBIGUOUS_EVIDENCE", defect_detected=1))
        self.store.save_review_record(self.run, self.record("t1", outcome="UNCHECKABLE", reason_code="SCOPE_GAP"))
        self.store.save_review_record(self.run, self.record("t2", rejection_code="ERR_PRIVATE_SECRET_SENTINEL"))
        self.store.save_review_record(self.run, {**self.record("t3"), "maker_decision": "KEEP_ORIGINAL", "checker_verdict": "SKIPPED"})
        rows = self.store.list_unresolved_items(self.run)
        self.assertEqual([r["task_id"] for r in rows], ["t0", "t1", "t2", "t4"])
        self.assertIsNone(rows[-1]["outcome"])
        self.assertEqual(rows[-1]["reason_code"], "NOT_REVIEWED")
        for row in rows:
            self.assertEqual(set(row), {"item_id", "task_id", "node_id", "spine_index", "kind", "outcome", "reason_code", "defect_detected"})
            self.assertIn(row["reason_code"], REVIEW_REASON_CODES)
        payload = json.dumps(rows, ensure_ascii=False)
        for secret in ("PRIVATE_TITLE_SENTINEL", "PRIVATE_BODY_SENTINEL", "PRIVATE_SECRET_SENTINEL", str(self.source)):
            self.assertNotIn(secret, payload)
        self.assertEqual(len(self.store.list_unresolved_items(self.run, outcome="UNCHECKABLE")), 1)
        self.assertEqual(len(self.store.list_unresolved_items(self.run, limit=1)), 1)
        self.assertEqual(self.store.list_unresolved_items(self.run, limit=0), [])
        for options in ({"limit": -1}, {"limit": True}, {"outcome": "free prose"}):
            with self.assertRaises(ValueError):
                self.store.list_unresolved_items(self.run, **options)

    def test_export_receipt_roundtrip_and_validation(self):
        self.fixture()
        receipt = dict(export_id="export_1", mode="clean", out_sha256="a" * 64, applied_patch_ids=["p1"],
            normal_edit_count=1, restore_edit_count=0, authorized_nodes=1, total_nodes=len(self.nodes),
            pending_human_review_count=2, uncheckable_count=3, unprocessed_count=4, layout_skipped_count=5)
        self.store.save_export_receipt(self.run, receipt)
        row, = self.store.list_export_receipts(self.run)
        for key, value in receipt.items():
            self.assertEqual(row[key], value)
        for fields in ({"mode": "other"}, {"out_sha256": "bad"}, {"total_nodes": 0},
                       {"uncheckable_count": -1}, {"normal_edit_count": True}):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "ERR_EXPORT_RECEIPT"):
                self.store.save_export_receipt(self.run, {**receipt, **fields})

    def test_glossary_only_high_1_to_1_consensus_but_inline_anchors_survive(self):
        for relation, confidence, expected in (("1:1", "high", True), ("1:2", "high", False),
                ("2:1", "high", False), ("1:1", "gray", False), ("1:1", "low", False)):
            with self.subTest(relation=relation, confidence=confidence):
                self.fixture("<p>星岚。</p>" * 6 + "<p>青石（Bluestone）</p>")
                english = self.book("<p>Aster waits.</p>" * 6)
                self.store.save_en_nodes(self.run, [{**n, "en_node_id": n["node_id"]} for n in extract_epub(english)["nodes"]])
                en = self.store._internal_list_en_nodes(self.run)
                alignments = [dict(align_id=f"a{i}", seq=i, relation=relation, confidence=confidence,
                    zh_node_ids=[n["node_id"] for n in self.nodes[2*i:2*i+2]] if relation == "1:2"
                    else [self.nodes[i]["node_id"]],
                    en_node_ids=[n["en_node_id"] for n in en[2*i:2*i+2]] if relation == "2:1"
                    else [en[i]["en_node_id"]],
                    score=0.99, length_ratio=1.0) for i in range(3)]
                self.store.save_alignments(self.run, alignments)
                mine_glossary(self.store, self.run)
                terms = {t["en_term"]: t for t in self.store.list_glossary_terms_internal(self.run)}
                self.assertEqual("Aster" in terms, expected)
                self.assertEqual(terms["Bluestone"]["source"], "inline_bilingual")

    def test_g01_g08_explicit_identity_survives_low_consensus_without_alerts(self):
        for hits in (3, 14):
            with self.subTest(hits=hits):
                self.fixture("<p>艾莉琳（Aelin）</p><p>艾莉玲。</p><p>艾莉玲。</p>"
                             "<p>星岚（Aelin）</p><p>艾莉琳（Aelin）</p>")
                english = self.book("".join("<p>" + "Aelin waits. " * count + "</p>"
                                            for count in (hits, 50, 50 - hits)))
                self.store.save_en_nodes(self.run, [dict(n, en_node_id=n["node_id"])
                                                   for n in extract_epub(english)["nodes"]])
                ids = [n["node_id"] for n in self.nodes]
                self.store.save_alignments(self.run, [
                    dict(align_id=f"a{i}", seq=i, relation="1:1", confidence="high",
                         zh_node_ids=[ids[i]], en_node_ids=[n["en_node_id"]], score=0.99, length_ratio=1.0)
                    for i, n in enumerate(self.store._internal_list_en_nodes(self.run)[:3])])
                self.store.grant_scope(self.run, grant_all=True)
                mine_glossary(self.store, self.run)
                term, = self.store.list_glossary_terms_internal(self.run)
                self.assertEqual((term["preferred_zh"], term["source"], term["consensus_ratio"]),
                                 ("艾莉琳", "inline_bilingual", hits / 100))
                self.assertEqual(term["evidence_node_ids"], ids[:5])
                self.assertTrue({"艾莉玲", "星岚"} <= set(term["variants"]))
                summary = run_triage(self.store, self.run)
                self.assertGreater(summary["diagnostics"]["glossary_low_consensus"], 0)
                self.assertFalse([t for t in export_tasks(self.store, self.run)["tasks"]
                                  if t["metrics"]["subkind"] == "glossary_variant"])
                self.assertEqual(self.store.list_glossary_terms_internal(self.run), [term])

    def test_glossary_epoch_stable_order_and_exact_semantic_fields(self):
        terms = [dict(term_id="t1", en_term="Aster", preferred_zh="星岚", source="majority_consensus"),
                 dict(term_id="t2", en_term="Bluestone", preferred_zh="青石", source="inline_bilingual")]
        epoch = glossary_epoch(terms)
        self.assertRegex(epoch, r"^[0-9a-f]{16}$")
        self.assertEqual(epoch, glossary_epoch(reversed(terms)))
        self.assertEqual(epoch, glossary_epoch([{**t, "en_count": 99} for t in terms]))
        for field in ("term_id", "en_term", "preferred_zh", "source"):
            altered = [dict(terms[0], **{field: "changed"}), terms[1]]
            self.assertNotEqual(epoch, glossary_epoch(altered))
        self.assertEqual(glossary_epoch([]), glossary_epoch([]))


class LegacyMigrationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1] / ".runtime/tests" / ("legacy1b-" + uuid.uuid4().hex)
        self.root.mkdir(parents=True)
        self.db_path = self.root / "verist.sqlite"
        # Authentic legacy layout, declared independently of the new Store DDL.
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.executescript("""
                CREATE TABLE runs(run_id TEXT PRIMARY KEY, status TEXT NOT NULL,
                    zh_source_path TEXT NOT NULL, zh_sha256 TEXT NOT NULL, en_source_path TEXT, en_sha256 TEXT,
                    config_sha256 TEXT NOT NULL, config_json TEXT NOT NULL, style_baseline TEXT NOT NULL,
                    structure_json TEXT NOT NULL, pause_state TEXT, created_at TEXT NOT NULL);
                CREATE TABLE review_records(run_id TEXT NOT NULL REFERENCES runs(run_id), task_id TEXT NOT NULL,
                    engine TEXT NOT NULL, maker_decision TEXT NOT NULL, checker_verdict TEXT NOT NULL,
                    patch_id TEXT, rejection_code TEXT, created_at TEXT NOT NULL, PRIMARY KEY(run_id,task_id));
                INSERT INTO runs VALUES('legacy','SLICED','synthetic.epub','abc',NULL,NULL,'cfg','{}','{}','[]',NULL,'old');
                INSERT INTO review_records VALUES('legacy','t0','legacy','PROPOSE_PATCH','GUARD_REJECTED',NULL,'ERR_OLD','old');
            """)

    def test_legacy_schema_rows_and_repeated_opens(self):
        for _ in range(2):
            with Store(self.root) as store:
                row, = store.list_review_records_internal("legacy")
                self.assertEqual(row["created_at"], "old")
                self.assertIsNone(row["outcome"])
                self.assertEqual(infer_review_outcome(row), "NEEDS_HUMAN_REVIEW")
                self.assertIsNone(store.get_run("legacy")["label"])
                columns = [r["name"] for r in store._db.execute("PRAGMA table_info(review_records)")]
                self.assertEqual(len(columns), 15)
                self.assertEqual(len(set(columns)), 15)
                self.assertEqual(store._db.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(store.get_node_features_internal("legacy"), [])

    def test_partial_previous_migration_and_explicit_column_insert(self):
        with closing(sqlite3.connect(self.db_path)) as db, db:
            # Different column order from a fresh database is explicitly supported.
            db.execute("ALTER TABLE review_records ADD COLUMN context_fingerprint TEXT")
            db.execute("ALTER TABLE review_records ADD COLUMN outcome TEXT")
        with Store(self.root) as store:
            record = dict(task_id="t1", engine="test", maker_decision="KEEP_ORIGINAL", checker_verdict="SKIPPED",
                          context_fingerprint="ctx:abc", outcome="KEEP_ORIGINAL", reason_code="NO_DEFECT")
            store.save_review_record("legacy", record)
            row = store.list_review_records_internal("legacy")[1]
            for field in ("context_fingerprint", "outcome", "reason_code"):
                self.assertEqual(row[field], record[field])

    def test_failed_migration_rolls_back_all_added_columns_and_tables(self):
        connect = sqlite3.connect

        def reject_feature_table(*args, **kwargs):
            db = connect(*args, **kwargs)
            db.set_authorizer(lambda action, name, *rest: sqlite3.SQLITE_DENY
                              if action == sqlite3.SQLITE_CREATE_TABLE and name == "node_features" else sqlite3.SQLITE_OK)
            return db

        with patch("verist.store.sqlite3.connect", side_effect=reject_feature_table):
            with self.assertRaises(sqlite3.DatabaseError):
                Store(self.root)
        with closing(connect(self.db_path)) as db, db:
            self.assertEqual(len(db.execute("PRAGMA table_info(review_records)").fetchall()), 8)
            self.assertEqual(db.execute("SELECT name FROM sqlite_master WHERE name='review_evidences'").fetchall(), [])
            self.assertNotIn("label", {r[1] for r in db.execute("PRAGMA table_info(runs)")})
        with Store(self.root) as store:
            self.assertEqual(len(store._db.execute("PRAGMA table_info(review_records)").fetchall()), 15)


if __name__ == "__main__":
    unittest.main()
