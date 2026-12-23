"""Step 4A: synthetic EPUBs, injected external tools, real local API adapters."""

from contextlib import closing, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.request import urlopen
import uuid

from fastapi.testclient import TestClient

from golden_epub import (CORRECTED, PLAIN, SECRET, SECRET_TITLE, SHARED_PATH,
                         IMAGE_PATH, SECRET_PATH, build_epub, xhtml)
from verist.cli import build_parser, main
from verist.config import load_config
from verist.desktop import run_desktop
from verist.epub import extract_epub, file_sha256, init_run_from_epub
from verist.epubcheck import check_epub, resolve_epubcheck_tools
from verist.mcp_server import build_tools, create_server
from verist.patch import import_patches
from verist.review import review_run
from verist.source_select import convert_to_epub, select_english_source
from verist.store import Store
from verist.triage import export_tasks
from verist.web import _pick_local_files, _run_job, create_app, serve_web


class Step4Tests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1] / ".runtime/tests" / ("step4-" + uuid.uuid4().hex)
        self.root.mkdir(parents=True)
        self.config_path = self.root / "verist.toml"
        self.config_path.write_text('[paths]\nworkspace_dir = "workspace"\n', encoding="utf-8")
        self.cfg = load_config(self.config_path)
        self.store = Store(self.cfg.workspace_dir)
        self.addCleanup(self.store.close)
        self.zh = build_epub(self.root / "PRIVATE_FILENAME.epub")
        self.run = init_run_from_epub(self.store, self.cfg, self.zh)
        self.run_id = self.run["run_id"]
        self.nodes = extract_epub(self.zh)["nodes"]
        self.node = next(n for n in self.nodes if n["raw_text"] == PLAIN)
        self.hidden = next(n for n in self.nodes if SECRET in n["raw_text"])
        self.client = TestClient(create_app(self.config_path))
        self.addCleanup(self.client.close)

    def safe(self, value):
        encoded = json.dumps(value, ensure_ascii=False)
        for secret in (SECRET, SECRET_TITLE, self.zh.name, PLAIN, "Traceback"):
            self.assertNotIn(secret, encoded)
        return value

    def candidate(self, name, count, text):
        return build_epub(self.root / name, overrides={
            SHARED_PATH: xhtml("".join(f"<p>{text}</p>" for _ in range(count))),
            IMAGE_PATH: xhtml(""), SECRET_PATH: xhtml("")})

    def test_web_review_scope_and_kinds_preflight(self):
        url = f"/api/runs/{self.run_id}"
        # Initialize AnyIO's worker class before mocking the job thread factory;
        # otherwise this test alone can mock AnyIO's lazy Thread superclass too.
        self.assertEqual(self.client.get("/api/health").status_code, 200)
        with patch("verist.web.threading.Thread") as thread:
            response = self.client.post(url + "/review", json={})
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json(), {"error": "ERR_SCOPE_EMPTY"})
            self.assertEqual(self.store.list_jobs(self.run_id), [])
            thread.assert_not_called()
            response = self.client.post(url + "/scope", json={"grant_all": True})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["granted_count"], len(self.nodes))
            kinds = ["suspected_omission", "surface_anomaly"]
            for body in ({"kinds": []}, {"kinds": ["unknown"]},
                         {"kind": "alignment_drift", "kinds": kinds}):
                response = self.client.post(url + "/review", json=body)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json(), {"error": "ERR_TRIAGE_KIND"})
            thread.assert_not_called()
            response = self.client.post(url + "/review", json={"kinds": kinds, "limit": 2})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(thread.call_args.kwargs["args"][-1], {
                "kind": None, "kinds": kinds, "limit": 2,
                "max_wall_sec": None, "force_recheck": False})
            thread.return_value.start.assert_called_once_with()
        self.safe(self.client.get(url + "/overview").json()["pending_tasks"])

    def test_cli_grant_scope_all(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            status = main(["grant-scope", "--config", str(self.config_path),
                           "--run-id", self.run_id, "--all"])
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(stdout.getvalue())["granted_count"], len(self.nodes))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["grant-scope", "--run-id", self.run_id,
                                       "--all", "--nodes", self.node["node_id"]])

    def test_web_review_kinds_through_background_worker(self):
        self.store.grant_scope(self.run_id, grant_all=True)
        self.store.save_alignments(self.run_id, [dict(
            align_id="a0", seq=0, relation="1:1", zh_node_ids=[self.node["node_id"]],
            en_node_ids=[], score=0.9, confidence="high", length_ratio=1.0)])
        kinds = ["suspected_omission", "surface_anomaly", "alignment_drift"]
        self.store.save_triage_items(self.run_id, [dict(
            task_id=f"t{i}", align_id="a0", kind=kind, severity="medium",
            zh_node_ids=[self.node["node_id"]], en_node_ids=[], metrics={})
            for i, kind in enumerate(kinds)])
        llm = Mock()
        llm.complete_json.return_value = dict(
            decision="KEEP_ORIGINAL", op="replace_text", category="typo",
            target_node_id=self.node["node_id"], new_text="", reason="Synthetic review")
        finished = threading.Event()

        def worker(*args):
            try:
                _run_job(*args)
            finally:
                finished.set()

        def review(store, run_id, **options):
            return review_run(store, run_id, llm=llm, **options)

        with patch("verist.web.review_run", side_effect=review), \
                patch("verist.web._run_job", side_effect=worker):
            response = self.client.post(f"/api/runs/{self.run_id}/review", json={"kinds": kinds[:2]})
            self.assertEqual(response.status_code, 200)
            self.assertTrue(finished.wait(10), "Review worker did not finish")
        job = self.store.get_job(response.json()["job_id"])
        self.assertEqual(job["status"], "SUCCEEDED")
        self.assertEqual(job["result"]["status"], "PATCHED")
        self.assertEqual([r["task_id"] for r in self.store.list_review_records_internal(self.run_id)],
                         ["t0", "t1"])
        pending = self.safe(self.client.get(f"/api/runs/{self.run_id}/overview").json()["pending_tasks"])
        self.assertEqual(pending, {"authorized_total": 3, "authorized_pending": 1,
                                  "pending_by_kind": {"alignment_drift": 1},
                                  "hidden_out_of_scope_count": 0})

    def test_tasks_unreviewed_only_preserves_scope_counts(self):
        self.store.grant_scope(self.run_id, nodes=self.node["node_id"])
        nodes = [self.node, self.node, self.node, self.hidden]
        self.store.save_alignments(self.run_id, [dict(
            align_id=f"a{i}", seq=i, relation="1:1", zh_node_ids=[node["node_id"]],
            en_node_ids=[], score=0.9, confidence="high", length_ratio=1.0)
            for i, node in enumerate(nodes)])
        self.store.save_triage_items(self.run_id, [dict(
            task_id=f"t{i}", align_id=f"a{i}", kind="surface_anomaly", severity="medium",
            zh_node_ids=[node["node_id"]], en_node_ids=[], metrics={})
            for i, node in enumerate(nodes)])
        for task_id in ("t0", "t3"):
            self.store.save_review_record(self.run_id, dict(
                task_id=task_id, engine="external_agent", maker_decision="KEEP_ORIGINAL",
                checker_verdict="SKIPPED"))
        url = f"/api/runs/{self.run_id}/tasks"
        for unreviewed_only, expected in ((False, ["t0", "t1", "t2"]),
                                          (True, ["t1", "t2"])):
            with self.subTest(unreviewed_only=unreviewed_only):
                exported = export_tasks(self.store, self.run_id, unreviewed_only=unreviewed_only)
                response = self.client.get(url, params={
                    "unreviewed_only": str(unreviewed_only).lower()})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), exported)
                self.assertEqual([t["task_id"] for t in exported["tasks"]], expected)
                self.assertEqual(exported["total_authorized_tasks"], len(expected))
                self.assertEqual(exported["returned_count"], len(expected))
                self.assertEqual(exported["hidden_out_of_scope_count"], 1)
                self.assertNotIn(SECRET, json.dumps(exported, ensure_ascii=False))
                limited = export_tasks(self.store, self.run_id, limit=1,
                                       unreviewed_only=unreviewed_only)
                self.assertEqual(limited["total_authorized_tasks"], len(expected))
                self.assertEqual(limited["returned_count"], 1)
        self.assertEqual(self.client.get(url).json(), export_tasks(self.store, self.run_id))

    def test_selection_ranking_and_init_are_anonymous(self):
        count = sum(not n["image_only"] for n in self.nodes)
        matched = self.candidate("MATCHED_SECRET.epub", count, "A quiet traveller waits beside the river. " * 2)
        mismatch = self.candidate("MISMATCH_SECRET.epub", 150, SECRET)
        result = self.safe(select_english_source(self.store, self.cfg, self.zh,
                                                 [mismatch, matched, self.root / "missing.epub"], init_run=True))
        self.assertEqual(result["recommended_index"], 1)
        self.assertEqual(result["candidates"][0]["candidate_id"], "cand_02")
        self.assertGreater(result["candidates"][0]["compatibility_score"], result["candidates"][1]["compatibility_score"])
        self.assertEqual(result["candidates"][-1]["status"], "error")
        self.assertNotIn("source_path", json.dumps(result))
        self.assertNotIn("MATCHED_SECRET", json.dumps(result))
        self.assertIn("run_id", result["run"])

    def test_selection_invalid_and_failed_inputs(self):
        for paths in ([], "filename.epub", None):
            with self.assertRaisesRegex(ValueError, "^ERR_INVALID_INPUT$"):
                select_english_source(self.store, self.cfg, self.zh, paths)
        result = select_english_source(self.store, self.cfg, self.zh, [self.root / "bad.pdf"])
        self.assertIsNone(result["recommended_index"])
        self.assertEqual(result["candidates"][0]["error_code"], "ERR_UNSUPPORTED_FORMAT")
        with self.assertRaisesRegex(ValueError, "^ERR_NO_VALID_SOURCE$"):
            select_english_source(self.store, self.cfg, self.zh, [self.root / "bad.pdf"], init_run=True)

    def test_tolerant_candidate_and_parse_failure(self):
        source_extract = extract_epub

        def tolerant_only(path, *, tolerant=False):
            if Path(path) != self.zh and not tolerant:
                raise ValueError("ERR_INVALID_EPUB")
            return source_extract(path, tolerant=tolerant)

        en = self.candidate("tolerant.epub", 4, "Quiet synthetic prose.")
        with patch("verist.source_select.extract_epub", side_effect=tolerant_only):
            result = select_english_source(self.store, self.cfg, self.zh, [en])
        self.assertEqual(result["candidates"][0]["parse_mode"], "tolerant")
        broken = self.root / "broken.epub"
        broken.write_bytes(b"not an epub")
        result = self.safe(select_english_source(self.store, self.cfg, self.zh, [broken]))
        self.assertEqual(result["candidates"][0]["parse_mode"], "failed")

    def test_conversion_cache_integrity_readonly_and_auto_init(self):
        src = self.root / "PRIVATE.azw3"
        src.write_bytes(b"synthetic azw3 input")
        before = file_sha256(src)
        calls = []

        def runner(tool, source, target, timeout):
            calls.append(source)
            shutil.copyfile(self.zh, target)
            return SimpleNamespace(returncode=0)

        with patch("verist.source_select.resolve_calibre_tool", return_value=Path("fake-tool")):
            first = convert_to_epub(src, self.store.root, self.cfg.data, runner=runner)
            second = convert_to_epub(src, self.store.root, self.cfg.data, runner=runner)
            self.assertFalse(first["cached"])
            self.assertTrue(second["cached"])
            self.assertEqual(len(calls), 1)
            Path(first["epub_path"]).write_bytes(b"tampered")
            convert_to_epub(src, self.store.root, self.cfg.data, runner=runner)
            self.assertEqual(len(calls), 2)
            with patch("verist.source_select.subprocess.run", side_effect=lambda args, **kw:
                       runner(args[0], args[1], args[2], kw["timeout"])):
                run = init_run_from_epub(self.store, self.cfg, self.zh, src)
        self.assertEqual(file_sha256(src), before)
        self.assertEqual(run["en_sha256"], file_sha256(self.zh))
        self.assertEqual(run["en_source_path"], first["epub_path"])
        passthrough = convert_to_epub(self.zh, self.store.root, self.cfg.data)
        self.assertFalse(passthrough["converted"])
        self.assertFalse(passthrough["cached"])

    def test_conversion_error_codes(self):
        src = self.root / "book.MOBI"
        src.write_bytes(b"input")
        with patch("verist.source_select.resolve_calibre_tool", return_value=None):
            with self.assertRaisesRegex(ValueError, "^ERR_CALIBRE_MISSING$"):
                convert_to_epub(src, self.store.root, self.cfg.data)
        for effect in (SimpleNamespace(returncode=1), SimpleNamespace(returncode=0),
                       subprocess.TimeoutExpired("SECRET filename", 1)):
            def runner(*args):
                if isinstance(effect, Exception):
                    raise effect
                return effect
            with patch("verist.source_select.resolve_calibre_tool", return_value=Path("fake")):
                with self.assertRaisesRegex(ValueError, "^ERR_CALIBRE_CONVERT$"):
                    convert_to_epub(src, self.store.root, self.cfg.data, runner=runner)

    def checker_runner(self, report, returncode=0):
        def runner(args, **kwargs):
            Path(args[args.index("--json") + 1]).write_text(json.dumps(report), encoding="utf-8")
            return SimpleNamespace(returncode=returncode)
        return runner

    def test_epubcheck_pass_fail_sanitization_and_cleanup(self):
        passed = check_epub(self.zh, self.cfg.data, runner=self.checker_runner({"messages": []}))
        self.assertTrue(passed["passed"])
        message = {"ID": "RSC-005", "severity": "ERROR", "message": SECRET,
                   "context": PLAIN, "locations": [{"path": SECRET_TITLE + ".xhtml", "line": 5, "column": 2}]}
        failed = self.safe(check_epub(self.zh, self.cfg.data, runner=self.checker_runner(
            {"checker": {"nError": 65}, "messages": [message] * 65}, 1)))
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["error_count"], 65)
        self.assertEqual(len(failed["messages"]), 50)
        self.assertEqual(set(failed["messages"][0]), {"id", "severity", "locations"})
        self.assertEqual(failed["messages"][0]["locations"][0]["line"], 5)
        self.assertEqual(list((self.store.root / "cache/epubcheck").iterdir()), [])

    def test_epubcheck_unavailable_exec_error_and_java_home(self):
        with patch("verist.epubcheck._tool_paths", return_value=(None, None)):
            self.assertEqual(check_epub(self.zh, self.cfg.data)["status"], "skipped_unavailable")
        with self.assertRaisesRegex(ValueError, "^ERR_INVALID_INPUT$"):
            check_epub(self.root / "missing", self.cfg.data)
        def broken(*args, **kwargs):
            raise OSError(SECRET)
        self.assertEqual(self.safe(check_epub(self.zh, self.cfg.data, runner=broken))["reason"], "ERR_EPUBCHECK_EXEC")
        self.assertEqual(check_epub(self.zh, self.cfg.data, runner=self.checker_runner([]))["status"], "error")
        home = self.root / "jdk"
        (home / "bin").mkdir(parents=True)
        (home / "bin/java.exe").touch()
        jar = self.root / "epubcheck.jar"
        jar.touch()
        with patch.dict("os.environ", {"JAVA_HOME": str(home)}), patch("verist.epubcheck.shutil.which", return_value=None):
            self.assertEqual(resolve_epubcheck_tools({"tools": {"epubcheck_jar": str(jar)}}),
                             {"available": True, "mode": "jar"})

    def test_web_health_create_select_overview_structure(self):
        self.assertEqual(self.client.get("/api/health").json()["status"], "ok")
        self.assertEqual(self.client.get("/").status_code, 200)
        created = self.safe(self.client.post("/api/runs", json={"zh_path": str(self.zh)}).json())
        self.assertIn("run_id", created)
        self.assertEqual(self.client.post("/api/select-source", json={"zh_path": str(self.zh),
                         "en_paths": [str(self.zh)]}).json()["recommended_index"], 0)
        self.safe(self.client.get("/api/runs").json())
        self.safe(self.client.get(f"/api/runs/{self.run_id}/overview").json())
        url = f"/api/runs/{self.run_id}"
        coverage = self.safe(self.client.get(url + "/structure").json())
        self.assertEqual(coverage["total_authorized"], 0)
        self.assertEqual(coverage["total_nodes"], len(self.nodes))
        self.assertEqual(self.client.post(url + "/scope", json={"nodes": self.node["node_id"], "label": "read"}).status_code, 200)
        coverage = self.client.get(url + "/structure").json()
        self.assertEqual(coverage["total_authorized"], 1)
        self.assertEqual(coverage["labels"], {"read": 1})
        self.assertEqual(sum(s["authorized_count"] for s in coverage["spine"]), 1)
        self.assertTrue(coverage["spine"][0]["first_node_id"])

    def test_run_label_migrates_old_database_and_preserves_snapshot(self):
        workspace = self.root / "legacy-workspace"
        workspace.mkdir()
        columns = ("run_id", "status", "zh_source_path", "zh_sha256", "en_source_path",
                   "en_sha256", "config_sha256", "config_json", "style_baseline",
                   "structure_json", "pause_state", "created_at")
        snapshot = dict(self.store._db.execute("SELECT * FROM runs WHERE run_id=?",
                                               (self.run_id,)).fetchone())
        with closing(sqlite3.connect(workspace / "verist.sqlite")) as db, db:
            db.execute("""CREATE TABLE runs (
                run_id TEXT PRIMARY KEY, status TEXT NOT NULL,
                zh_source_path TEXT NOT NULL, zh_sha256 TEXT NOT NULL,
                en_source_path TEXT, en_sha256 TEXT, config_sha256 TEXT NOT NULL,
                config_json TEXT NOT NULL, style_baseline TEXT NOT NULL,
                structure_json TEXT NOT NULL, pause_state TEXT, created_at TEXT NOT NULL)""")
            db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                       tuple(snapshot[key] for key in columns))
        with Store(workspace) as store:
            self.assertIsNone(store.get_run(self.run_id)["label"])
            renamed = self.safe(store.set_run_label(self.run_id, "  Test alias  "))
            self.assertEqual(renamed["label"], "Test alias")
            self.assertEqual(renamed["run_id"], self.run_id)
            for invalid in (42, False, [], "a\x00b", "a\nb", "x" * 81):
                with self.subTest(invalid=invalid):
                    with self.assertRaisesRegex(ValueError, "^ERR_RUN_LABEL$"):
                        store.set_run_label(self.run_id, invalid)
                    with self.assertRaisesRegex(ValueError, "^ERR_RUN_LABEL$"):
                        init_run_from_epub(store, self.cfg, self.zh, label=invalid)
                    self.assertEqual(store.get_run(self.run_id)["label"], "Test alias")
            for empty in (None, "", "   "):
                self.assertIsNone(store.set_run_label(self.run_id, empty)["label"])
            current = dict(store._db.execute("SELECT * FROM runs WHERE run_id=?",
                                            (self.run_id,)).fetchone())
            self.assertEqual({key: current[key] for key in columns},
                             {key: snapshot[key] for key in columns})
            self.assertEqual(store._db.execute("SELECT count(*) FROM events WHERE code='RUN_RENAMED'")
                             .fetchone()[0], 4)
            created = init_run_from_epub(store, self.cfg, self.zh, label="x" * 80)
            self.assertEqual(created["label"], "x" * 80)
        with Store(workspace) as store:
            self.assertIsNone(store.get_run(self.run_id)["label"])
            self.assertEqual(store.get_run(created["run_id"])["label"], "x" * 80)

    def test_web_run_label_create_rename_clear_and_select(self):
        response = self.client.post("/api/runs", json={"zh_path": str(self.zh), "label": "  Alias  "})
        self.assertEqual(response.status_code, 200)
        created = self.safe(response.json())
        run_id = created["run_id"]
        self.assertEqual(created["label"], "Alias")
        original = self.store.get_run(run_id)
        for label, expected in (("Renamed", "Renamed"), ("", None), (None, None)):
            response = self.client.patch(f"/api/runs/{run_id}", json={"label": label})
            self.assertEqual(response.status_code, 200)
            updated = self.safe(response.json())
            self.assertEqual(updated["run_id"], run_id)
            self.assertEqual(updated["label"], expected)
            listed = next(run for run in self.safe(self.client.get("/api/runs").json())["runs"]
                          if run["run_id"] == run_id)
            self.assertEqual(listed["label"], expected)
        self.assertEqual(self.store.get_run(run_id), {**original, "label": None})
        response = self.client.patch(f"/api/runs/{run_id}", json={"label": "a\nb"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"error": "ERR_RUN_LABEL"})
        response = self.client.post("/api/select-source", json={"zh_path": str(self.zh),
            "en_paths": [str(self.zh)], "init_run": True, "label": "Selected alias"})
        self.assertEqual(response.status_code, 200)
        selected = self.safe(response.json())["run"]
        self.assertEqual(selected["label"], "Selected alias")
        self.assertEqual(self.store.get_run(selected["run_id"])["label"], "Selected alias")

    def test_cli_run_label_parsing_and_dispatch(self):
        parser = build_parser()
        self.assertEqual(parser.parse_args(["init-run", "--zh", "z", "--label", "Alias"]).label, "Alias")
        self.assertEqual(parser.parse_args(["select-source", "--zh", "z", "--en", "e",
                                           "--label", "Alias"]).label, "Alias")
        for extra, expected in (([], None), (["--label", ""], ""), (["--label", "Alias"], "Alias")):
            args = parser.parse_args(["rename-run", "--run-id", "r", *extra])
            self.assertEqual(args.run_id, "r")
            self.assertEqual(args.label, expected)
        output = io.StringIO()
        with redirect_stdout(output):
            status = main(["init-run", "--zh", str(self.zh), "--label", "CLI alias",
                           "--config", str(self.config_path)])
        self.assertEqual(status, 0)
        created = json.loads(output.getvalue())
        self.assertEqual(created["label"], "CLI alias")
        for extra, expected in ((["--label", "Renamed"], "Renamed"), ([], None)):
            output = io.StringIO()
            with redirect_stdout(output):
                status = main(["rename-run", "--run-id", created["run_id"],
                               "--config", str(self.config_path), *extra])
            self.assertEqual(status, 0)
            renamed = self.safe(json.loads(output.getvalue()))
            self.assertEqual(renamed["run_id"], created["run_id"])
            self.assertEqual(renamed["label"], expected)
        output = io.StringIO()
        with redirect_stdout(output):
            status = main(["select-source", "--zh", str(self.zh), "--en", str(self.zh),
                           "--init-run", "--label", "Selected CLI", "--config", str(self.config_path)])
        self.assertEqual(status, 0)
        self.assertEqual(self.safe(json.loads(output.getvalue()))["run"]["label"], "Selected CLI")
        tools = build_tools(self.config_path)
        self.assertEqual(len(tools), 18)
        selected = self.safe(tools["verist_select_source"](
            str(self.zh), [str(self.zh)], init_run=True, label="MCP alias"))
        self.assertEqual(selected["run"]["label"], "MCP alias")

    def test_web_file_picker_single_multiple_cancel_and_invalid_role(self):
        picker = Mock()
        with TestClient(create_app(self.config_path, file_picker=picker)) as client:
            for body, paths in (({"role": "zh"}, [str(self.zh)]),
                                ({"role": "en", "multiple": True}, ["a.epub", "b.azw3"]),
                                ({"role": "en"}, [])):
                with self.subTest(body=body):
                    picker.return_value = paths
                    response = client.post("/api/dialog/pick-files", json=body)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json(), {"paths": paths})
                    picker.assert_called_with(body["role"], body.get("multiple", False))
            picker.reset_mock()
            response = client.post("/api/dialog/pick-files", json={"role": "invalid"})
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json(), {"error": "ERR_ARGUMENTS"})
            picker.assert_not_called()
            picker.side_effect = ValueError("ERR_DIALOG_FAILED")
            response = client.post("/api/dialog/pick-files", json={"role": "zh"})
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json(), {"error": "ERR_DIALOG_FAILED"})

    def test_file_picker_helper_isolated_normalized_and_sanitized(self):
        paths = ["C:/synthetic/../book.epub", "C:/synthetic/book.azw3"]
        with patch("verist.web.subprocess.run", return_value=SimpleNamespace(
                stdout=json.dumps(paths))) as runner:
            self.assertEqual(_pick_local_files("en", True), [os.path.normpath(p) for p in paths])
        args, kwargs = runner.call_args
        self.assertEqual(args[0][:2], [sys.executable, "-c"])
        self.assertEqual(kwargs["creationflags"], getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.assertTrue(kwargs["check"])
        for result in ("[]", "null", '[1]', "invalid JSON"):
            with patch("verist.web.subprocess.run", return_value=SimpleNamespace(stdout=result)):
                if result == "[]":
                    self.assertEqual(_pick_local_files("zh", False), [])
                else:
                    with self.assertRaisesRegex(ValueError, "^ERR_DIALOG_FAILED$"):
                        _pick_local_files("zh", False)
        with patch("verist.web.subprocess.run", side_effect=OSError(SECRET)):
            with self.assertRaisesRegex(ValueError, "^ERR_DIALOG_FAILED$"):
                _pick_local_files("zh", False)

    def desktop_server(self, app, sock):
        import uvicorn

        self.desktop_sock = sock
        self.desktop_port = sock.getsockname()[1]
        self.desktop_instance = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=self.desktop_port, log_level="warning"))
        return self.desktop_instance

    def test_file_picker_sets_dpi_before_tk_with_best_effort_fallback(self):
        with patch("verist.web.subprocess.run", return_value=SimpleNamespace(stdout="[]")) as runner:
            _pick_local_files("zh", False)
        script = runner.call_args.args[0][2]
        for primary_fails, fallback_fails in ((False, False), (True, False), (True, True)):
            with self.subTest(primary_fails=primary_fails, fallback_fails=fallback_fails):
                calls = Mock()
                if primary_fails:
                    calls.primary.side_effect = OSError()
                if fallback_fails:
                    calls.fallback.side_effect = OSError()
                ctypes = SimpleNamespace(windll=SimpleNamespace(
                    shcore=SimpleNamespace(SetProcessDpiAwareness=calls.primary),
                    user32=SimpleNamespace(SetProcessDPIAware=calls.fallback)))
                tkinter = SimpleNamespace(Tk=calls.root, filedialog=SimpleNamespace(
                    askopenfilename=lambda **kwargs: ""))
                with patch.dict(sys.modules, {"ctypes": ctypes, "tkinter": tkinter}), redirect_stdout(io.StringIO()):
                    exec(compile(script, "<file-picker>", "exec"), {})
                names = [call[0] for call in calls.mock_calls]
                self.assertLess(names.index("primary"), names.index("root"))
                calls.primary.assert_called_once_with(1)
                if primary_fails:
                    self.assertLess(names.index("fallback"), names.index("root"))
                    calls.fallback.assert_called_once_with()
                else:
                    calls.fallback.assert_not_called()
                calls.root.return_value.destroy.assert_called_once_with()

    def test_desktop_lifecycle_serves_local_api_and_cleans_up(self):
        window = Mock()

        def start():
            with urlopen(f"http://127.0.0.1:{self.desktop_port}/api/health", timeout=2) as response:
                self.assertEqual(json.load(response)["status"], "ok")

        port = run_desktop(self.config_path, webview_module=SimpleNamespace(
            create_window=window, start=start), server_factory=self.desktop_server)
        self.assertGreater(port, 0)
        window.assert_called_once_with(
            "Verist — 零剧透双语校对控制台", f"http://127.0.0.1:{port}/",
            width=1280, height=840, min_size=(900, 620))
        self.assertTrue(self.desktop_instance.should_exit)
        self.assertFalse(self.desktop_instance.servers[0].is_serving())
        self.assertEqual(self.desktop_sock.fileno(), -1)

    def test_desktop_runs_without_standard_streams(self):
        window = Mock()
        with patch("sys.stdout", None), patch("sys.stderr", None):
            port = run_desktop(self.config_path, webview_module=SimpleNamespace(
                create_window=window, start=lambda: None))
        self.assertGreater(port, 0)
        self.assertEqual(window.call_args.args[1], f"http://127.0.0.1:{port}/")

    def test_desktop_passes_icon_and_sets_windows_app_id_before_window(self):
        calls = Mock()

        def start(*, icon=None):
            self.assertTrue(Path(icon).is_file())
            self.assertEqual(Path(icon).name, "verist.ico")
            calls.start()

        windll = SimpleNamespace(shell32=SimpleNamespace(
            SetCurrentProcessExplicitAppUserModelID=calls.app_id))
        with patch("verist.desktop.sys.platform", "win32"), patch("ctypes.windll", windll, create=True):
            run_desktop(self.config_path, webview_module=SimpleNamespace(
                create_window=calls.window, start=start), server_factory=self.desktop_server)
        self.assertEqual([call[0] for call in calls.mock_calls], ["app_id", "window", "start"])
        calls.app_id.assert_called_once_with("Verist.Desktop.App")

    def test_desktop_missing_webview_cleans_up(self):
        with patch.dict(sys.modules, {"webview": None}):
            with self.assertRaisesRegex(ValueError, "^ERR_DESKTOP_DEPENDENCY$"):
                run_desktop(self.config_path, server_factory=self.desktop_server)
        self.assertTrue(self.desktop_instance.should_exit)
        self.assertEqual(self.desktop_sock.fileno(), -1)

    def test_desktop_failed_server_cleans_up(self):
        server = SimpleNamespace(started=False, should_exit=False, run=lambda **kwargs: None)
        sockets = []

        def factory(app, sock):
            sockets.append(sock)
            return server

        with self.assertRaisesRegex(ValueError, "^ERR_DESKTOP_SERVER$"):
            run_desktop(self.config_path, webview_module=Mock(), server_factory=factory)
        self.assertTrue(server.should_exit)
        self.assertEqual(sockets[0].fileno(), -1)

    def test_web_scope_and_original_diff(self):
        url = f"/api/runs/{self.run_id}/patches"
        response = self.client.get(url, params={"node_id": self.hidden["node_id"]})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json(), {"error": "ERR_OUT_OF_SCOPE"})
        self.store.grant_scope(self.run_id, nodes=self.node["node_id"])
        report = import_patches(self.store, self.run_id, [{"patch_id": "p_diff", "run_id": self.run_id,
            "book_sha256": self.run["zh_sha256"], "node_id": self.node["node_id"], "op": "replace_text",
            "category": "typo", "old_text_sha256": self.node["text_sha256"], "new_text": CORRECTED,
            "reason": "synthetic correction", "verdict": "APPROVED"}]).to_dict()
        self.assertTrue(report["results"][0]["stored"])
        items = self.client.get(url).json()["patches"]
        self.assertEqual(items[0]["original_text"], PLAIN)
        self.assertEqual(items[0]["new_text"], CORRECTED)
        self.assertNotIn("original_text", self.client.get(url, params={"include_original": False}).json()["patches"][0])
        self.assertNotIn("original_text", self.store.query_report(self.run_id)["patches"][0])
        self.assertNotIn(SECRET, json.dumps(items))

    def test_web_host_validation_and_sanitized_errors(self):
        for host in ("evil.test", "localhost.evil", "127.0.0.1@evil", "[::2]"):
            response = self.client.get("/api/health", headers={"host": host})
            self.assertEqual(response.status_code, 403)
            self.assertEqual(response.json(), {"error": "ERR_FORBIDDEN_HOST"})
        for host in ("localhost:8765", "[::1]:8765", "127.0.0.1"):
            self.assertEqual(self.client.get("/api/health", headers={"host": host}).status_code, 200)
        response = self.client.post("/api/runs", json={"zh_path": {"bad": SECRET}})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"error": "ERR_ARGUMENTS"})
        response = self.client.get(f"/api/runs/{SECRET}/overview")
        self.assertEqual(response.status_code, 404)
        self.safe(response.json())
        with patch("verist.web.init_run_from_epub", side_effect=RuntimeError(SECRET)):
            response = self.client.post("/api/runs", json={"zh_path": str(self.zh)})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"error": "ERR_INTERNAL"})
        with self.assertRaisesRegex(ValueError, "^ERR_NON_LOOPBACK_HOST$"):
            serve_web(host="0.0.0.0")

    def test_web_export_rejects_traversal_and_writes_managed_output(self):
        url = f"/api/runs/{self.run_id}/export"
        before = file_sha256(self.zh)
        for name in ("../escape.epub", "a\\escape.epub", "a/escape.epub", "a..b.epub", ""):
            response = self.client.post(url, json={"mode": "clean", "out_name": name})
            self.assertEqual(response.status_code, 400)
            self.safe(response.json())
        with patch("verist.web.check_epub", return_value={"status": "skipped_unavailable"}):
            result = self.safe(self.client.post(url, json={"mode": "clean", "check": True}).json())
        self.assertIn("epubcheck", result)
        self.assertTrue((self.store.root / "exports" / self.run_id / result["out_name"]).is_file())
        self.assertEqual(file_sha256(self.zh), before)

    def test_cli_and_mcp_additions(self):
        parser = build_parser()
        args = parser.parse_args(["select-source", "--zh", "z", "--en", "a", "--en", "b", "--init-run"])
        self.assertEqual(args.en, ["a", "b"])
        self.assertTrue(parser.parse_args(["export-epub", "--run-id", "r", "--mode", "clean", "--out", "o", "--check"]).check)
        self.assertEqual(parser.parse_args(["web"]).host, "127.0.0.1")
        args = parser.parse_args(["desktop", "--port", "0"])
        self.assertEqual(args.port, 0)
        self.assertEqual(args.command, "desktop")
        self.assertEqual(parser.parse_args(["desktop"]).port, 0)
        with patch("verist.desktop.run_desktop") as desktop:
            self.assertEqual(main(["desktop", "--config", str(self.config_path), "--port", "0"]), 0)
        desktop.assert_called_once_with(str(self.config_path), None, port=0)
        stdout = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
            status = main(["select-source", "--zh", str(self.zh), "--en", str(self.zh), "--config", str(self.config_path)])
        self.assertEqual(status, 0)
        self.assertEqual(self.safe(json.loads(stdout.getvalue()))["recommended_index"], 0)
        with patch("verist.cli.check_epub", return_value={"status": "passed"}), redirect_stdout(io.StringIO()):
            self.assertEqual(main(["check-epub", "--file", str(self.zh), "--config", str(self.config_path)]), 0)
        tools = build_tools(self.config_path)
        self.assertEqual(len(tools), 18)
        self.assertEqual(self.safe(tools["verist_select_source"](str(self.zh), [str(self.zh)]))["recommended_index"], 0)
        with patch("verist.mcp_server.check_epub", return_value={"status": "passed"}):
            self.assertEqual(tools["verist_check_epub"](str(self.zh))["status"], "passed")
        import asyncio

        listed = asyncio.run(create_server(self.config_path).list_tools())
        checker = next(t for t in listed if t.name == "verist_check_epub")
        self.assertTrue(checker.annotations.read_only_hint)


if __name__ == "__main__":
    unittest.main()
