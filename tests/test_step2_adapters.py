"""Focused adapter checks with synthetic EPUBs; no GPU or external agents."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch
import uuid

import anyio
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from golden_epub import SECRET, SECRET_TITLE, build_epub
from verist.cli import build_parser, main
from verist.config import load_config
from verist.epub import extract_epub, init_run_from_epub
from verist.mcp_server import create_server
from verist.runtime import PausedError
from verist.store import Store


ROOT = Path(__file__).resolve().parents[1]


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.root = ROOT / ".runtime" / "tests" / ("batch3-" + uuid.uuid4().hex)
        self.root.mkdir(parents=True)
        self.config_path = self.root / "verist.toml"
        self.config_path.write_text('[paths]\nworkspace_dir = "workspace"\n', encoding="utf-8")
        self.config = load_config(self.config_path)
        source = build_epub(self.root / "synthetic.epub")
        with Store(self.config.workspace_dir) as store:
            self.run_id = init_run_from_epub(store, self.config, source)["run_id"]
            nodes = extract_epub(source)["nodes"]
            store.save_en_nodes(self.run_id, [{**n, "en_node_id": n["node_id"]} for n in nodes])
            store.save_alignments(self.run_id, [
                {"align_id": f"a_{i}", "seq": i, "relation": "1:1",
                 "zh_node_ids": [n["node_id"]], "en_node_ids": [n["node_id"]],
                 "score": 0.1, "confidence": "low", "length_ratio": 1.0}
                for i, n in enumerate(nodes) if not n["image_only"]])
        self.node_id = next(n["node_id"] for n in nodes
                            if not n["image_only"] and SECRET not in n["raw_text"]
                            and SECRET_TITLE not in n["raw_text"])
        self.hidden_id = next(n["node_id"] for n in nodes if SECRET in n["raw_text"])
        self.server = create_server(self.config_path)
        self.tools = self.server.verist_tools

    def safe(self, result):
        value = json.dumps(result, ensure_ascii=False)
        self.assertNotIn(SECRET, value)
        self.assertNotIn(SECRET_TITLE, value)
        self.assertNotIn("Traceback", value)
        return result

    def cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main([*args, "--config", str(self.config_path)])
        self.safe(stdout.getvalue() + stderr.getvalue())
        return status, json.loads(stdout.getvalue() or stderr.getvalue())

    def wait_job(self, job_id):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            job = self.tools["verist_job_status"](job_id)
            if job["status"] not in ("PENDING", "RUNNING"):
                return self.safe(job)
            time.sleep(0.01)
        self.fail("Job did not terminate")

    def test_direct_tools_scope_triage_report_patch_export(self):
        t, run = self.tools, self.run_id
        self.assertEqual(len(t), 18)
        self.safe(t["verist_inspect_structure"](run))
        self.assertNotIn("error", self.safe(t["verist_run_triage"](run)))
        self.safe(t["verist_alignment_summary"](run))
        tasks = self.safe(t["verist_list_tasks"](run))
        self.assertEqual(tasks["returned_count"], 0)
        self.assertEqual(tasks["hidden_out_of_scope_count"], 0)
        self.assertEqual(t["verist_grant_scope"](run, nodes=self.node_id)["granted_count"], 1)
        self.safe(t["verist_run_triage"](run))
        tasks = self.safe(t["verist_list_tasks"](run, limit=1))
        self.assertEqual(tasks["returned_count"], 1)
        self.assertEqual(tasks["tasks"][0]["zh_nodes"][0]["node_id"], self.node_id)
        self.assertEqual(t["verist_query_report"](run, node_id=self.hidden_id),
                         {"error": "ERR_OUT_OF_SCOPE"})
        self.safe(t["verist_query_report"](run))
        rejected = t["verist_import_patches"](run, [{"new_text": SECRET}])
        self.assertEqual(self.safe(rejected)["imported_count"], 0)
        for mode in ("marked", "clean"):
            result = t["verist_export_epub"](run, mode, mode + ".epub", False)
            self.assertTrue(Path(self.safe(result)["output_path"]).is_file())

    def test_background_job_is_immediate_and_owns_connection(self):
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        thread_ids = []

        def align(store, run_id, *, force_continue):
            thread_ids.append(threading.get_ident())
            self.assertTrue(force_continue)
            entered.set()
            if not release.wait(5):
                raise RuntimeError("worker timed out")
            return store.get_alignment_summary(run_id)

        with patch("verist.mcp_server.align_run", side_effect=align):
            job = self.tools["verist_start_align"](self.run_id, True)
            self.assertEqual(job["status"], "PENDING")
            self.assertTrue(entered.wait(5))
            self.assertEqual(self.tools["verist_job_status"](job["job_id"])["status"], "RUNNING")
            release.set()
            finished = self.wait_job(job["job_id"])
        self.assertEqual(finished["status"], "SUCCEEDED")
        self.assertNotEqual(thread_ids[0], threading.get_ident())

    def test_background_pause_resume_and_failure_are_sanitized(self):
        def pause(store, run_id, **kwargs):
            state = store.pause(run_id, "PAUSED_INSUFFICIENT_VRAM", {"free_vram_mb": 0})
            raise PausedError("PAUSED_INSUFFICIENT_VRAM", state)

        with patch("verist.mcp_server.align_run", side_effect=pause):
            job = self.tools["verist_start_align"](self.run_id)
            self.assertEqual(self.wait_job(job["job_id"])["status"], "PAUSED")
        resumed = self.safe(self.tools["verist_resume_pause"](self.run_id, "handoff_external_agent"))
        self.assertIsNone(resumed["pause_state"])
        with patch("verist.mcp_server.align_run", side_effect=RuntimeError(SECRET)):
            job = self.tools["verist_start_align"](self.run_id)
            finished = self.wait_job(job["job_id"])
        self.assertEqual(finished["status"], "FAILED")
        self.assertEqual(finished["error_code"], "ERR_INTERNAL")
        with patch("verist.mcp_server.run_triage", side_effect=PausedError("PAUSED_INSUFFICIENT_VRAM", {})):
            self.assertEqual(self.tools["verist_run_triage"](self.run_id),
                             {"paused": True, "pause_state": {}})

    def test_cli_new_commands_and_pause(self):
        parser = build_parser()
        args = parser.parse_args(["export-tasks", "--run-id", self.run_id])
        self.assertEqual(args.limit, 50)
        self.assertIsNone(parser.parse_args(["mcp-serve"]).workspace)
        for action in ("continue_conservative", "retry_local_llm", "handoff_external_agent",
                       "replace_english_source"):
            parser.parse_args(["resume", "--run-id", self.run_id, "--action", action])
        self.assertEqual(self.cli("triage", "--run-id", self.run_id)[0], 0)
        self.assertEqual(self.cli("export-tasks", "--run-id", self.run_id)[1]["returned_count"], 0)
        with patch("verist.cli.align_run", side_effect=PausedError("PAUSED_INSUFFICIENT_VRAM", {})):
            status, result = self.cli("align", "--run-id", self.run_id, "--force-continue")
        self.assertEqual((status, result), (2, {"paused": True, "pause_state": {}}))
        with Store(self.config.workspace_dir) as store:
            store.pause(self.run_id, "PAUSED_EDITION_MISMATCH", {})
        self.assertEqual(self.cli("resume", "--run-id", self.run_id,
                                  "--action", "continue_conservative")[0], 0)
        with patch("verist.mcp_server.serve_stdio") as serve:
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["mcp-serve", "--config", str(self.config_path)]), 0)
            serve.assert_called_once_with(str(self.config_path), None)
            self.assertEqual(stdout.getvalue(), "")

    def test_in_process_sdk_schema_and_bad_arguments(self):
        async def check():
            tools = await self.server.list_tools()
            self.assertEqual(len(tools), 18)
            for tool in tools:
                self.assertNotIn("store", tool.input_schema["properties"])
            result = await self.server.call_tool("verist_list_tasks", {"run_id": self.run_id,
                                                                         "limit": SECRET})
            self.assertEqual(self.safe(result.structured_content), {"error": "ERR_ARGUMENTS"})
            result = await self.server.call_tool(SECRET, {})
            self.safe(result.model_dump())
        anyio.run(check)

    def test_real_stdio_client_all_tools_without_gpu(self):
        async def check():
            params = StdioServerParameters(command=sys.executable, args=[
                "-m", "verist.cli", "mcp-serve", "--config", str(self.config_path)])
            with (self.root / "stderr.log").open("w+", encoding="utf-8") as errors:
                with anyio.fail_after(20):
                    async with stdio_client(params, errlog=errors) as (read, write):
                        async with ClientSession(read, write) as client:
                            await client.initialize()
                            listed = await client.list_tools()
                            self.assertEqual(len(listed.tools), 18)
                            for tool in listed.tools:
                                # Invalid IDs exercise each public protocol path without GPU use.
                                args = {"run_id": "missing", "job_id": "missing", "action": "retry_local_llm",
                                        "patches": [], "mode": "clean", "out": "unused.epub"}
                                args = {k: v for k, v in args.items() if k in tool.input_schema["properties"]}
                                result = await client.call_tool(tool.name, args)
                                self.assertIn("error", self.safe(result.structured_content))
                            result = await client.call_tool("verist_inspect_structure", {"run_id": self.run_id})
                            self.assertIn("spine", self.safe(result.structured_content))
                            result = await client.call_tool("verist_list_tasks", {"run_id": self.run_id,
                                                                                 "limit": SECRET})
                            self.assertEqual(self.safe(result.structured_content), {"error": "ERR_ARGUMENTS"})
                errors.seek(0)
                self.safe(errors.read())
        anyio.run(check)
