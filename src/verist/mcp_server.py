"""One-way MCP adapters over the shared, node-scoped Core services."""

from functools import wraps
import inspect
import json
import re
import threading
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import ValidationError

from .align import align_run
from .config import load_config
from .epub import export_epub
from .epubcheck import check_epub
from .glossary import list_glossary, mine_glossary
from .patch import import_patches
from .runtime import PausedError
from .review import review_run
from .store import Store
from .source_select import select_english_source
from .triage import export_tasks, run_triage


def _error_code(exc):
    code = str(exc)
    if re.fullmatch(r"ERR_[A-Z0-9_]+", code):
        return code
    if isinstance(exc, OSError):
        return "ERR_IO"
    return "ERR_INVALID_INPUT" if isinstance(exc, (ValueError, TypeError)) else "ERR_INTERNAL"


def _run_alignment_job(workspace_dir, job_id, run_id, force_continue):
    """The worker owns its connection; only anonymous Core summaries are saved."""
    try:
        with Store(workspace_dir) as store:
            try:
                store.update_job(job_id, "RUNNING")
                result = align_run(store, run_id, force_continue=force_continue)
                store.update_job(job_id, "SUCCEEDED", result=result)
            except PausedError as exc:
                store.update_job(job_id, "PAUSED", error_code=exc.code)
            except Exception as exc:
                store.update_job(job_id, "FAILED", error_code=_error_code(exc))
    except Exception:
        # A failed connection/status write must never print a thread traceback.
        # If storage is unavailable the last durable job state remains visible.
        return


def _run_review_job(workspace_dir, job_id, run_id, kind, limit, max_wall_sec=None, force_recheck=False):
    """Own the worker connection; persist only fixed codes and anonymous summaries."""
    try:
        with Store(workspace_dir) as store:
            try:
                store.update_job(job_id, "RUNNING")
                result = review_run(store, run_id, kind=kind, limit=limit,
                                    max_wall_sec=max_wall_sec, force_recheck=force_recheck)
                store.update_job(job_id, "SUCCEEDED", result=result)
            except PausedError as exc:
                store.update_job(job_id, "PAUSED", error_code=exc.code)
            except Exception as exc:
                store.update_job(job_id, "FAILED", error_code=_error_code(exc))
    except Exception:
        return


def build_tools(config_path=None, workspace_dir=None):
    """Return the exact registered callables, also usable without an MCP client."""
    config = load_config(config_path, workspace_dir=workspace_dir)
    tools = {}

    def tool(fn):
        @wraps(fn)
        def call(*args, **kwargs):
            try:
                with Store(config.workspace_dir) as store:
                    return fn(store, *args, **kwargs)
            except PausedError as exc:
                return {"paused": True, "pause_state": exc.state}
            except Exception as exc:
                return {"error": _error_code(exc)}

        # Store is internal, never a client-supplied MCP argument.
        signature = inspect.signature(fn)
        call.__signature__ = signature.replace(parameters=list(signature.parameters.values())[1:])
        tools[fn.__name__] = call
        return call

    @tool
    def verist_select_source(store, zh_path: str, en_paths: list[str],
                             init_run: bool = False, label: str | None = None) -> dict[str, Any]:
        """Compare anonymous English candidates and optionally initialize the recommendation."""
        return select_english_source(store, config, zh_path, en_paths, init_run=init_run, label=label)

    @tool
    def verist_check_epub(store, epub_path: str) -> dict[str, Any]:
        """Validate an EPUB without disclosing checker prose or filenames."""
        return check_epub(epub_path, config.data)

    @tool
    def verist_list_glossary(store, run_id: str, limit: int = 100,
                              variants_only: bool = False) -> dict[str, Any]:
        """List terminology and example coordinates only within granted node scope."""
        return list_glossary(store, run_id, limit=limit, variants_only=variants_only)

    @tool
    def verist_review_summary(store, run_id: str) -> dict[str, Any]:
        """Return anonymous review decisions, counts and pause state."""
        return store.get_review_summary(run_id)

    @tool
    def verist_mine_glossary(store, run_id: str) -> dict[str, Any]:
        """Mine deterministic terminology and return anonymous counts."""
        return mine_glossary(store, run_id)

    @tool
    def verist_start_review(store, run_id: str, kind: str | None = None,
                             limit: int = 50, max_wall_sec: float | None = None,
                             force_recheck: bool = False) -> dict[str, Any]:
        """Persist a review job and return immediately while it runs."""
        job = store.create_job(run_id, "review")
        worker = threading.Thread(target=_run_review_job,
                                  args=(config.workspace_dir, job["job_id"], run_id, kind, limit, max_wall_sec, force_recheck),
                                  daemon=True)
        try:
            worker.start()
        except Exception as exc:
            store.update_job(job["job_id"], "FAILED", error_code=_error_code(exc))
            raise
        return {key: job[key] for key in ("job_id", "run_id", "status")}

    @tool
    def verist_inspect_structure(store, run_id: str) -> dict[str, Any]:
        """Return anonymous spine counters."""
        return store.get_anonymous_structure(run_id)

    @tool
    def verist_alignment_summary(store, run_id: str) -> dict[str, Any]:
        """Return anonymous alignment, triage and pause status."""
        return {**store.get_alignment_summary(run_id), "triage": store.get_triage_summary(run_id)}

    @tool
    def verist_list_tasks(store, run_id: str, kind: str | None = None, limit: int = 20) -> dict[str, Any]:
        """Return task text only for authorized nodes, plus anonymous hidden counts."""
        return export_tasks(store, run_id, kind=kind, limit=limit)

    @tool
    def verist_list_unresolved(store, run_id: str, outcome: str | None = None, limit: int = 100) -> dict[str, Any]:
        """List anonymous unresolved work; never expose prose or human approval."""
        return {"run_id": run_id, "items": store.list_unresolved_items(run_id, outcome=outcome, limit=limit)}

    @tool
    def verist_query_report(store, run_id: str, node_id: str | None = None,
                            keyword: str | None = None) -> dict[str, Any]:
        """Query patches within granted node scope."""
        return store.query_report(run_id, node_id=node_id, keyword=keyword)

    @tool
    def verist_job_status(store, job_id: str) -> dict[str, Any]:
        """Return the persistent anonymous job record."""
        return store.get_job(job_id)

    @tool
    def verist_grant_scope(store, run_id: str, nodes: str | None = None,
                           spine_indices: str | None = None, label: str | None = None) -> dict[str, Any]:
        """Grant explicit node ranges or spine indices through Core."""
        return store.grant_scope(run_id, nodes=nodes, spine_indices=spine_indices, label=label)

    @tool
    def verist_start_align(store, run_id: str, force_continue: bool = False) -> dict[str, Any]:
        """Persist an alignment job and return immediately while it runs."""
        job = store.create_job(run_id, "align")
        worker = threading.Thread(target=_run_alignment_job,
                                  args=(config.workspace_dir, job["job_id"], run_id, force_continue),
                                  daemon=True)
        try:
            worker.start()
        except Exception as exc:
            store.update_job(job["job_id"], "FAILED", error_code=_error_code(exc))
            raise
        return {key: job[key] for key in ("job_id", "run_id", "status")}

    @tool
    def verist_run_triage(store, run_id: str) -> dict[str, Any]:
        """Run deterministic Core triage."""
        return run_triage(store, run_id)

    @tool
    def verist_resume_pause(store, run_id: str, action: str) -> dict[str, Any]:
        """Resume using a Core-approved action and return anonymous status."""
        store.resume(run_id, action)
        return store.get_alignment_summary(run_id)

    @tool
    def verist_import_patches(store, run_id: str, patches: list[dict]) -> dict[str, Any]:
        """Import patches through the node, hash and markup safety gates."""
        return import_patches(store, run_id, patches).to_dict()

    @tool
    def verist_export_epub(store, run_id: str, mode: str, out: str,
                           tag_metadata: bool | None = None) -> dict[str, Any]:
        """Export reviewed patches in marked or clean mode."""
        effective_tag = (config.data["export"].get("tag_metadata", False)
                         if tag_metadata is None else tag_metadata)
        return export_epub(store, run_id, mode, out, tag_metadata=effective_tag)

    return tools


class _VeristServer(MCPServer):
    async def call_tool(self, name, arguments, context=None):
        try:
            return await super().call_tool(name, arguments, context)
        except Exception as exc:
            # SDK validation runs before our callable. Do not let its diagnostics
            # echo rejected values or unknown tool names to clients or logs.
            code = "ERR_ARGUMENTS" if isinstance(exc.__cause__, ValidationError) else "ERR_TOOL_CALL"
            result = {"error": code}
            return CallToolResult(content=[TextContent(type="text", text=json.dumps(result))],
                                  structured_content=result, is_error=True)


def create_server(config_path=None, workspace_dir=None):
    server = _VeristServer("Verist", log_level="CRITICAL")
    server.verist_tools = build_tools(config_path, workspace_dir)
    read_only = {"verist_inspect_structure", "verist_alignment_summary", "verist_list_tasks",
                 "verist_query_report", "verist_job_status", "verist_list_glossary",
                 "verist_review_summary", "verist_check_epub", "verist_list_unresolved"}
    for name, fn in server.verist_tools.items():
        server.add_tool(fn, structured_output=True,
                        annotations=ToolAnnotations(read_only_hint=name in read_only,
                                                    open_world_hint=False))
    return server


def serve_stdio(config_path=None, workspace_dir=None):
    create_server(config_path, workspace_dir).run(transport="stdio")
