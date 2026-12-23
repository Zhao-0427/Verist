"""Loopback-only, node-scoped Web API. No source paths in public summaries."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from .align import align_run
from .config import load_config
from .epub import export_epub, init_run_from_epub
from .epubcheck import check_epub, resolve_epubcheck_tools
from .glossary import list_glossary, mine_glossary
from .review import review_run
from .runtime import PausedError
from .security import ensure_within_root
from .source_select import anonymous_run, resolve_calibre_tool, select_english_source
from .store import Store
from .triage import allowed_task_kinds, export_tasks, run_triage


class _Body(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class RunInput(_Body):
    zh_path: str
    en_path: str | None = None
    label: str | None = None


class RunLabelInput(_Body):
    label: str | None = None


class PickFilesInput(_Body):
    role: Literal["zh", "en"]
    multiple: bool = False


class SelectInput(_Body):
    zh_path: str
    en_paths: list[str]
    init_run: bool = False
    label: str | None = None


class ScopeInput(_Body):
    nodes: str | None = None
    spine_indices: str | None = None
    grant_all: bool = False
    label: str | None = None


class AlignInput(_Body):
    force_continue: bool = False


class ReviewInput(_Body):
    kind: str | None = None
    kinds: list[str] | None = None
    limit: int = 50
    max_wall_sec: float | None = None
    force_recheck: bool = False


class ResumeInput(_Body):
    action: str


class ExportInput(_Body):
    mode: Literal["marked", "clean"]
    out_name: str | None = None
    tag_metadata: bool | None = None
    check: bool = False


class CheckInput(_Body):
    epub_path: str


class ResolveInput(_Body):
    decision: Literal["APPROVE", "REJECT_KEEP_ORIGINAL"]


def _error_response(exc):
    if isinstance(exc, PausedError):
        return JSONResponse({"paused": True, "pause_state": exc.state})
    if isinstance(exc, RequestValidationError):
        return JSONResponse({"error": "ERR_ARGUMENTS"}, status_code=400)
    if isinstance(exc, ValueError) and re.fullmatch(r"ERR_[A-Z0-9_]+", str(exc)):
        code = str(exc)
        status = (404 if code in {"ERR_RUN_NOT_FOUND", "ERR_JOB_NOT_FOUND", "ERR_NODE_NOT_FOUND"}
                  else 403 if code == "ERR_OUT_OF_SCOPE" else 400)
        return JSONResponse({"error": code}, status_code=status)
    if isinstance(exc, StarletteHTTPException):
        return JSONResponse({"error": "ERR_NOT_FOUND" if exc.status_code == 404 else "ERR_ARGUMENTS"},
                            status_code=exc.status_code)
    return JSONResponse({"error": "ERR_IO" if isinstance(exc, OSError) else "ERR_INTERNAL"}, status_code=500)


def _run_job(workspace_dir, job_id, run_id, kind, options):
    try:
        with Store(workspace_dir) as store:
            try:
                store.update_job(job_id, "RUNNING")
                result = (align_run if kind == "align" else review_run)(store, run_id, **options)
                store.update_job(job_id, "SUCCEEDED", result=result)
            except PausedError as exc:
                store.update_job(job_id, "PAUSED", error_code=exc.code)
            except Exception as exc:
                response = _error_response(exc)
                import json

                store.update_job(job_id, "FAILED", error_code=json.loads(response.body)["error"])
    except Exception:
        # Storage errors must not escape as thread tracebacks containing paths.
        return


def _pick_local_files(role: str, multiple: bool) -> list[str]:
    script = f"""
import json
import tkinter as tk
from tkinter import filedialog

try:
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
try:
    role, multiple = {role!r}, {multiple!r}
    options = {{"parent": root, "filetypes": [
        ("EPUB", "*.epub") if role == "zh" else
        ("Ebooks", "*.epub *.azw3 *.mobi *.kf8")
    ]}}
    if role == "en" and multiple:
        paths = list(filedialog.askopenfilenames(**options))
    else:
        selected = filedialog.askopenfilename(**options)
        paths = [selected] if selected else []
    print(json.dumps(paths))
finally:
    root.destroy()
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        paths = json.loads(result.stdout)
        if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
            raise ValueError("ERR_DIALOG_FAILED")
        return [os.path.normpath(path) for path in paths]
    except Exception:
        raise ValueError("ERR_DIALOG_FAILED") from None


def create_app(config_path=None, workspace_dir=None, *, file_picker=None) -> FastAPI:
    config = load_config(config_path, workspace_dir=workspace_dir)
    cfg = config.data
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    picker = file_picker if file_picker is not None else _pick_local_files

    @app.middleware("http")
    async def local_host(request: Request, call_next):
        hosts = request.headers.getlist("host")
        if len(hosts) != 1 or not re.fullmatch(
                r"(?:127\.0\.0\.1|localhost|\[::1\]|testserver)(?::[0-9]{1,5})?", hosts[0], re.I):
            return JSONResponse({"error": "ERR_FORBIDDEN_HOST"}, status_code=403)
        try:
            return await call_next(request)
        except Exception as exc:
            # Catch here too: servers must never log an unhandled traceback.
            return _error_response(exc)

    async def exception_handler(request, exc):
        return _error_response(exc)

    for exception in (RequestValidationError, StarletteHTTPException, PausedError, ValueError, Exception):
        app.add_exception_handler(exception, exception_handler)

    def start_job(run_id, kind, options):
        with Store(config.workspace_dir) as store:
            job = store.create_job(run_id, kind)
            try:
                threading.Thread(target=_run_job, args=(config.workspace_dir, job["job_id"],
                                 run_id, kind, options), daemon=True).start()
            except Exception:
                store.update_job(job["job_id"], "FAILED", error_code="ERR_INTERNAL")
                raise
            return {key: job[key] for key in ("job_id", "run_id", "status")}

    @app.post("/api/dialog/pick-files")
    def pick_files(body: PickFilesInput):
        return {"paths": picker(body.role, body.multiple)}

    @app.get("/api/health")
    def health():
        checker = resolve_epubcheck_tools(cfg)
        llama = cfg["tools"].get("llama_server", "")
        return {"status": "ok", "tools": {"calibre": resolve_calibre_tool(cfg) is not None,
                "llama_server": bool(llama and Path(llama).is_file()),
                "epubcheck": checker["available"], "epubcheck_mode": checker["mode"]},
                "llm_model": Path(cfg["llm"]["model_path"]).name}

    @app.get("/api/runs")
    def runs():
        with Store(config.workspace_dir) as store:
            return {"runs": store.list_runs()}

    @app.post("/api/runs")
    def create_run(body: RunInput):
        with Store(config.workspace_dir) as store:
            return anonymous_run(init_run_from_epub(store, config, body.zh_path, body.en_path,
                                                    label=body.label))

    @app.patch("/api/runs/{run_id}")
    def rename_run(run_id: str, body: RunLabelInput):
        with Store(config.workspace_dir) as store:
            return store.set_run_label(run_id, body.label)

    @app.post("/api/select-source")
    def select_source(body: SelectInput):
        with Store(config.workspace_dir) as store:
            return select_english_source(store, config, body.zh_path, body.en_paths,
                                         init_run=body.init_run, label=body.label)

    @app.get("/api/runs/{run_id}/overview")
    def overview(run_id: str):
        with Store(config.workspace_dir) as store:
            return store.get_run_overview(run_id)

    @app.get("/api/runs/{run_id}/structure")
    def structure(run_id: str):
        with Store(config.workspace_dir) as store:
            return store.get_scope_coverage(run_id)

    @app.post("/api/runs/{run_id}/scope")
    def scope(run_id: str, body: ScopeInput):
        with Store(config.workspace_dir) as store:
            return store.grant_scope(run_id, **body.model_dump())

    @app.post("/api/runs/{run_id}/align")
    def align(run_id: str, body: AlignInput):
        return start_job(run_id, "align", body.model_dump())

    @app.post("/api/runs/{run_id}/triage")
    def triage(run_id: str):
        with Store(config.workspace_dir) as store:
            return run_triage(store, run_id)

    @app.post("/api/runs/{run_id}/glossary")
    def glossary_mine(run_id: str):
        with Store(config.workspace_dir) as store:
            return mine_glossary(store, run_id)

    @app.post("/api/runs/{run_id}/review")
    def review(run_id: str, body: ReviewInput):
        with Store(config.workspace_dir) as store:
            store.get_run(run_id)
            if not store.list_authorized_node_ids(run_id):
                raise ValueError("ERR_SCOPE_EMPTY")
            allowed_task_kinds(body.kind, body.kinds)
        return start_job(run_id, "review", body.model_dump())

    @app.post("/api/runs/{run_id}/resume")
    def resume(run_id: str, body: ResumeInput):
        with Store(config.workspace_dir) as store:
            store.resume(run_id, body.action)
            return store.get_run_overview(run_id)

    @app.get("/api/runs/{run_id}/patches")
    def patches(run_id: str, node_id: str | None = None, keyword: str | None = None,
                include_original: bool = True):
        with Store(config.workspace_dir) as store:
            return store.query_report(run_id, node_id=node_id, keyword=keyword, include_original=include_original)

    @app.get("/api/runs/{run_id}/unresolved")
    def unresolved(run_id: str, outcome: str | None = None, limit: int = 100):
        with Store(config.workspace_dir) as store:
            return {"run_id": run_id, "items": store.list_unresolved_items(run_id, outcome=outcome, limit=limit)}

    @app.get("/api/runs/{run_id}/unresolved/{item_id}")
    def unresolved_detail(run_id: str, item_id: str):
        with Store(config.workspace_dir) as store:
            return store.get_unresolved_detail(run_id, item_id)

    @app.post("/api/runs/{run_id}/patches/{patch_id}/resolve")
    def resolve_patch(run_id: str, patch_id: str, body: ResolveInput):
        with Store(config.workspace_dir) as store:
            return store.resolve_human_review(run_id, patch_id, body.decision)

    @app.get("/api/runs/{run_id}/glossary")
    def glossary_list(run_id: str, limit: int = 100, variants_only: bool = False):
        with Store(config.workspace_dir) as store:
            return list_glossary(store, run_id, limit=limit, variants_only=variants_only)

    @app.get("/api/runs/{run_id}/tasks")
    def tasks(run_id: str, kind: str | None = None, limit: int = 20,
              unreviewed_only: bool = False):
        with Store(config.workspace_dir) as store:
            return export_tasks(store, run_id, kind=kind, limit=limit,
                                unreviewed_only=unreviewed_only)

    @app.post("/api/runs/{run_id}/export")
    def export(run_id: str, body: ExportInput):
        with Store(config.workspace_dir) as store:
            store.get_run(run_id)
            name = body.out_name if body.out_name is not None else f"{run_id}_{body.mode}.epub"
            if not re.fullmatch(r"[A-Za-z0-9._-]{1,120}\.epub", name) or ".." in name:
                raise ValueError("ERR_INVALID_OUTPUT_NAME")
            # Use the canonical stored id rather than a client-controlled directory component.
            target = ensure_within_root(store.root, store.root / "exports" / run_id / name)
            result = export_epub(store, run_id, body.mode, target, tag_metadata=body.tag_metadata)
            result.pop("output_path", None)
            result["out_name"] = name
            if body.check:
                result["epubcheck"] = check_epub(target, cfg)
            return result

    @app.post("/api/check-epub")
    def check(body: CheckInput):
        return check_epub(body.epub_path, cfg)

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        with Store(config.workspace_dir) as store:
            return store.get_job(job_id)

    static = Path(__file__).with_name("static")
    if static.is_dir():
        app.mount("/static", StaticFiles(directory=static), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index():
        if (static / "index.html").is_file():
            return FileResponse(static / "index.html")
        return "<!doctype html><html><head><title>Verist</title></head><body>Verist local API</body></html>"

    return app


def serve_web(config_path=None, workspace_dir=None, host="127.0.0.1", port=8765):
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("ERR_NON_LOOPBACK_HOST")
    import uvicorn

    uvicorn.run(create_app(config_path, workspace_dir), host=host, port=port, log_level="warning")
