"""Thin command-line adapters for the shared Core services."""

import argparse
import json
from pathlib import Path
import re
import sys

from .align import align_run
from .config import load_config
from .epub import export_epub, init_run_from_epub
from .epubcheck import check_epub
from .glossary import list_glossary, mine_glossary
from .patch import import_patches
from .runtime import PausedError
from .review import review_run
from .store import Store
from .source_select import select_english_source
from .triage import export_tasks, run_triage


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default diagnostics echo arbitrary input, including spoilers.
        self.exit(2, '{"error":"ERR_ARGUMENTS"}\n')


def build_parser():
    parser = _Parser(prog="verist")
    parser.add_argument("--json", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("init-run", "inspect-structure", "grant-scope", "import-patches",
                 "export-epub", "query-report", "align", "triage", "export-tasks",
                 "resume", "mcp-serve", "mine-glossary", "list-glossary", "review",
                 "select-source", "check-epub", "web", "desktop", "rename-run", "resolve-patch"):
        command = commands.add_parser(name)
        command.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
        command.add_argument("--config")
        command.add_argument("--workspace")
        if name == "select-source":
            command.add_argument("--zh", required=True)
            command.add_argument("--en", action="append", required=True)
            command.add_argument("--init-run", action="store_true")
        elif name == "check-epub":
            command.add_argument("--file", required=True)
        elif name == "web":
            command.add_argument("--host", default="127.0.0.1")
            command.add_argument("--port", type=int, default=8765)
        elif name == "desktop":
            command.add_argument("--port", type=int, default=0)
        elif name == "init-run":
            command.add_argument("--zh", required=True)
            command.add_argument("--en")
        elif name != "mcp-serve":
            command.add_argument("--run-id", required=True)
        if name in ("init-run", "select-source", "rename-run"):
            command.add_argument("--label")
        if name == "grant-scope":
            scope = command.add_mutually_exclusive_group(required=True)
            scope.add_argument("--nodes")
            scope.add_argument("--spine-indices")
            scope.add_argument("--all", dest="grant_all", action="store_true")
            command.add_argument("--label")
        elif name == "import-patches":
            command.add_argument("--file", required=True)
        elif name == "export-epub":
            command.add_argument("--mode", choices=("marked", "clean"), required=True)
            command.add_argument("--out", required=True)
            command.add_argument("--check", action="store_true")
            command.add_argument("--tag-metadata", action=argparse.BooleanOptionalAction, default=None)
        elif name == "query-report":
            command.add_argument("--node-id")
            command.add_argument("--keyword")
            command.add_argument("--unresolved", action="store_true")
        elif name == "resolve-patch":
            command.add_argument("--patch-id", required=True)
            command.add_argument("--decision", required=True, choices=("APPROVE", "REJECT_KEEP_ORIGINAL"))
        elif name == "align":
            command.add_argument("--force-continue", action="store_true")
        elif name in ("export-tasks", "review"):
            command.add_argument("--kind", choices=("suspected_omission", "alignment_drift",
                                                    "surface_anomaly", "fact_conflict"))
            command.add_argument("--limit", type=int, default=50)
            if name == "review":
                command.add_argument("--max-wall-sec", type=float)
                command.add_argument("--force-recheck", action="store_true")
        elif name == "list-glossary":
            command.add_argument("--limit", type=int, default=100)
            command.add_argument("--variants-only", action="store_true")
        elif name == "resume":
            command.add_argument("--action", required=True, choices=(
                "continue_conservative", "retry_local_llm", "handoff_external_agent",
                "replace_english_source"))
    return parser


def _dispatch(args, store, config):
    if args.command == "resolve-patch":
        return store.resolve_human_review(args.run_id, args.patch_id, args.decision), 0
    if args.command == "query-report" and args.unresolved:
        return {"run_id": args.run_id, "items": store.list_unresolved_items(args.run_id)}, 0
    if args.command == "select-source":
        return select_english_source(store, config, args.zh, args.en,
                                     init_run=args.init_run, label=args.label), 0
    if args.command == "rename-run":
        return store.set_run_label(args.run_id, args.label), 0
    if args.command == "check-epub":
        return check_epub(args.file, config.data), 0
    if args.command == "mine-glossary":
        return mine_glossary(store, args.run_id), 0
    if args.command == "list-glossary":
        return list_glossary(store, args.run_id, limit=args.limit, variants_only=args.variants_only), 0
    if args.command == "review":
        return review_run(store, args.run_id, kind=args.kind, limit=args.limit,
                          max_wall_sec=args.max_wall_sec, force_recheck=args.force_recheck), 0
    if args.command == "align":
        return align_run(store, args.run_id, force_continue=args.force_continue), 0
    if args.command == "triage":
        return run_triage(store, args.run_id), 0
    if args.command == "export-tasks":
        return export_tasks(store, args.run_id, kind=args.kind, limit=args.limit), 0
    if args.command == "resume":
        store.resume(args.run_id, args.action)
        return store.get_alignment_summary(args.run_id), 0
    if args.command == "init-run":
        return init_run_from_epub(store, config, args.zh, args.en, label=args.label), 0
    if args.command == "inspect-structure":
        return store.get_anonymous_structure(args.run_id), 0
    if args.command == "grant-scope":
        return store.grant_scope(args.run_id, nodes=args.nodes,
                                 spine_indices=args.spine_indices, grant_all=args.grant_all,
                                 label=args.label), 0
    if args.command == "import-patches":
        items = json.loads(Path(args.file).read_text(encoding="utf-8-sig"))
        report = import_patches(store, args.run_id, items)
        return report.to_dict(), int(any(not r["stored"] for r in report.results))
    if args.command == "export-epub":
        effective_tag = (config.data["export"].get("tag_metadata", False)
                         if args.tag_metadata is None else args.tag_metadata)
        result = export_epub(store, args.run_id, args.mode, args.out, tag_metadata=effective_tag)
        if args.check:
            result["epubcheck"] = check_epub(result["output_path"], config.data)
        return result, 0
    return store.query_report(args.run_id, node_id=args.node_id, keyword=args.keyword), 0


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "desktop":
            from .desktop import run_desktop
            run_desktop(args.config, args.workspace, port=args.port)
            return 0
        if args.command == "web":
            from .web import serve_web
            serve_web(args.config, args.workspace, host=args.host, port=args.port)
            return 0
        if args.command == "mcp-serve":
            from .mcp_server import serve_stdio
            serve_stdio(args.config, args.workspace)
            return 0
        config = load_config(args.config, workspace_dir=args.workspace)
        with Store(config.workspace_dir) as store:
            result, status = _dispatch(args, store, config)
    except PausedError as exc:
        print(json.dumps({"paused": True, "pause_state": exc.state}, ensure_ascii=False))
        return 2
    except Exception as exc:
        code = str(exc)
        if not re.fullmatch(r"ERR_[A-Z0-9_]+", code):
            code = "ERR_IO" if isinstance(exc, OSError) else "ERR_INVALID_INPUT"
        if sys.stderr is not None:
            print(json.dumps({"error": code}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=None if args.json else 2))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
