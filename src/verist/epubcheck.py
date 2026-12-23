"""Optional EPUBCheck adapter; checker prose and filenames never leave Core."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import uuid

from .security import ensure_within_root


def _tool_paths(cfg):
    tools = cfg.get("tools", {})
    java = tools.get("java_exe", "")
    java = java if java and Path(java).is_file() else shutil.which("java")
    if not java and os.environ.get("JAVA_HOME"):
        java = next((str(p) for name in ("java.exe", "java")
                     if (p := Path(os.environ["JAVA_HOME"]) / "bin" / name).is_file()), None)
    jar = tools.get("epubcheck_jar", "")
    if java and jar and Path(jar).is_file():
        return [str(java), "-jar", str(jar)], "jar"
    cli = shutil.which("epubcheck")
    return ([cli], "cli") if cli else (None, None)


def resolve_epubcheck_tools(cfg) -> dict:
    command, mode = _tool_paths(cfg)
    return {"available": command is not None, "mode": mode}


def _result(status, available, passed, reason=None):
    result = {"status": status, "available": available, "passed": passed,
              "fatal_count": 0, "error_count": 0, "warning_count": 0, "messages": []}
    if reason:
        result["reason"] = reason
    return result


def _safe_location(location):
    raw = str(location.get("path", ""))
    suffix = Path(raw).suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        suffix = ""
    return {"path": "entry_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12] + suffix,
            "line": int(location.get("line", 0)), "column": int(location.get("column", 0))}


def check_epub(epub_path, cfg, *, runner=None, timeout_sec=120) -> dict:
    source = Path(epub_path).absolute()
    if not source.is_file():
        raise ValueError("ERR_INVALID_INPUT")
    command, _ = _tool_paths(cfg)
    if command is None and runner is None:
        return _result("skipped_unavailable", False, None, "ERR_EPUBCHECK_UNAVAILABLE")
    root = Path(cfg["paths"]["workspace_dir"]).absolute()
    temporary = ensure_within_root(root, root / "cache" / "epubcheck" / f"{uuid.uuid4().hex}.json")
    try:
        ensure_within_root(root, temporary.parent).mkdir(parents=True, exist_ok=True)
        execution = (runner or subprocess.run)(
            [*(command or ["epubcheck"]), "--json", str(temporary), str(source)],
            capture_output=True, timeout=timeout_sec)
        # EPUBCheck returns 1 for a valid report containing validation errors.
        if getattr(execution, "returncode", 0) not in (0, 1):
            raise ValueError("ERR_EPUBCHECK_EXEC")
        report = json.loads(ensure_within_root(root, temporary).read_text(encoding="utf-8"))
        messages = report.get("messages", [])
        counts = {severity: sum(str(m.get("severity", "")).upper() == severity for m in messages)
                  for severity in ("FATAL", "ERROR", "WARNING")}
        summary = report.get("checker", {})
        for severity in counts:
            counts[severity] = max(counts[severity], int(summary.get(f"n{severity.title()}", 0)))
        passed = counts["FATAL"] == 0 and counts["ERROR"] == 0
        result = _result("passed" if passed else "failed", True, passed)
        result.update({f"{key.lower()}_count": value for key, value in counts.items()})
        result["messages"] = [{
            # Whitelist EPUBCheck's machine identifiers and severity vocabulary.
            "id": str(m.get("ID", m.get("id", ""))) if re.fullmatch(
                r"[A-Z]{2,10}[-_][0-9]{1,5}[a-z]?", str(m.get("ID", m.get("id", "")))) else "UNKNOWN",
            "severity": str(m.get("severity", "")).upper() if str(m.get("severity", "")).upper()
            in {"FATAL", "ERROR", "WARNING", "INFO", "USAGE"} else "UNKNOWN",
            "locations": [_safe_location(loc) for loc in m.get("locations", [])],
        } for m in messages[:50]]
        return result
    except Exception:
        return _result("error", True, False, "ERR_EPUBCHECK_EXEC")
    finally:
        ensure_within_root(root, temporary).unlink(missing_ok=True)
