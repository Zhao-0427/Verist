"""Stage 0: read-only source conversion and anonymous edition comparison."""

from collections.abc import Sequence
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import uuid

from .align import _is_effective_node
from .epub import extract_epub, file_sha256, init_run_from_epub
from .security import ensure_within_root


def resolve_calibre_tool(cfg) -> Path | None:
    configured = cfg.get("tools", {}).get("calibre_ebook_convert", "")
    if configured and Path(configured).is_file():
        return Path(configured)
    found = shutil.which("ebook-convert")
    return Path(found) if found else None


def convert_to_epub(source_path, store_root, cfg, *, runner=None, timeout_sec=180) -> dict:
    src = Path(source_path).absolute()
    ext = src.suffix.lower()
    if ext not in {".epub", ".azw3", ".mobi", ".kf8"}:
        raise ValueError("ERR_UNSUPPORTED_FORMAT")
    if not src.is_file():
        raise ValueError("ERR_INVALID_INPUT")
    digest = file_sha256(src)
    result = {"source_format": ext, "source_sha256": digest, "converted": ext != ".epub",
              "cached": False}
    if ext == ".epub":
        return {**result, "epub_path": str(src), "epub_sha256": digest}
    root = Path(store_root).absolute()
    cache = ensure_within_root(root, root / "cache" / "converted" / f"{digest[:16]}.epub")
    sidecar = ensure_within_root(root, cache.with_suffix(".json"))
    if cache.is_file() and sidecar.is_file():
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            epub_digest = file_sha256(cache)
            if metadata == {"source_sha256": digest, "epub_sha256": epub_digest}:
                return {**result, "cached": True, "epub_path": str(cache),
                        "epub_sha256": epub_digest}
        except (OSError, ValueError):
            pass
    tool = resolve_calibre_tool(cfg)
    if tool is None:
        raise ValueError("ERR_CALIBRE_MISSING")
    ensure_within_root(root, cache.parent).mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    temporary = ensure_within_root(root, cache.parent / f".convert-{token}.epub")
    metadata_tmp = ensure_within_root(root, cache.parent / f".convert-{token}.json")
    try:
        try:
            execution = (runner(tool, src, temporary, timeout_sec) if runner else
                         subprocess.run([str(tool), str(src), str(temporary)],
                                        capture_output=True, timeout=timeout_sec))
            if getattr(execution, "returncode", 0) != 0 or not temporary.is_file():
                raise ValueError("ERR_CALIBRE_CONVERT")
            epub_digest = file_sha256(ensure_within_root(root, temporary))
            ensure_within_root(root, metadata_tmp).write_text(json.dumps({
                "source_sha256": digest, "epub_sha256": epub_digest}), encoding="utf-8")
            os.replace(ensure_within_root(root, temporary), ensure_within_root(root, cache))
            os.replace(ensure_within_root(root, metadata_tmp), ensure_within_root(root, sidecar))
        except Exception:
            raise ValueError("ERR_CALIBRE_CONVERT") from None
    finally:
        for path in (temporary, metadata_tmp):
            ensure_within_root(root, path).unlink(missing_ok=True)
    return {**result, "epub_path": str(cache), "epub_sha256": epub_digest}


def _counts(extraction):
    effective = [n for n in extraction["nodes"] if _is_effective_node(n)]
    return len(effective), sum(n["char_count"] for n in effective)


def anonymous_run(run):
    return {"label": run.get("label"), **{key: run[key] for key in (
        "run_id", "status", "zh_sha256", "en_sha256", "style_baseline", "created_at")}}


def select_english_source(store, config, zh_path, en_paths, *, init_run=False, label=None, converter=None) -> dict:
    if (not isinstance(en_paths, Sequence) or isinstance(en_paths, (str, bytes))
            or not en_paths):
        raise ValueError("ERR_INVALID_INPUT")
    zh = extract_epub(zh_path)
    zh_eff, zh_chars = _counts(zh)
    candidates, epub_paths = [], {}
    checks = config.data["edition_check"]
    for idx, path in enumerate(en_paths):
        candidate = {"candidate_id": f"cand_{idx + 1:02d}", "index": idx,
                     "parse_mode": "failed", "status": "error"}
        try:
            conversion = (converter or convert_to_epub)(path, store.root, config.data)
            candidate.update({key: conversion[key] for key in ("source_format", "converted", "cached")})
            candidate.update(source_sha256_prefix=conversion["source_sha256"][:16],
                             epub_sha256_prefix=conversion["epub_sha256"][:16])
            try:
                en = extract_epub(conversion["epub_path"], tolerant=False)
                candidate["parse_mode"] = "strict"
            except Exception:
                en = extract_epub(conversion["epub_path"], tolerant=True)
                candidate["parse_mode"] = "tolerant"
            en_eff, en_chars = _counts(en)
            node_ratio = round(abs(zh_eff - en_eff) / max(zh_eff, en_eff, 1), 4)
            char_ratio = round(en_chars / max(zh_chars, 1), 4)
            length_ratio = round(0.0 if 1.5 <= char_ratio <= 4.5 else min(
                abs(char_ratio - 1.5) / 1.5, abs(char_ratio - 4.5) / 4.5), 4)
            penalty = min(abs(char_ratio - 2.9) / 2.9, 1.0)
            score = round(max(0.0, min(100.0, 100.0 - node_ratio * 65.0
                          - length_ratio * 60.0 - penalty * 15.0
                          - (4.0 if conversion["converted"] else 0.0)
                          - (3.0 if candidate["parse_mode"] == "tolerant" else 0.0))), 2)
            candidate.update(status="ok", error_code=None, effective_nodes=en_eff,
                             effective_chars=en_chars, spine_count=len(en["structure"]),
                             image_only_count=sum(bool(s["image_only"]) for s in en["structure"]),
                             node_divergence_ratio=node_ratio, char_ratio=char_ratio,
                             length_divergence_ratio=length_ratio, compatibility_score=score,
                             edition_warning=(node_ratio > checks["max_node_count_divergence_ratio"]
                                              or length_ratio > checks["max_length_divergence_ratio"]))
            epub_paths[idx] = conversion["epub_path"]
        except Exception as exc:
            code = str(exc)
            candidate["error_code"] = (code if re.fullmatch(r"ERR_[A-Z0-9_]+", code)
                                       else "ERR_INVALID_INPUT")
        candidates.append(candidate)
    valid = sorted((c for c in candidates if c["status"] == "ok"),
                   key=lambda c: (not c["edition_warning"], c["compatibility_score"]), reverse=True)
    best = valid[0] if valid else None
    result = {"zh_summary": {"sha256_prefix": zh["book_sha256"][:16],
                             "effective_nodes": zh_eff, "effective_chars": zh_chars,
                             "spine_count": len(zh["structure"]), "style_baseline": zh["style_baseline"]},
              "candidates": valid + [c for c in candidates if c["status"] == "error"],
              "recommended_candidate_id": best["candidate_id"] if best else None,
              "recommended_index": best["index"] if best else None,
              "all_edition_warning": all(c["edition_warning"] for c in valid)}
    if init_run:
        if best is None:
            raise ValueError("ERR_NO_VALID_SOURCE")
        result["run"] = anonymous_run(init_run_from_epub(
            store, config, zh_path, epub_paths[best["index"]], label=label))
    return result
