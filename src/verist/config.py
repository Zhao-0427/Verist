"""Configuration loading and canonical, effective-configuration snapshots."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tomllib


DEFAULTS = {
    "paths": {
        "workspace_dir": ".local/workspace",
        "tools_dir": "tools",
        "models_dir": "models",
    },
    "tools": {
        "calibre_ebook_convert": "",
        "llama_server": "tools/llama-cpp/llama-server",
        "epubcheck_jar": "tools/epubcheck/epubcheck.jar",
        "java_exe": "",
    },
    "vram": {"safety_buffer_mb": 1024, "local_llm_estimated_vram_mb": 8200,
             "aligner_estimated_vram_mb": 1800},
    "align": {
        "embedding_model": "models/bge-m3-q8_0.gguf",
        "batch_size": 32, "ctx_size": 2048,
        "high_confidence": 0.62, "gray_confidence": 0.45,
        "max_omission_anchor_chars": 40, "startup_timeout_sec": 90,
    },
    "edition_check": {"max_unmatched_chapter_ratio": 0.15,
                      "max_length_divergence_ratio": 0.25,
                      "max_node_count_divergence_ratio": 0.30},
    "llm": {
        "model_path": "models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "ctx_size": 16384, "max_tokens": 6144, "temperature": 0.6,
        "startup_timeout_sec": 300, "request_timeout_sec": 300,
        "reasoning_budget": 3072, "flash_attn": "on",
        "top_p": 0.95, "top_k": 20, "min_p": 0.0,
        "presence_penalty": 0.0, "repeat_penalty": 1.0,
        "fit": "on", "cache_type_k": "q8_0", "cache_type_v": "q8_0",
    },
    "glossary": {"min_occurrences": 3, "min_consensus_ratio": 0.60},
    "review": {"context_window": 2, "max_window_chars": 6000},
    "export": {"default_mode": "marked", "tag_metadata": False, "marked_border_css":
               "border-left: 2px solid #999999; padding-left: 0.7em;"},
}


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class Config:
    data: dict
    source_path: Path | None
    config_sha256: str

    @property
    def workspace_dir(self):
        return Path(self.data["paths"]["workspace_dir"])


def _merge(base, overlay):
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


def merge_defaults(raw):
    """Fill missing configuration keys without changing the stored snapshot."""
    data = deepcopy(DEFAULTS)
    _merge(data, raw)
    return data


def load_config(path=None, workspace_dir=None, *, search_dir=None):
    """Resolve relative configured paths against the selected TOML directory."""
    search = Path(search_dir or Path.cwd()).absolute()
    source = Path(path).absolute() if path is not None else next(
        (p for p in (search / "verist.toml", search / ".local/verist.toml",
                     search / "verist.example.toml") if p.is_file()), None)
    data = deepcopy(DEFAULTS)
    if source is not None:
        with source.open("rb") as stream:
            _merge(data, tomllib.load(stream))
    base = source.parent if source else search
    for section in ("paths", "tools", "align", "llm"):
        for key, value in data[section].items():
            if section == "align" and key != "embedding_model":
                continue
            if section == "llm" and key != "model_path":
                continue
            if not isinstance(value, str):
                raise ValueError("ERR_CONFIG_PATH")
            if value:
                candidate = Path(value).expanduser()
                # Bare executable names are resolved by future tool launchers.
                if section != "tools" or candidate.is_absolute() or len(candidate.parts) > 1:
                    data[section][key] = str((base / candidate).resolve())
    if workspace_dir is not None:
        data["paths"]["workspace_dir"] = str(Path(workspace_dir).expanduser().absolute())
    digest = hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()
    return Config(data, source, digest)
