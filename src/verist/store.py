"""Persistent run snapshots and the shared node-level disclosure boundary."""

from datetime import datetime, timezone
from contextlib import nullcontext
from enum import StrEnum
import json
import hashlib
import math
import re
from pathlib import Path
import sqlite3
import uuid

from .config import canonical_json, merge_defaults
from .security import ensure_within_root


class RunStatus(StrEnum):
    CREATED = "CREATED"
    EXTRACTED = "EXTRACTED"
    ALIGNED = "ALIGNED"
    SLICED = "SLICED"
    PATCHED = "PATCHED"
    EXPORTED = "EXPORTED"
    PAUSED_EDITION_MISMATCH = "PAUSED_EDITION_MISMATCH"
    PAUSED_INSUFFICIENT_VRAM = "PAUSED_INSUFFICIENT_VRAM"
    FAILED = "FAILED"


PAUSE_ACTIONS = {
    "PAUSED_EDITION_MISMATCH": ("replace_english_source", "continue_conservative"),
    "PAUSED_INSUFFICIENT_VRAM": ("retry_local_llm", "handoff_external_agent"),
}


REVIEW_OUTCOMES = ("KEEP_ORIGINAL", "AUTO_APPROVED", "NEEDS_HUMAN_REVIEW",
                   "UNCHECKABLE", "SKIPPED_LAYOUT_PROTECTED")
# Closed machine vocabulary. Free-form model explanations belong only in private
# evidence payloads and can never reach the anonymous unresolved-items projection.
REVIEW_REASON_CODES = (
    "NO_DEFECT", "LEGAL_CONTINUATION", "ALREADY_COVERED", "REASONABLE_IMPLICIT",
    "VERIFIED_LOCAL_CORRECTION", "VERIFIED_RESTORE", "VERIFIED_QUOTE_REPAIR",
    "AMBIGUOUS_EVIDENCE", "MISSING_EVIDENCE", "GUARD_REJECTED", "CONFLICTING_EVIDENCE",
    "UNKNOWN_QUOTE_CONTEXT", "SCOPE_GAP", "EDITION_MISMATCH", "SOURCE_UNAVAILABLE",
    "LLM_ERROR", "BUDGET_EXHAUSTED", "COMPLEX_MARKUP_PROTECTED",
    "LEGACY_KEEP_ORIGINAL", "LEGACY_APPROVED", "LEGACY_REJECTED", "LEGACY_UNCHECKABLE",
    "LEGACY_LAYOUT_PROTECTED", "NOT_REVIEWED",
)
_REVIEW_FIELDS = ("outcome", "reason_code", "defect_detected", "evidence_id", "rule_version",
                  "context_fingerprint", "defect_key")
_REGION_ROLES = {"narrative_body", "glossary_list", "toc_index", "frontmatter_meta", "epigraph",
                 "heading", "footnote", "caption", "unknown"}


def _safe_identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value) is not None


def infer_review_outcome(record):
    """Read-only compatibility mapping, not retrospective v1.1 verification.

    A historical rejection does not establish absence of a defect. Unknown or
    inconsistent legacy combinations therefore remain pending human review.
    """
    if record.get("outcome") in REVIEW_OUTCOMES:
        return record["outcome"]
    maker, checker = record.get("maker_decision"), record.get("checker_verdict")
    if "SKIPPED_COMPLEX_MARKUP" in (maker, checker):
        return "SKIPPED_LAYOUT_PROTECTED"
    if "LLM_ERROR" in (maker, checker):
        return "UNCHECKABLE"
    if checker == "APPROVED" and record.get("patch_id"):
        return "AUTO_APPROVED"
    if maker == "KEEP_ORIGINAL" and checker == "SKIPPED" and not record.get("rejection_code"):
        return "KEEP_ORIGINAL"
    return "NEEDS_HUMAN_REVIEW"


def now():
    return datetime.now(timezone.utc).isoformat()


def _normalize_label(label) -> str | None:
    if label is None:
        return None
    if not isinstance(label, str):
        raise ValueError("ERR_RUN_LABEL")
    cleaned = label.strip()
    if not cleaned:
        return None
    if len(cleaned) > 80 or any(ord(ch) < 32 for ch in cleaned):
        raise ValueError("ERR_RUN_LABEL")
    return cleaned


class Store:
    def __init__(self, workspace_dir):
        self.root = ensure_within_root(workspace_dir, Path(workspace_dir).absolute())
        self.root.mkdir(parents=True, exist_ok=True)
        for suffix in ("", "-wal", "-shm", "-journal"):
            ensure_within_root(self.root, "verist.sqlite" + suffix)
        self._db = sqlite3.connect(self.root / "verist.sqlite")
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY, status TEXT NOT NULL,
                zh_source_path TEXT NOT NULL, zh_sha256 TEXT NOT NULL,
                en_source_path TEXT, en_sha256 TEXT, config_sha256 TEXT NOT NULL,
                config_json TEXT NOT NULL, style_baseline TEXT NOT NULL,
                structure_json TEXT NOT NULL, pause_state TEXT, label TEXT, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS nodes (
                run_id TEXT NOT NULL REFERENCES runs(run_id), node_id TEXT NOT NULL,
                spine_index INTEGER NOT NULL, xhtml_path TEXT NOT NULL,
                dom_xpath TEXT NOT NULL, block_seq INTEGER NOT NULL, role TEXT NOT NULL,
                edit_safety TEXT NOT NULL, image_only INTEGER NOT NULL,
                raw_text TEXT NOT NULL, text_sha256 TEXT NOT NULL, char_count INTEGER NOT NULL,
                PRIMARY KEY (run_id, node_id)
            );
            CREATE TABLE IF NOT EXISTS scope_grants (
                run_id TEXT NOT NULL, node_id TEXT NOT NULL, label TEXT,
                created_at TEXT NOT NULL, PRIMARY KEY(run_id, node_id),
                FOREIGN KEY(run_id, node_id) REFERENCES nodes(run_id, node_id)
            );
            CREATE TABLE IF NOT EXISTS patches (
                run_id TEXT NOT NULL, patch_id TEXT NOT NULL, node_id TEXT NOT NULL,
                verdict TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY(run_id, patch_id),
                FOREIGN KEY(run_id, node_id) REFERENCES nodes(run_id, node_id)
            );
            CREATE TABLE IF NOT EXISTS pause_records (
                pause_id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id),
                reason TEXT NOT NULL, diagnostics TEXT NOT NULL, resume_status TEXT NOT NULL,
                created_at TEXT NOT NULL, resumed_at TEXT, action TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS one_active_pause ON pause_records(run_id)
                WHERE resumed_at IS NULL;
            CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id),
                code TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS en_nodes (
                run_id TEXT NOT NULL REFERENCES runs(run_id), en_node_id TEXT NOT NULL,
                spine_index INTEGER NOT NULL, block_seq INTEGER NOT NULL, role TEXT NOT NULL,
                image_only INTEGER NOT NULL, raw_text TEXT NOT NULL,
                text_sha256 TEXT NOT NULL, char_count INTEGER NOT NULL,
                PRIMARY KEY(run_id, en_node_id)
            );
            CREATE TABLE IF NOT EXISTS alignments (
                run_id TEXT NOT NULL REFERENCES runs(run_id), align_id TEXT NOT NULL,
                seq INTEGER NOT NULL, relation TEXT NOT NULL, zh_node_ids_json TEXT NOT NULL,
                en_node_ids_json TEXT NOT NULL, score REAL NOT NULL, confidence TEXT NOT NULL,
                length_ratio REAL NOT NULL, anchor_group TEXT,
                PRIMARY KEY(run_id, align_id)
            );
            CREATE TABLE IF NOT EXISTS triage_items (
                run_id TEXT NOT NULL REFERENCES runs(run_id), task_id TEXT NOT NULL,
                align_id TEXT NOT NULL, kind TEXT NOT NULL, severity TEXT NOT NULL,
                zh_node_ids_json TEXT NOT NULL, en_node_ids_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY(run_id, task_id)
            );
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id),
                kind TEXT NOT NULL, status TEXT NOT NULL, result_json TEXT, error_code TEXT,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS glossary_terms (
                run_id TEXT NOT NULL REFERENCES runs(run_id), term_id TEXT NOT NULL,
                en_term TEXT NOT NULL, preferred_zh TEXT NOT NULL, en_count INTEGER NOT NULL,
                zh_match_count INTEGER NOT NULL, consensus_ratio REAL NOT NULL,
                source TEXT NOT NULL, variants_json TEXT NOT NULL,
                evidence_node_ids_json TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY(run_id, term_id)
            );
            CREATE TABLE IF NOT EXISTS review_records (
                run_id TEXT NOT NULL REFERENCES runs(run_id), task_id TEXT NOT NULL,
                engine TEXT NOT NULL, maker_decision TEXT NOT NULL, checker_verdict TEXT NOT NULL,
                patch_id TEXT, rejection_code TEXT, created_at TEXT NOT NULL,
                PRIMARY KEY(run_id, task_id)
            );
            CREATE TRIGGER IF NOT EXISTS immutable_run_snapshot
                BEFORE UPDATE OF zh_source_path, zh_sha256, en_source_path, en_sha256,
                                 config_sha256, config_json, style_baseline, structure_json ON runs
                BEGIN SELECT RAISE(ABORT, 'ERR_IMMUTABLE_SNAPSHOT'); END;
            CREATE TRIGGER IF NOT EXISTS immutable_nodes_update BEFORE UPDATE ON nodes
                BEGIN SELECT RAISE(ABORT, 'ERR_IMMUTABLE_SNAPSHOT'); END;
            CREATE TRIGGER IF NOT EXISTS immutable_nodes_delete BEFORE DELETE ON nodes
                BEGIN SELECT RAISE(ABORT, 'ERR_IMMUTABLE_SNAPSHOT'); END;
            CREATE TRIGGER IF NOT EXISTS immutable_en_nodes_update BEFORE UPDATE ON en_nodes
                BEGIN SELECT RAISE(ABORT, 'ERR_IMMUTABLE_SNAPSHOT'); END;
            CREATE TRIGGER IF NOT EXISTS immutable_en_nodes_delete BEFORE DELETE ON en_nodes
                BEGIN SELECT RAISE(ABORT, 'ERR_IMMUTABLE_SNAPSHOT'); END;
        """)
        try:
            self._migrate_v1_1()
        except Exception:
            self._db.close()
            raise

    def _migrate_v1_1(self):
        # executescript commits implicitly, so use individual DDL statements in
        # one explicit transaction, including introspection under the write lock.
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            if "label" not in {row["name"] for row in self._db.execute("PRAGMA table_info(runs)")}:
                self._db.execute("ALTER TABLE runs ADD COLUMN label TEXT")
            columns = {row["name"] for row in self._db.execute("PRAGMA table_info(review_records)")}
            for name in _REVIEW_FIELDS:
                if name not in columns:
                    datatype = "INTEGER" if name == "defect_detected" else "TEXT"
                    self._db.execute(f"ALTER TABLE review_records ADD COLUMN {name} {datatype}")
            for statement in (
                """CREATE TABLE IF NOT EXISTS review_evidences (
                    run_id TEXT NOT NULL REFERENCES runs(run_id), evidence_id TEXT PRIMARY KEY,
                    defect_key TEXT NOT NULL, rule_version TEXT NOT NULL, context_fingerprint TEXT NOT NULL,
                    read_node_ids_json TEXT NOT NULL, writable_node_ids_json TEXT NOT NULL,
                    boundary_flags_json TEXT NOT NULL, glossary_epoch TEXT, stage_a_json TEXT,
                    witness_checks_json TEXT, stage_c_json TEXT, created_at TEXT NOT NULL)""",
                """CREATE TABLE IF NOT EXISTS node_features (
                    run_id TEXT NOT NULL REFERENCES runs(run_id), feature_version TEXT NOT NULL,
                    node_id TEXT NOT NULL, features_json TEXT NOT NULL, region_role TEXT NOT NULL,
                    narrative_positive INTEGER NOT NULL, signals_json TEXT NOT NULL, created_at TEXT NOT NULL,
                    PRIMARY KEY(run_id, feature_version, node_id),
                    FOREIGN KEY(run_id, node_id) REFERENCES nodes(run_id, node_id))""",
                """CREATE TABLE IF NOT EXISTS export_receipts (
                    export_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id),
                    mode TEXT NOT NULL, out_sha256 TEXT NOT NULL, applied_patch_ids_json TEXT NOT NULL,
                    normal_edit_count INTEGER NOT NULL, restore_edit_count INTEGER NOT NULL,
                    authorized_nodes INTEGER NOT NULL, total_nodes INTEGER NOT NULL,
                    pending_human_review_count INTEGER NOT NULL, uncheckable_count INTEGER NOT NULL,
                    unprocessed_count INTEGER NOT NULL, layout_skipped_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL)""",
                """CREATE TRIGGER IF NOT EXISTS immutable_review_evidences_update
                    BEFORE UPDATE ON review_evidences
                    BEGIN SELECT RAISE(ABORT, 'ERR_IMMUTABLE_EVIDENCE'); END""",
                """CREATE TRIGGER IF NOT EXISTS immutable_review_evidences_delete
                    BEFORE DELETE ON review_evidences
                    BEGIN SELECT RAISE(ABORT, 'ERR_IMMUTABLE_EVIDENCE'); END""",
                # SQLite REPLACE may skip DELETE triggers unless recursive_triggers
                # is on. Guard duplicate INSERTs as well to close that bypass.
                """CREATE TRIGGER IF NOT EXISTS immutable_review_evidences_replace
                    BEFORE INSERT ON review_evidences
                    WHEN EXISTS(SELECT 1 FROM review_evidences WHERE evidence_id=NEW.evidence_id)
                    BEGIN SELECT RAISE(ABORT, 'ERR_IMMUTABLE_EVIDENCE'); END""",
            ):
                self._db.execute(statement)

    def close(self):
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def create_run(self, extraction, config, en_source_path=None, en_sha256=None, *, label=None):
        label = _normalize_label(label)
        run_id = "run_" + datetime.now(timezone.utc).strftime("%Y%m%d_") + uuid.uuid4().hex[:12]
        if bool(en_source_path) != bool(en_sha256):
            raise ValueError("ERR_EN_SNAPSHOT")
        with self._db:
            self._db.execute("""INSERT INTO runs(run_id,status,zh_source_path,zh_sha256,
                en_source_path,en_sha256,config_sha256,config_json,style_baseline,
                structure_json,pause_state,created_at,label) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                run_id, "EXTRACTED", extraction["source_path"], extraction["book_sha256"],
                str(en_source_path) if en_source_path else None, en_sha256, config.config_sha256,
                canonical_json(config.data), canonical_json(extraction["style_baseline"]),
                canonical_json(extraction["structure"]), None, now(), label))
            self._db.executemany("INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", [
                (run_id, n["node_id"], n["spine_index"], n["xhtml_path"], n["dom_xpath"],
                 n["block_seq"], n["role"], n["edit_safety"], int(n["image_only"]),
                 n["raw_text"], n["text_sha256"], n["char_count"]) for n in extraction["nodes"]])
            self._event(run_id, "RUN_EXTRACTED")
        return self.get_run(run_id)

    def set_run_label(self, run_id, label) -> dict:
        self.get_run(run_id)
        label = _normalize_label(label)
        with self._db:
            self._db.execute("UPDATE runs SET label=? WHERE run_id=?", (label, run_id))
            self._event(run_id, "RUN_RENAMED")
        return self._anonymous_run(run_id)

    def _event(self, run_id, code):
        self._db.execute("INSERT INTO events(run_id,code,created_at) VALUES(?,?,?)",
                         (run_id, code, now()))

    def get_run(self, run_id):
        row = self._db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise ValueError("ERR_RUN_NOT_FOUND")
        result = dict(row)
        for field in ("style_baseline", "pause_state"):
            result[field] = json.loads(result[field]) if result[field] else None
        result.pop("config_json")
        result.pop("structure_json")
        return result

    def get_config(self, run_id):
        self.get_run(run_id)
        return merge_defaults(json.loads(self._db.execute("SELECT config_json FROM runs WHERE run_id=?",
                                                         (run_id,)).fetchone()[0]))

    def get_anonymous_structure(self, run_id):
        self.get_run(run_id)
        # Saved structure contains only whitelisted anonymous counters from extraction.
        structure = json.loads(self._db.execute("SELECT structure_json FROM runs WHERE run_id=?",
                                               (run_id,)).fetchone()[0])
        return {"run_id": run_id, "spine": [
            {key: item[key] for key in ("spine_index", "anonymous_id", "node_count",
                                       "char_count", "image_only", "edit_safety")}
            for item in structure]}

    def get_node(self, run_id, node_id):
        self.require_scope(run_id, node_id)
        row = self._db.execute("""SELECT node_id,spine_index,xhtml_path,dom_xpath,block_seq,
            role,edit_safety,image_only,text_sha256,char_count FROM nodes
            WHERE run_id=? AND node_id=?""", (run_id, node_id)).fetchone()
        if row is None:
            raise ValueError("ERR_NODE_NOT_FOUND")
        return dict(row)

    def node_exists(self, run_id, node_id):
        return self._db.execute("SELECT 1 FROM nodes WHERE run_id=? AND node_id=?",
                                (run_id, node_id)).fetchone() is not None

    def is_authorized(self, run_id, node_id):
        return self._db.execute("SELECT 1 FROM scope_grants WHERE run_id=? AND node_id=?",
                                (run_id, node_id)).fetchone() is not None

    def require_scope(self, run_id, node_id):
        if not self.is_authorized(run_id, node_id):
            raise ValueError("ERR_OUT_OF_SCOPE")

    def read_text(self, run_id, node_id):
        self.require_scope(run_id, node_id)
        return self._db.execute("SELECT raw_text FROM nodes WHERE run_id=? AND node_id=?",
                                (run_id, node_id)).fetchone()[0]

    def grant_scope(self, run_id, *, nodes=None, spine_indices=None, grant_all=False, label=None):
        """Resolve ranges against actual node order, then grant atomically."""
        self.get_run(run_id)
        if sum((nodes is not None, spine_indices is not None, bool(grant_all))) != 1:
            raise ValueError("ERR_SCOPE_SPEC")
        rows = self._db.execute("SELECT node_id,spine_index FROM nodes WHERE run_id=? "
                                "ORDER BY spine_index,block_seq", (run_id,)).fetchall()
        ids = [row["node_id"] for row in rows]
        selected = set()
        if grant_all:
            selected.update(ids)
        elif nodes is not None:
            for token in nodes.split(","):
                ends = token.strip().split("..")
                if len(ends) == 1 and ends[0] in ids:
                    selected.add(ends[0])
                elif len(ends) == 2 and all(e in ids for e in ends):
                    start, end = (ids.index(e) for e in ends)
                    if start > end:
                        raise ValueError("ERR_SCOPE_SPEC")
                    selected.update(ids[start:end + 1])
                else:
                    raise ValueError("ERR_NODE_NOT_FOUND")
        else:
            indices = set()
            for token in spine_indices.split(","):
                ends = token.strip().split("..")
                if not 1 <= len(ends) <= 2 or not all(e.isdecimal() for e in ends):
                    raise ValueError("ERR_SCOPE_SPEC")
                start, end = int(ends[0]), int(ends[-1])
                known = {item["spine_index"] for item in
                         self.get_anonymous_structure(run_id)["spine"]}
                if start > end or end - start > len(known) or not set(range(start, end + 1)) <= known:
                    raise ValueError("ERR_SCOPE_SPEC")
                indices.update(range(start, end + 1))
            selected.update(r["node_id"] for r in rows if r["spine_index"] in indices)
        if not selected:
            raise ValueError("ERR_SCOPE_EMPTY")
        with self._db:
            self._db.executemany("INSERT OR IGNORE INTO scope_grants VALUES (?,?,?,?)",
                                 [(run_id, n, label, now()) for n in ids if n in selected])
            self._event(run_id, "SCOPE_GRANTED")
        return {"run_id": run_id, "granted_count": len(selected)}

    def _save_validated_patch(self, run_id, item):
        self.require_scope(run_id, item["node_id"])
        payload = canonical_json(item)
        with (nullcontext() if self._db.in_transaction else self._db):
            old = self._db.execute("SELECT payload FROM patches WHERE run_id=? AND patch_id=?",
                                   (run_id, item["patch_id"])).fetchone()
            if old:
                if old[0] != payload:
                    raise ValueError("ERR_PATCH_ID_CONFLICT")
                return
            self._db.execute("INSERT INTO patches VALUES (?,?,?,?,?,?)", (
                run_id, item["patch_id"], item["node_id"], item["verdict"], payload, now()))
            if item["verdict"] == "APPROVED":
                self._db.execute("UPDATE runs SET status='PATCHED' WHERE run_id=?", (run_id,))
            self._event(run_id, "PATCH_IMPORTED")

    def query_report(self, run_id, node_id=None, keyword=None, *, include_original=False):
        self.get_run(run_id)
        if node_id is not None:
            self.require_scope(run_id, node_id)
        rows = self._db.execute("""SELECT p.payload FROM patches p JOIN scope_grants g
            ON p.run_id=g.run_id AND p.node_id=g.node_id WHERE p.run_id=?
            AND (? IS NULL OR p.node_id=?) ORDER BY p.created_at,p.patch_id""",
                                (run_id, node_id, node_id)).fetchall()
        items = [json.loads(r[0]) for r in rows]
        if keyword is not None:
            items = [p for p in items if keyword in p["new_text"] or keyword in p["reason"]]
        if include_original:
            for item in items:
                item["original_text"] = self.read_text(run_id, item["node_id"])
        return {"run_id": run_id, "patches": items}

    def _anonymous_run(self, run_id):
        run = self.get_run(run_id)
        result = {key: run[key] for key in (
            "run_id", "status", "style_baseline", "pause_state", "created_at")}
        result.update(label=run.get("label"), zh_sha256_prefix=run["zh_sha256"][:16],
                      en_sha256_prefix=run["en_sha256"][:16] if run["en_sha256"] else None,
                      has_en_source=run["en_sha256"] is not None)
        for key, table, extra in (
                ("zh_node_count", "nodes", ""), ("authorized_node_count", "scope_grants", ""),
                ("approved_patches_count", "patches", " AND verdict='APPROVED'")):
            result[key] = self._db.execute(
                f"SELECT count(*) FROM {table} WHERE run_id=?{extra}", (run_id,)).fetchone()[0]
        return result

    def list_runs(self, limit=50) -> list[dict]:
        rows = self._db.execute("SELECT run_id FROM runs ORDER BY created_at DESC,run_id DESC LIMIT ?",
                                (max(0, limit),)).fetchall()
        return [self._anonymous_run(row[0]) for row in rows]

    def list_jobs(self, run_id, limit=20) -> list[dict]:
        self.get_run(run_id)
        rows = self._db.execute("SELECT job_id FROM jobs WHERE run_id=? "
                                "ORDER BY created_at DESC,job_id DESC LIMIT ?",
                                (run_id, max(0, limit))).fetchall()
        return [self.get_job(row[0]) for row in rows]

    def get_scope_coverage(self, run_id) -> dict:
        result = self.get_anonymous_structure(run_id)
        rows = self._db.execute("SELECT n.node_id,n.spine_index,g.node_id AS granted,g.label "
                                "FROM nodes n LEFT JOIN scope_grants g ON n.run_id=g.run_id "
                                "AND n.node_id=g.node_id WHERE n.run_id=? "
                                "ORDER BY n.spine_index,n.block_seq", (run_id,)).fetchall()
        labels = {}
        for row in rows:
            if row["granted"] and row["label"] is not None:
                labels[row["label"]] = labels.get(row["label"], 0) + 1
        for item in result["spine"]:
            nodes = [row for row in rows if row["spine_index"] == item["spine_index"]]
            item.update(authorized_count=sum(row["granted"] is not None for row in nodes),
                        first_node_id=nodes[0]["node_id"] if nodes else None,
                        last_node_id=nodes[-1]["node_id"] if nodes else None)
        result.update(total_nodes=len(rows), total_authorized=sum(r["granted"] is not None for r in rows),
                      labels=labels)
        return result

    def get_run_overview(self, run_id) -> dict:
        run = self._anonymous_run(run_id)
        return {"run": run, "scope": {"total_nodes": run["zh_node_count"],
                                      "total_authorized": run["authorized_node_count"]},
                "alignment": self.get_alignment_summary(run_id), "triage": self.get_triage_summary(run_id),
                "glossary": self.get_glossary_summary(run_id), "review": self.get_review_summary(run_id),
                "pending_tasks": self.get_pending_review_summary(run_id),
                "approved_patches_count": run["approved_patches_count"], "jobs": self.list_jobs(run_id, limit=10),
                **self.get_coverage_and_outcomes(run_id)}

    def approved_patches(self, run_id):
        return [p for p in self.query_report(run_id)["patches"] if p["verdict"] == "APPROVED"]

    def save_en_nodes(self, run_id, en_nodes):
        self.get_run(run_id)
        nodes = list(en_nodes)
        with self._db:
            existing = self._db.execute(
                "SELECT en_node_id,text_sha256 FROM en_nodes WHERE run_id=?", (run_id,)).fetchall()
            if existing:
                hashes = {n["en_node_id"]: n["text_sha256"] for n in nodes}
                if len(existing) != len(nodes) or dict(existing) != hashes:
                    raise ValueError("ERR_IMMUTABLE_SNAPSHOT")
                return
            self._db.executemany("INSERT INTO en_nodes VALUES (?,?,?,?,?,?,?,?,?)", [
                (run_id, n["en_node_id"], n["spine_index"], n["block_seq"], n["role"],
                 int(n["image_only"]), n["raw_text"], n["text_sha256"], n["char_count"])
                for n in nodes])

    def has_en_nodes(self, run_id) -> bool:
        self.get_run(run_id)
        return self._db.execute("SELECT 1 FROM en_nodes WHERE run_id=? LIMIT 1",
                                (run_id,)).fetchone() is not None

    def _internal_list_zh_nodes(self, run_id):
        """Unscoped algorithm input; never expose through CLI/MCP."""
        self.get_run(run_id)
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM nodes WHERE run_id=? ORDER BY spine_index,block_seq", (run_id,))]

    def _internal_list_en_nodes(self, run_id):
        """Unscoped algorithm input; never expose through CLI/MCP."""
        self.get_run(run_id)
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM en_nodes WHERE run_id=? ORDER BY spine_index,block_seq", (run_id,))]

    def _internal_read_en_text(self, run_id, en_node_id):
        """Caller must enforce Chinese anchor scope before disclosure."""
        row = self._db.execute("SELECT raw_text FROM en_nodes WHERE run_id=? AND en_node_id=?",
                               (run_id, en_node_id)).fetchone()
        if row is None:
            raise ValueError("ERR_NODE_NOT_FOUND")
        return row[0]

    def save_alignments(self, run_id, alignments, *, set_status="ALIGNED"):
        self.get_run(run_id)
        if set_status is not None:
            try:
                set_status = RunStatus(set_status)
            except ValueError:
                raise ValueError("ERR_RUN_STATUS") from None
            if set_status in PAUSE_ACTIONS:
                raise ValueError("ERR_RUN_STATUS")
        rows = []
        for a in alignments:
            if (a["relation"] not in ("1:1", "1:2", "2:1", "1:0", "0:1")
                    or a["confidence"] not in ("high", "gray", "low")):
                raise ValueError("ERR_ALIGNMENT")
            rows.append((run_id, a["align_id"], a["seq"], a["relation"],
                         canonical_json(a["zh_node_ids"]), canonical_json(a["en_node_ids"]),
                         a["score"], a["confidence"], a["length_ratio"], a.get("anchor_group")))
        with self._db:
            self._db.execute("DELETE FROM alignments WHERE run_id=?", (run_id,))
            self._db.executemany("INSERT INTO alignments VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
            if set_status is not None:
                self._db.execute("UPDATE runs SET status=? WHERE run_id=? AND pause_state IS NULL",
                                 (set_status, run_id))
            self._event(run_id, "RUN_ALIGNED")

    def get_alignment_summary(self, run_id):
        from .align import _is_effective_node

        run = self.get_run(run_id)
        relations = dict(self._db.execute(
            "SELECT relation,count(*) FROM alignments WHERE run_id=? GROUP BY relation", (run_id,)))
        confidence = dict(self._db.execute(
            "SELECT confidence,count(*) FROM alignments WHERE run_id=? GROUP BY confidence", (run_id,)))
        zh = sum(_is_effective_node(n)
                 for n in self._internal_list_zh_nodes(run_id))
        en = sum(_is_effective_node(n)
                 for n in self._internal_list_en_nodes(run_id))
        return {"run_id": run_id, "by_relation": relations, "by_confidence": confidence,
                "zh_effective_nodes": zh, "en_effective_nodes": en,
                "pause_state": run["pause_state"], "status": run["status"]}

    def list_alignments_internal(self, run_id):
        """Algorithm metadata only; not a public disclosure API."""
        self.get_run(run_id)
        items = []
        for row in self._db.execute("SELECT * FROM alignments WHERE run_id=? ORDER BY seq", (run_id,)):
            item = dict(row)
            for side in ("zh", "en"):
                item[side + "_node_ids"] = json.loads(item.pop(side + "_node_ids_json"))
            items.append(item)
        return items

    def save_triage_items(self, run_id, items):
        self.get_run(run_id)
        rows = []
        for item in items:
            if (item["kind"] not in ("suspected_omission", "alignment_drift", "surface_anomaly", "fact_conflict")
                    or item["severity"] not in ("low", "medium", "high", "critical", "info", "warning")):
                raise ValueError("ERR_TRIAGE_ITEM")
            rows.append((run_id, item["task_id"], item["align_id"], item["kind"], item["severity"],
                         canonical_json(item["zh_node_ids"]), canonical_json(item["en_node_ids"]),
                         canonical_json(item.get("metrics", {})), item.get("created_at", now())))
        with self._db:
            self._db.execute("DELETE FROM triage_items WHERE run_id=?", (run_id,))
            self._db.executemany("INSERT INTO triage_items VALUES (?,?,?,?,?,?,?,?,?)", rows)
            self._db.execute("UPDATE runs SET status='SLICED' WHERE run_id=? AND status='ALIGNED' "
                             "AND pause_state IS NULL", (run_id,))
            self._event(run_id, "RUN_SLICED")
            for nid in self.list_authorized_node_ids(run_id):
                self._event(run_id, "TRIAGE_SCANNED:" + nid)

    def get_triage_summary(self, run_id):
        from .triage import scoped_triage_items
        self.get_run(run_id)
        visible, hidden = scoped_triage_items(self, run_id)
        by_kind, by_severity = {}, {}
        for row in self._db.execute("SELECT kind,severity FROM triage_items WHERE run_id=?", (run_id,)):
            by_kind[row["kind"]] = by_kind.get(row["kind"], 0) + 1
            by_severity[row["severity"]] = by_severity.get(row["severity"], 0) + 1
        return dict(run_id=run_id,by_kind=by_kind,by_severity=by_severity,
                    authorized_count=len(visible),hidden_out_of_scope_count=sum(hidden.values()),
                    bilingual_checked=bool(self.list_alignments_internal(run_id)))

    def list_authorized_node_ids(self, run_id) -> set[str]:
        self.get_run(run_id)
        return {r[0] for r in self._db.execute(
            "SELECT node_id FROM scope_grants WHERE run_id=?", (run_id,))}

    def save_glossary_terms(self, run_id, terms):
        self.get_run(run_id)
        rows = [(run_id, t["term_id"], t["en_term"], t["preferred_zh"], t["en_count"],
                 t["zh_match_count"], t["consensus_ratio"], t["source"],
                 canonical_json(t["variants"]), canonical_json(t["evidence_node_ids"]), now())
                for t in terms]
        with self._db:
            self._db.execute("DELETE FROM glossary_terms WHERE run_id=?", (run_id,))
            self._db.executemany("INSERT INTO glossary_terms VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
            self._event(run_id, "GLOSSARY_MINED")

    def list_glossary_terms_internal(self, run_id):
        """Unscoped terminology; never expose directly through CLI/MCP."""
        self.get_run(run_id)
        terms = []
        for row in self._db.execute(
                "SELECT * FROM glossary_terms WHERE run_id=? ORDER BY term_id", (run_id,)):
            term = dict(row)
            for key in ("variants", "evidence_node_ids"):
                term[key] = json.loads(term.pop(key + "_json"))
            terms.append(term)
        return terms

    def get_glossary_summary(self, run_id):
        authorized = self.list_authorized_node_ids(run_id)
        terms = self.list_glossary_terms_internal(run_id)
        visible = [t for t in terms if authorized.intersection(t["evidence_node_ids"])]
        return {"run_id": run_id, "total_terms": len(terms), "authorized_terms": len(visible),
                "hidden_out_of_scope_count": len(terms) - len(visible),
                "variant_terms_in_scope": sum(bool(t["variants"]) for t in visible)}

    def save_review_record(self, run_id, record):
        self.get_run(run_id)
        allowed = {"task_id", "engine", "maker_decision", "checker_verdict",
                   "patch_id", "rejection_code", *_REVIEW_FIELDS}
        required = {"task_id", "engine", "maker_decision", "checker_verdict"}
        if not isinstance(record, dict) or not required <= record.keys() <= allowed:
            raise ValueError("ERR_REVIEW_RECORD")
        if (record["maker_decision"] not in
                ("KEEP_ORIGINAL", "PROPOSE_PATCH", "SKIPPED_COMPLEX_MARKUP", "LLM_ERROR")
                or record["checker_verdict"] not in
                ("SKIPPED", "APPROVED", "REJECTED_KEEP_ORIGINAL", "GUARD_REJECTED",
                 "SKIPPED_COMPLEX_MARKUP", "LLM_ERROR")):
            raise ValueError("ERR_REVIEW_RECORD")
        # Only machine identifiers, enums and error codes may be persisted here.
        for key in ("task_id", "engine", "patch_id"):
            value = record.get(key)
            if value is None and key == "patch_id":
                continue
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
                raise ValueError("ERR_REVIEW_RECORD")
        code = record.get("rejection_code")
        if code is not None and (not isinstance(code, str) or not re.fullmatch(r"ERR_[A-Z0-9_]+", code)):
            raise ValueError("ERR_REVIEW_RECORD")
        for field, choices in (("outcome", REVIEW_OUTCOMES), ("reason_code", REVIEW_REASON_CODES)):
            if record.get(field) is not None and record[field] not in choices:
                raise ValueError("ERR_REVIEW_RECORD")
        defect = record.get("defect_detected")
        if defect is not None and (type(defect) is not int or defect not in (0, 1)):
            raise ValueError("ERR_REVIEW_RECORD")
        for field in ("rule_version", "context_fingerprint", "defect_key", "evidence_id"):
            if record.get(field) is not None and not _safe_identifier(record[field]):
                raise ValueError("ERR_REVIEW_RECORD")
        with self._db:
            self._db.execute("""INSERT OR REPLACE INTO review_records(
                run_id,task_id,engine,maker_decision,checker_verdict,patch_id,rejection_code,created_at,
                outcome,reason_code,defect_detected,evidence_id,rule_version,context_fingerprint,defect_key)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                run_id, record["task_id"], record["engine"], record["maker_decision"],
                record["checker_verdict"], record.get("patch_id"), code, now(),
                *(record.get(k) for k in _REVIEW_FIELDS)))

    def save_review_evidence(self, run_id, evidence):
        """Append private evidence once; scope must be valid at capture time."""
        self.get_run(run_id)
        for key in ("evidence_id", "defect_key", "rule_version", "context_fingerprint"):
            if not _safe_identifier(evidence.get(key)):
                raise ValueError("ERR_REVIEW_EVIDENCE")
        if evidence.get("glossary_epoch") is not None and not _safe_identifier(evidence["glossary_epoch"]):
            raise ValueError("ERR_REVIEW_EVIDENCE")
        read, writable = evidence["read_node_ids"], evidence["writable_node_ids"]
        if (not isinstance(read, (tuple, list)) or not isinstance(writable, (tuple, list))
                or any(not _safe_identifier(n) for n in (*read, *writable))
                or len(set(read)) != len(read) or len(set(writable)) != len(writable)
                or not set(writable) <= set(read) or not isinstance(evidence["boundary_flags"], dict)):
            raise ValueError("ERR_REVIEW_EVIDENCE")
        for nid in read:
            self.require_evidence_scope(run_id, nid)
        with self._db:
            self._db.execute("""INSERT INTO review_evidences(
                run_id,evidence_id,defect_key,rule_version,context_fingerprint,read_node_ids_json,
                writable_node_ids_json,boundary_flags_json,glossary_epoch,stage_a_json,
                witness_checks_json,stage_c_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                run_id, *(evidence[k] for k in ("evidence_id", "defect_key", "rule_version", "context_fingerprint")),
                canonical_json(read), canonical_json(writable), canonical_json(evidence["boundary_flags"]),
                evidence.get("glossary_epoch"), *(canonical_json(evidence[k]) if evidence.get(k) is not None
                else None for k in ("stage_a", "witness_checks", "stage_c")), now()))

    def require_evidence_scope(self, run_id, node_id):
        """English IDs are side-qualified to avoid collisions with Chinese IDs."""
        if not node_id.startswith("en:"):
            self.require_scope(run_id, node_id)
            return
        from .triage import _scope_anchors, _visible
        alignments = self.list_alignments_internal(run_id)
        previous, following = _scope_anchors(alignments)
        authorized = self.list_authorized_node_ids(run_id)
        if not any(node_id[3:] in a["en_node_ids"] and _visible(a["zh_node_ids"], a, authorized, previous, following)
                   for a in alignments):
            raise ValueError("ERR_OUT_OF_SCOPE")

    def get_review_evidence_internal(self, run_id, evidence_id):
        """Private historical evidence; callers must enforce current disclosure scope."""
        self.get_run(run_id)
        row = self._db.execute("SELECT * FROM review_evidences WHERE run_id=? AND evidence_id=?",
                               (run_id, evidence_id)).fetchone()
        if row is None:
            raise ValueError("ERR_REVIEW_EVIDENCE_NOT_FOUND")
        result = dict(row)
        for key in ("read_node_ids", "writable_node_ids", "boundary_flags", "stage_a", "witness_checks", "stage_c"):
            value = result.pop(key + "_json")
            result[key] = json.loads(value) if value is not None else None
        return result

    def save_node_features(self, run_id, items, *, feature_version="v1.1"):
        """Atomically upsert a versioned derived cache, leaving nodes immutable."""
        self.get_run(run_id)
        if not _safe_identifier(feature_version):
            raise ValueError("ERR_NODE_FEATURES")
        rows = []
        for item in items:
            positive, role = item["narrative_positive"], item["region_role"]
            if (role not in _REGION_ROLES or type(positive) is not int or positive not in (0, 1)
                    or (positive and role != "narrative_body") or not isinstance(item["features"], dict)
                    or any(not _safe_identifier(s) for s in item["signals"])):
                raise ValueError("ERR_NODE_FEATURES")
            rows.append((run_id, feature_version, item["node_id"], canonical_json(item["features"]),
                         role, positive, canonical_json(item["signals"]), now()))
        with self._db:
            self._db.executemany("""INSERT INTO node_features(
                run_id,feature_version,node_id,features_json,region_role,narrative_positive,signals_json,created_at)
                VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(run_id,feature_version,node_id) DO UPDATE SET
                features_json=excluded.features_json, region_role=excluded.region_role,
                narrative_positive=excluded.narrative_positive, signals_json=excluded.signals_json""", rows)

    def get_node_features_internal(self, run_id, node_id=None, *, feature_version="v1.1"):
        """Private cache rows in node order; contains no original text."""
        self.get_run(run_id)
        if not _safe_identifier(feature_version):
            raise ValueError("ERR_NODE_FEATURES")
        result = []
        for row in self._db.execute("""SELECT f.* FROM node_features f JOIN nodes n
                ON n.run_id=f.run_id AND n.node_id=f.node_id
                WHERE f.run_id=? AND f.feature_version=? AND (? IS NULL OR f.node_id=?)
                ORDER BY n.spine_index,n.block_seq""", (run_id, feature_version, node_id, node_id)):
            item = dict(row)
            item["features"] = json.loads(item.pop("features_json"))
            item["signals"] = json.loads(item.pop("signals_json"))
            result.append(item)
        return result

    def save_export_receipt(self, run_id, receipt):
        """Record supplied export facts; does not perform or certify an export."""
        self.get_run(run_id)
        counts = ("normal_edit_count", "restore_edit_count", "authorized_nodes", "total_nodes",
                  "pending_human_review_count", "uncheckable_count", "unprocessed_count", "layout_skipped_count")
        if (not _safe_identifier(receipt.get("export_id")) or receipt.get("mode") not in ("clean", "marked")
                or not isinstance(receipt.get("out_sha256"), str)
                or not re.fullmatch(r"[a-f0-9]{64}", receipt["out_sha256"])
                or any(type(receipt.get(k)) is not int or receipt[k] < 0 for k in counts)
                or receipt["authorized_nodes"] > receipt["total_nodes"]
                or not isinstance(receipt.get("applied_patch_ids"), (list, tuple))
                or any(not _safe_identifier(p) for p in receipt["applied_patch_ids"])):
            raise ValueError("ERR_EXPORT_RECEIPT")
        with self._db:
            self._db.execute("""INSERT INTO export_receipts(
                export_id,run_id,mode,out_sha256,applied_patch_ids_json,normal_edit_count,restore_edit_count,
                authorized_nodes,total_nodes,pending_human_review_count,uncheckable_count,unprocessed_count,
                layout_skipped_count,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                receipt["export_id"], run_id, receipt["mode"], receipt["out_sha256"],
                canonical_json(receipt["applied_patch_ids"]), *(receipt[k] for k in counts), now()))

    def list_export_receipts(self, run_id):
        self.get_run(run_id)
        result = []
        for row in self._db.execute("SELECT * FROM export_receipts WHERE run_id=? ORDER BY created_at,export_id", (run_id,)):
            item = dict(row)
            item["applied_patch_ids"] = json.loads(item.pop("applied_patch_ids_json"))
            result.append(item)
        return result

    def _outcome_items_internal(self, run_id):
        """One logical item per task or independent patch, without prose."""
        self.get_run(run_id)
        tasks = {r["task_id"]: dict(r) for r in self._db.execute(
            "SELECT task_id,kind,align_id,zh_node_ids_json FROM triage_items WHERE run_id=?", (run_id,))}
        alignments = self.list_alignments_internal(run_id)
        alignment_positions = {a["align_id"]: i for i, a in enumerate(alignments)}
        records = {r["task_id"]: r for r in self.list_review_records_internal(run_id)}
        patches = {r["patch_id"]: json.loads(r["payload"]) for r in self._db.execute(
            "SELECT patch_id,payload FROM patches WHERE run_id=?", (run_id,))}
        items, bound = [], set()
        legacy = dict(zip(REVIEW_OUTCOMES, ("LEGACY_KEEP_ORIGINAL", "LEGACY_APPROVED", "LEGACY_REJECTED",
                                           "LEGACY_UNCHECKABLE", "LEGACY_LAYOUT_PROTECTED")))
        for tid in sorted(tasks.keys() | records.keys()):
            task, record = tasks.get(tid), records.get(tid)
            pid = record.get("patch_id") if record else None
            if not pid and "rev_" + tid in patches:
                pid = "rev_" + tid
            patch = patches.get(pid)
            if patch:
                bound.add(pid)
            outcome = infer_review_outcome(record) if record else None
            reason = record.get("reason_code") if record else "NOT_REVIEWED"
            if reason not in REVIEW_REASON_CODES:
                reason = legacy.get(outcome, "NOT_REVIEWED")
            if patch:
                outcome = {"APPROVED": "AUTO_APPROVED", "NEEDS_HUMAN_REVIEW": "NEEDS_HUMAN_REVIEW",
                           "REJECTED_KEEP_ORIGINAL": "KEEP_ORIGINAL", "SKIPPED_COMPLEX_MARKUP": "SKIPPED_LAYOUT_PROTECTED"}.get(patch["verdict"], outcome)
                reason = patch.get("downgrade_reason", legacy.get(outcome, reason))
            ids = json.loads(task["zh_node_ids_json"]) if task else ([patch["node_id"]] if patch else [])
            if task and not ids and task["align_id"] in alignment_positions:
                index = alignment_positions[task["align_id"]]
                left = next((a["zh_node_ids"][-1:] for a in reversed(alignments[:index]) if a["zh_node_ids"]), [])
                right = next((a["zh_node_ids"][:1] for a in alignments[index+1:] if a["zh_node_ids"]), [])
                ids = left + right
            defect = record.get("defect_detected") if record else None
            items.append(dict(item_id="patch:" + pid if patch else "task:" + tid, task_id=tid,
                              patch_id=pid, node_ids=ids, kind=task["kind"] if task else "unknown",
                              outcome=outcome, reason_code=reason if reason in REVIEW_REASON_CODES else "MISSING_EVIDENCE",
                              defect_detected=defect if type(defect) is int and defect in (0, 1) else None))
        for pid, patch in patches.items():
            if pid in bound:
                continue
            outcome = {"APPROVED": "AUTO_APPROVED", "NEEDS_HUMAN_REVIEW": "NEEDS_HUMAN_REVIEW",
                       "REJECTED_KEEP_ORIGINAL": "KEEP_ORIGINAL", "SKIPPED_COMPLEX_MARKUP": "SKIPPED_LAYOUT_PROTECTED"}.get(patch["verdict"])
            if outcome is None:
                continue
            reason = patch.get("downgrade_reason", legacy[outcome])
            items.append(dict(item_id="patch:" + pid, task_id=None, patch_id=pid,
                              node_ids=[patch["node_id"]], kind=patch["category"], outcome=outcome,
                              reason_code=reason if reason in REVIEW_REASON_CODES else "MISSING_EVIDENCE", defect_detected=None))
        unique = {}
        for item in items:
            if item["item_id"] in unique:
                prior = unique[item["item_id"]]
                prior["node_ids"] = list(dict.fromkeys([*prior["node_ids"], *item["node_ids"]]))
            else:
                unique[item["item_id"]] = item
        return list(unique.values())

    def list_unresolved_items(self, run_id, *, outcome=None, limit=100):
        if outcome is not None and outcome not in REVIEW_OUTCOMES:
            raise ValueError("ERR_REVIEW_OUTCOME")
        if type(limit) is not int or limit < 0:
            raise ValueError("ERR_REVIEW_LIMIT")
        self.get_run(run_id)
        spines = {r[0]: r[1] for r in self._db.execute("SELECT node_id,spine_index FROM nodes WHERE run_id=?", (run_id,))}
        result = []
        for item in self._outcome_items_internal(run_id):
            if item["outcome"] in {"KEEP_ORIGINAL", "AUTO_APPROVED"} or (outcome and item["outcome"] != outcome):
                continue
            for nid in item["node_ids"] or [None]:
                result.append({**{k: item[k] for k in ("item_id", "task_id", "outcome", "reason_code", "defect_detected")},
                               "node_id": nid, "spine_index": spines.get(nid),
                               "kind": item["kind"] if item["kind"] in {"suspected_omission", "alignment_drift", "surface_anomaly", "fact_conflict", "typo", "proper_noun", "omission_restore"} else "unknown"})
        # IDs are machine identifiers even for historical rows containing bad input.
        for row in result:
            for key in ("item_id", "task_id", "node_id"):
                if row[key] is not None and not _safe_identifier(row[key]):
                    row[key] = "anon_" + hashlib.sha256(str(row[key]).encode()).hexdigest()[:16]
        return result[:limit]

    def get_coverage_and_outcomes(self, run_id):
        authorized = self.list_authorized_node_ids(run_id)
        total = self._db.execute("SELECT count(*) FROM nodes WHERE run_id=?", (run_id,)).fetchone()[0]
        items = self._outcome_items_internal(run_id)
        scanned = {r[0].split(":", 1)[1] for r in self._db.execute(
            "SELECT code FROM events WHERE run_id=? AND code LIKE 'TRIAGE_SCANNED:%'", (run_id,))} & authorized
        counts = {k: 0 for k in ("unprocessed", "keep_original", "auto_approved", "auto_applied", "needs_human_review", "uncheckable", "skipped_layout_protected")}
        reviewed, represented = set(), set()
        recorded_tasks = {r["task_id"] for r in self.list_review_records_internal(run_id)}
        human_patches = {r[0].split(":", 1)[1].rsplit(":", 1)[0] for r in self._db.execute(
            "SELECT code FROM events WHERE run_id=? AND code LIKE 'HUMAN_REVIEW_RESOLVED:%'", (run_id,))}
        for item in items:
            # Only current authorized work contributes to completion claims.
            if not item["node_ids"]:
                continue
            if item["node_ids"] and not set(item["node_ids"]) <= authorized:
                continue
            represented.update(set(item["node_ids"]) & authorized)
            counts[item["outcome"].lower() if item["outcome"] else "unprocessed"] += 1
            if (item["outcome"] not in {None, "UNCHECKABLE", "SKIPPED_LAYOUT_PROTECTED"}
                    and (item["task_id"] in recorded_tasks or item["patch_id"] in human_patches)):
                reviewed.update(set(item["node_ids"]) & authorized)
        counts["unprocessed"] += len(authorized - scanned - represented)
        receipts = self.list_export_receipts(run_id)
        latest = receipts[-1] if receipts else None
        applied = set(latest["applied_patch_ids"]) if latest else set()
        approved = self.approved_patches(run_id)
        applied &= {p["patch_id"] for p in approved}
        counts["auto_applied"] = len(applied)
        counts["auto_approved"] = max(0, counts["auto_approved"] - len(applied))
        normal = sum(p["patch_id"] in applied and p["op"] != "insert_after" and p["category"] != "omission_restore" for p in approved)
        restore = len(applied) - normal
        scope = "NONE" if not authorized else "FULL" if len(authorized) == total else "PARTIAL"
        pending = any(counts[k] for k in ("unprocessed", "needs_human_review", "uncheckable", "skipped_layout_protected"))
        # Approved but not exported is also pending; partial work never claims full completion.
        pending |= counts["auto_approved"] > 0 or any(p["patch_id"] not in applied for p in approved)
        message = "SCOPE_NONE" if scope == "NONE" else f"SCOPE_{scope}_{'PENDING' if pending else 'DONE'}"
        coverage = dict(authorized_nodes=len(authorized), total_nodes=total, triage_scanned=len(scanned),
                        deep_reviewed=len(reviewed), normal_edits_applied=normal, restore_edits_applied=restore,
                        scope_status=scope, scope_message_code=message)
        return dict(outcomes=counts, coverage=coverage)

    def get_unresolved_detail(self, run_id, item_id):
        from .guards import compute_diff_signature
        item = next((i for i in self._outcome_items_internal(run_id) if i["item_id"] == item_id or i["patch_id"] == item_id), None)
        if item is None or item["outcome"] in {"KEEP_ORIGINAL", "AUTO_APPROVED"}:
            raise ValueError("ERR_UNRESOLVED_NOT_FOUND")
        if not item["node_ids"]:
            raise ValueError("ERR_OUT_OF_SCOPE")
        for nid in item["node_ids"]:
            self.require_scope(run_id, nid)
        result = dict(item_id=item["item_id"], outcome=item["outcome"], reason_code=item["reason_code"],
                      nodes=[dict(node_id=nid, original_text=self.read_text(run_id, nid)) for nid in item["node_ids"]],
                      bilingual=[], evidence_summary=None)
        if item["task_id"]:
            task = self._db.execute("SELECT align_id FROM triage_items WHERE run_id=? AND task_id=?", (run_id, item["task_id"])).fetchone()
            alignment = next((a for a in self.list_alignments_internal(run_id) if task and a["align_id"] == task[0]), None)
            if alignment:
                for nid in alignment["zh_node_ids"]:
                    self.require_scope(run_id, nid)
                result["bilingual"] = [dict(en_node_id=nid, raw_text=self._internal_read_en_text(run_id, nid)) for nid in alignment["en_node_ids"]]
        if item["patch_id"]:
            patch = json.loads(self._db.execute("SELECT payload FROM patches WHERE run_id=? AND patch_id=?", (run_id, item["patch_id"])).fetchone()[0])
            prior = self.read_text(run_id, patch["node_id"])
            sig = compute_diff_signature(prior if patch["op"] == "replace_text" else "", patch["new_text"], op=patch["op"], edits=patch.get("edits"))
            result.update(proposed_text=patch["new_text"], diff=dict(edit_spans=sig.edit_spans, added_fragments=sig.added_fragments, deleted_fragments=sig.deleted_fragments))
            witness = patch.get("source_witness")
            if witness:
                from .patch import _witness
                reference_only = dict(patch)
                reference_only.pop("evidence_id", None)
                _witness(self, run_id, reference_only)
                alignment = next((a for a in self.list_alignments_internal(run_id) if a["align_id"] == witness["align_id"]), None)
                if alignment and set(alignment["zh_node_ids"]) <= self.list_authorized_node_ids(run_id):
                    result["bilingual"] = [dict(en_node_id=nid, raw_text=self._internal_read_en_text(run_id, nid)) for nid in witness["en_node_ids"]]
            if patch.get("evidence_id"):
                ev = self.get_review_evidence_internal(run_id, patch["evidence_id"])
                for nid in ev["read_node_ids"]:
                    self.require_evidence_scope(run_id, nid)
                result["evidence_summary"] = {k: ev[k] for k in ("evidence_id", "rule_version", "context_fingerprint")}
        return result

    def resolve_human_review(self, run_id, patch_id, decision):
        from .patch import approve_human_patch
        if decision not in {"APPROVE", "REJECT_KEEP_ORIGINAL"}:
            raise ValueError("ERR_REVIEW_DECISION")
        row = self._db.execute("SELECT payload FROM patches WHERE run_id=? AND patch_id=?", (run_id, patch_id)).fetchone()
        if row is None:
            raise ValueError("ERR_PATCH_NOT_FOUND")
        item = json.loads(row[0])
        self.require_scope(run_id, item["node_id"])
        if item["verdict"] != "NEEDS_HUMAN_REVIEW":
            raise ValueError("ERR_PATCH_NOT_PENDING")
        group = [item]
        if item.get("group_id"):
            group = [json.loads(r[0]) for r in self._db.execute("SELECT payload FROM patches WHERE run_id=?", (run_id,))
                     if json.loads(r[0]).get("group_id") == item["group_id"]]
            if len(group) < 2 or any(p["verdict"] != "NEEDS_HUMAN_REVIEW" for p in group):
                raise ValueError("ERR_INCOMPLETE_QUOTE_GROUP")
        for member in group:
            self.require_scope(run_id, member["node_id"])
        candidates = [approve_human_patch(self, run_id, p, peers=[q for q in group if q is not p])
                      if decision == "APPROVE" else dict(p, verdict="REJECTED_KEEP_ORIGINAL") for p in group]
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            if decision == "APPROVE":
                from .patch import _combination_check, _terms
                _combination_check(self, self.get_run(run_id), [*self.approved_patches(run_id), *candidates], terms=_terms(self, run_id))
            for candidate in candidates:
                changed = self._db.execute("UPDATE patches SET verdict=?,payload=? WHERE run_id=? AND patch_id=? AND verdict='NEEDS_HUMAN_REVIEW'",
                                          (candidate["verdict"], canonical_json(candidate), run_id, candidate["patch_id"])).rowcount
                if changed != 1:
                    raise ValueError("ERR_PATCH_NOT_PENDING")
                self._event(run_id, "HUMAN_REVIEW_RESOLVED")
                self._event(run_id, "HUMAN_REVIEW_RESOLVED:" + candidate["patch_id"] + ":" + decision)
            if decision == "APPROVE":
                self._db.execute("UPDATE runs SET status='PATCHED' WHERE run_id=?", (run_id,))
        return dict(run_id=run_id, patch_id=patch_id, verdict=candidates[0]["verdict"],
                    resolved_patch_ids=[p["patch_id"] for p in candidates])

    def list_review_records_internal(self, run_id):
        self.get_run(run_id)
        return [dict(row) for row in self._db.execute(
            "SELECT * FROM review_records WHERE run_id=? ORDER BY task_id", (run_id,))]

    def mark_reviewed(self, run_id):
        if self.get_pause(run_id):
            raise ValueError("ERR_RUN_PAUSED")
        with self._db:
            self._db.execute("UPDATE runs SET status='PATCHED' WHERE run_id=? "
                             "AND status IN ('EXTRACTED','ALIGNED','SLICED') "
                             "AND pause_state IS NULL", (run_id,))
            self._event(run_id, "RUN_REVIEWED")

    def get_pending_review_summary(self, run_id) -> dict:
        from .triage import scoped_triage_items

        self.get_run(run_id)
        rows, hidden = scoped_triage_items(self, run_id)
        done = {r["task_id"] for r in self.list_review_records_internal(run_id)}
        pending_by_kind = {}
        for row in rows:
            if row["task_id"] not in done:
                kind = row["kind"]
                pending_by_kind[kind] = pending_by_kind.get(kind, 0) + 1
        return {"authorized_total": len(rows),
                "authorized_pending": sum(pending_by_kind.values()),
                "pending_by_kind": pending_by_kind,
                "hidden_out_of_scope_count": sum(hidden.values())}

    def get_review_summary(self, run_id):
        run = self.get_run(run_id)
        records = self.list_review_records_internal(run_id)
        maker, checker = {}, {}
        for record in records:
            m, c = record["maker_decision"], record["checker_verdict"]
            maker[m] = maker.get(m, 0) + 1
            checker[c] = checker.get(c, 0) + 1
        return {"run_id": run_id, "reviewed_count": len(records),
                "by_maker_decision": maker, "by_checker_verdict": checker,
                "approved_patches_count": sum(r["checker_verdict"] == "APPROVED"
                                              and r["patch_id"] is not None for r in records),
                "pause_state": run["pause_state"], "status": run["status"],
                **self.get_coverage_and_outcomes(run_id)}

    def create_job(self, run_id, kind) -> dict:
        self.get_run(run_id)
        if kind not in ("align", "triage", "review"):
            raise ValueError("ERR_JOB_KIND")
        job_id, timestamp = "job_" + uuid.uuid4().hex, now()
        with self._db:
            self._db.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?)",
                             (job_id, run_id, kind, "PENDING", None, None, timestamp, timestamp))
        return self.get_job(job_id)

    def update_job(self, job_id, status, *, result=None, error_code=None):
        job = self.get_job(job_id)
        if status not in ("PENDING", "RUNNING", "SUCCEEDED", "COMPLETED", "FAILED", "PAUSED"):
            raise ValueError("ERR_JOB_STATUS")
        if error_code is not None and error_code not in (
                "PAUSED_INSUFFICIENT_VRAM", "PAUSED_EDITION_MISMATCH"):
            # Only machine error codes may reach job polling responses.
            if (not isinstance(error_code, str) or not error_code.startswith("ERR_")
                    or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789" for c in error_code)):
                raise ValueError("ERR_JOB_ERROR_CODE")
        # Job results are anonymous summaries, never arbitrary algorithm payloads.
        if result is not None:
            summaries = (self.get_alignment_summary(job["run_id"]),
                         self.get_triage_summary(job["run_id"]),
                         self.get_review_summary(job["run_id"]))
            if not isinstance(result, dict) or not any(
                    all(k in summary and v == summary[k] for k, v in result.items())
                    for summary in summaries):
                raise ValueError("ERR_JOB_RESULT")
        with self._db:
            self._db.execute("UPDATE jobs SET status=?,result_json=?,error_code=?,updated_at=? "
                             "WHERE job_id=?", (status, canonical_json(result) if result is not None
                                               else None, error_code, now(), job_id))

    def get_job(self, job_id) -> dict:
        row = self._db.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise ValueError("ERR_JOB_NOT_FOUND")
        result = dict(row)
        result["result"] = json.loads(result.pop("result_json") or "null")
        return result

    def pause(self, run_id, reason, diagnostics):
        run = self.get_run(run_id)
        if reason not in PAUSE_ACTIONS:
            raise ValueError("ERR_PAUSE_REASON")
        allowed = {"zh_chapter_count", "en_chapter_count", "match_ratio", "unmatched_ratio",
                   "anonymous_node_indices", "free_vram_mb", "estimated_vram_mb", "safety_buffer_mb",
                   "zh_effective_nodes", "en_effective_nodes", "anchor_match_ratio",
                   "length_divergence_ratio"}
        if not isinstance(diagnostics, dict) or not diagnostics.keys() <= allowed:
            raise ValueError("ERR_PAUSE_DIAGNOSTICS")
        for value in diagnostics.values():
            values = value if isinstance(value, list) else [value]
            if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
                raise ValueError("ERR_PAUSE_DIAGNOSTICS")
        state = {"reason": reason, "diagnostics": diagnostics,
                 "allowed_actions": list(PAUSE_ACTIONS[reason]), "resume_status": run["status"]}
        if run["pause_state"]:
            existing = run["pause_state"]
            if existing["reason"] == reason and existing["diagnostics"] == diagnostics:
                return existing
            raise ValueError("ERR_ALREADY_PAUSED")
        with self._db:
            self._db.execute("INSERT INTO pause_records(run_id,reason,diagnostics,resume_status,created_at) "
                             "VALUES(?,?,?,?,?)", (run_id, reason, canonical_json(diagnostics), run["status"], now()))
            self._db.execute("UPDATE runs SET status=?,pause_state=? WHERE run_id=?",
                             (reason, canonical_json(state), run_id))
            self._event(run_id, reason)
        return state

    def get_pause(self, run_id):
        return self.get_run(run_id)["pause_state"]

    def resume(self, run_id, action):
        state = self.get_pause(run_id)
        if not state or action not in state["allowed_actions"]:
            raise ValueError("ERR_RESUME_ACTION")
        # Replacing a source requires a new run; this snapshot can never be rebound.
        if action == "replace_english_source":
            raise ValueError("ERR_NEW_RUN_REQUIRED")
        with self._db:
            self._db.execute("UPDATE pause_records SET resumed_at=?,action=? WHERE run_id=? "
                             "AND resumed_at IS NULL", (now(), action, run_id))
            self._db.execute("UPDATE runs SET status=?,pause_state=NULL WHERE run_id=?",
                             (state["resume_status"], run_id))
            self._event(run_id, "RUN_RESUMED")
        return self.get_run(run_id)

    def mark_exported(self, run_id):
        if self.get_pause(run_id):
            raise ValueError("ERR_RUN_PAUSED")
        with self._db:
            self._db.execute("UPDATE runs SET status='EXPORTED' WHERE run_id=?", (run_id,))
            self._event(run_id, "EPUB_EXPORTED")
