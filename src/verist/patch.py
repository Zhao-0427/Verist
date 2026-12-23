"""Deterministic patch ingestion with node-scoped, spoiler-free diagnostics."""

from dataclasses import asdict, dataclass, field
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import re
import sqlite3

from lxml import etree

from .epub import HANS, HANT
from . import guards as g
from .config import canonical_json
from .glossary import glossary_epoch


OPS = {"replace_text", "insert_after"}
INSERT_ANCHOR_ROLES = {"body", "epigraph"}
CATEGORIES = {"typo", "omission_restore", "proper_noun"}
VERDICTS = {"NEEDS_HUMAN_REVIEW", "APPROVED", "REJECTED_KEEP_ORIGINAL", "SKIPPED_COMPLEX_MARKUP",
            "SKIPPED_OUT_OF_SCOPE"}
FIELDS = {"patch_id", "run_id", "book_sha256", "node_id", "op", "category",
          "old_text_sha256", "new_text", "reason", "verdict"}
OPTIONAL_FIELDS = {"schema_version", "evidence_id", "source_witness", "edits", "group_id", "origin", "insert_order"}
HASH = re.compile(r"[0-9a-fA-F]{64}\Z")
CHATTER = re.compile(
    r"(?:\A\s*(?:好的[，,！!。\s]|当然[，,！!。\s]|以下是|下面是|这是修改后的|"
    r"这是修正后的|作为(?:一个)?(?:AI|人工智能)|抱歉[，,。\s]|"
    r"sure\b|certainly\b|here(?:'s| is| are)\b|as an ai\b|i (?:cannot|can't)\b))"
    r"|```|(?:希望这(?:对你|能)|如果你(?:需要|还有))", re.I)


@dataclass
class PatchValidationReport:
    """Only input indices and fixed codes are public; no submitted text is echoed."""

    run_id: str
    results: list[dict] = field(default_factory=list)

    @property
    def imported_count(self):
        return sum(item["stored"] for item in self.results)

    @property
    def approved_count(self):
        return sum(item["stored"] and item["verdict"] == "APPROVED"
                   for item in self.results)

    def to_dict(self):
        return {**asdict(self), "imported_count": self.imported_count,
                "approved_count": self.approved_count}


def _validate_fields(item):
    if (not isinstance(item, dict) or not FIELDS <= item.keys()
            or any(not isinstance(item[key], str) for key in FIELDS)
            or any(not item[key] for key in FIELDS - {"reason"})
            or not HASH.fullmatch(item["book_sha256"])
            or not HASH.fullmatch(item["old_text_sha256"])):
        return "ERR_PATCH_FIELDS"
    if item["op"] not in OPS:
        return "ERR_PATCH_OP"
    if item["category"] not in CATEGORIES:
        return "ERR_PATCH_CATEGORY"
    if item["verdict"] not in VERDICTS:
        return "ERR_PATCH_VERDICT"
    for key in ("patch_id", "node_id", "schema_version", "evidence_id", "group_id"):
        value = item.get(key)
        if value is not None and (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value)):
            return "ERR_PATCH_FIELDS"
    if item.get("origin", "manual_import") not in {"local_llm", "external_agent", "manual_import"}:
        return "ERR_PATCH_FIELDS"
    if "insert_order" in item and type(item["insert_order"]) is not int:
        return "ERR_PATCH_FIELDS"
    if "edits" in item and (item["op"] != "replace_text" or not isinstance(item["edits"], list)):
        return "ERR_PATCH_FIELDS"
    # XML 1.0 character validity, without parsing submitted markup as XML.
    try:
        etree.Element("p").text = item["new_text"]
    except (ValueError, UnicodeError):
        return "ERR_PATCH_TEXT"
    return None


def _quote_errors(text):
    """Track nesting errors; apostrophes inside words are not quotation marks."""
    text = re.sub(r"(?<=[A-Za-z])[‘’](?=[A-Za-z])", "", text)
    pairs = {"「": "」", "『": "』", "“": "”", "‘": "’"}
    stack, errors = [], 0
    for char in text:
        if char in pairs:
            stack.append(pairs[char])
        elif char in pairs.values():
            if stack and stack[-1] == char:
                stack.pop()
            else:
                errors += 1
    return errors + len(stack)


def _content_error(item, old_text, baseline, *, allowed_terms=()):
    """Context-free hard checks. Evidence/roles/quote flow are checked below."""
    if CHATTER.search(item["new_text"]):
        return "ERR_AI_CHATTER_DETECTED"
    prior = old_text if item["op"] == "replace_text" else ""
    try:
        sig = g.compute_diff_signature(prior, item["new_text"], op=item["op"], edits=item.get("edits"))
    except (ValueError, TypeError, KeyError):
        return "ERR_PATCH_EDITS"
    check = g.check_incremental_scripts(prior, item["new_text"], edits=item.get("edits"), allowed_terms=allowed_terms)
    if not check.allowed:
        return ("ERR_TARGET_LANGUAGE_MISMATCH" if g.FOREIGN_REWRITE in check.reason_codes
                else "ERR_FOREIGN_SCRIPT_INJECTED")
    opposite = {"zh-Hant": HANS, "zh-Hans": HANT}.get(baseline.get("script"), set())
    if sum(c in opposite for f in sig.added_fragments for c in f) > sum(
            c in opposite for f in sig.deleted_fragments for c in f):
        return "ERR_SCRIPT_MISMATCH"
    forbidden = {"corner_brackets": "“”‘’", "curly_quotes": "「」『』"}.get(baseline.get("quote_style"), "")
    if sum(c in forbidden for f in sig.added_fragments for c in f) > sum(
            c in forbidden for f in sig.deleted_fragments for c in f):
        return "ERR_QUOTE_STYLE_BROKEN"
    return None


def compose_replacements(old_text, patches):
    """Unique orthogonal snapshot edits, shared by ingestion and EPUB writing."""
    changes = []
    for patch in patches:
        sig = g.compute_diff_signature(old_text, patch["new_text"], edits=patch.get("edits"))
        if len(patches) > 1 and not sig.explicit_coordinates and g._ambiguous(old_text, sig.edits):
            raise ValueError("ERR_CROSS_CALL_PATCH_CONFLICT")
        changes.extend(sig.edits)
    changes.sort(key=lambda e: (e.start, e.end))
    for a, b in zip(changes, changes[1:]):
        if b.start < a.end or b.start == a.start or (a.start == a.end and b.start == a.end):
            raise ValueError("ERR_CROSS_CALL_PATCH_CONFLICT")
    cursor, parts = 0, []
    for edit in changes:
        parts.extend((old_text[cursor:edit.start], edit.replacement))
        cursor = edit.end
    parts.append(old_text[cursor:])
    return "".join(parts), [dict(start=e.start, end=e.end, replacement=e.replacement) for e in changes]


def _terms(store, run_id):
    authorized = store.list_authorized_node_ids(run_id)
    return [t for t in store.list_glossary_terms_internal(run_id)
            if set(t["evidence_node_ids"]).intersection(authorized)]


def evidence_context_fingerprint(store, run_id, evidence):
    """Versioned current-snapshot binding for internally verified evidence."""
    ids = sorted(evidence["read_node_ids"])
    for nid in ids:
        store.require_evidence_scope(run_id, nid)
    def node_hash(nid):
        if nid.startswith("en:"):
            row = store._db.execute("SELECT text_sha256 FROM en_nodes WHERE run_id=? AND en_node_id=?", (run_id, nid[3:])).fetchone()
            if row is None:
                raise ValueError("ERR_UNVERIFIED_WITNESS_REF")
            return row[0]
        return store.get_node(run_id, nid)["text_sha256"]
    data = {"run_id": run_id, "rule_version": evidence["rule_version"],
            "nodes": [(nid, node_hash(nid)) for nid in ids],
            "writable": sorted(evidence["writable_node_ids"]),
            "boundary_flags": evidence["boundary_flags"], "glossary_epoch": glossary_epoch(_terms(store, run_id))}
    return hashlib.sha256(canonical_json(data).encode()).hexdigest()


def _witness(store, run_id, item):
    """References are never accepted solely because a caller provided a field."""
    verified = False
    if item.get("evidence_id"):
        try:
            ev = store.get_review_evidence_internal(run_id, item["evidence_id"])
            checks = ev.get("witness_checks") or {}
            verified = (item["node_id"] in ev["writable_node_ids"] and ev["rule_version"] == "v1.1"
                        and checks.get("verified") is True and (ev.get("stage_c") or {}).get("decision") == "APPROVE"
                        and ev["context_fingerprint"] == evidence_context_fingerprint(store, run_id, ev)
                        and ev.get("glossary_epoch") == glossary_epoch(_terms(store, run_id)))
        except (ValueError, KeyError, TypeError):
            verified = False
        if not verified:
            raise ValueError("ERR_UNVERIFIED_WITNESS_REF")
    witness = item.get("source_witness")
    if witness is not None:
        try:
            if not isinstance(witness, dict) or set(witness) != {"en_node_ids", "en_text_sha256", "align_id"}:
                raise ValueError
            ids, hashes = witness["en_node_ids"], witness["en_text_sha256"]
            if (not isinstance(ids, list) or not ids or len(set(ids)) != len(ids)
                    or not isinstance(hashes, dict) or set(ids) != set(hashes)):
                raise ValueError
            alignments = store.list_alignments_internal(run_id)
            index = next(i for i, a in enumerate(alignments) if a["align_id"] == witness["align_id"])
            alignment = alignments[index]
            anchors = alignment["zh_node_ids"]
            if not anchors and alignment["relation"] == "1:0":
                left = next((a["zh_node_ids"][-1:] for a in reversed(alignments[:index]) if a["zh_node_ids"]), [])
                right = next((a["zh_node_ids"][:1] for a in alignments[index+1:] if a["zh_node_ids"]), [])
                anchors = left + right
            if item["node_id"] not in anchors or not set(ids) <= set(alignment["en_node_ids"]):
                raise ValueError
            for nid in anchors:
                store.require_scope(run_id, nid)
            for nid in ids:
                row = store._db.execute("SELECT text_sha256 FROM en_nodes WHERE run_id=? AND en_node_id=?", (run_id, nid)).fetchone()
                if row is None or row[0] != hashes[nid]:
                    raise ValueError
            verified = True
        except (ValueError, KeyError, TypeError, StopIteration):
            raise ValueError("ERR_UNVERIFIED_WITNESS_REF") from None
    return verified


def _profiles(store, run_id):
    """Use private structural metadata, but classify only authorized prose.

    A cache made under a broader scope cannot supply hidden narrative neighbors
    to the present scope. Feature extraction returns no text/title fields.
    """
    from .epub import extract_node_features
    cached=store.get_node_features_internal(run_id)
    features={r["node_id"]:r["features"] for r in cached}
    if not features:
        run=store.get_run(run_id)
        try:
            features=extract_node_features(run["zh_source_path"],run["zh_sha256"])
        except (OSError,ValueError):
            features={}
        if features:
            try:
                store.save_node_features(run_id, [dict(node_id=nid, features=feat,
                    region_role="unknown", narrative_positive=0, signals=()) for nid, feat in features.items()])
            except (OSError, ValueError, sqlite3.Error):
                pass  # Optional cache writes must not block read-only callers.
    result={}
    for window,_,_ in _authorized_windows(store,run_id):
        for p in g.profile_region_roles(window,features_by_node=features):
            result[p.node_id]=dict(region_role=p.functional_role,narrative_positive=int(p.narrative_positive_evidence))
    return result


def _authorized_windows(store, run_id):
    metadata = store._db.execute("SELECT node_id,spine_index,role FROM nodes WHERE run_id=? ORDER BY spine_index,block_seq", (run_id,)).fetchall()
    authorized = store.list_authorized_node_ids(run_id)
    windows, current, entry = [], [], "START"
    for i, row in enumerate(metadata):
        if current and (row["node_id"] not in authorized or row["spine_index"] != current[-1]["spine_index"]):
            windows.append((current, entry, row["spine_index"] == current[-1]["spine_index"]))
            current = []
        if row["node_id"] in authorized:
            if not current:
                entry = ("UNKNOWN" if i and metadata[i-1]["spine_index"] == row["spine_index"]
                         and metadata[i-1]["node_id"] not in authorized else "START")
            current.append(dict(row, raw_text=store.read_text(run_id, row["node_id"])))
    if current:
        windows.append((current, entry, False))
    return windows


def _assess_patch(store, run, item, profiles, terms):
    error = _validate_fields(item)
    if error:
        raise ValueError(error)
    if item["run_id"] != run["run_id"]:
        raise ValueError("ERR_RUN_ID_MISMATCH")
    if item["book_sha256"] != run["zh_sha256"]:
        raise ValueError("ERR_BOOK_HASH_MISMATCH")
    if not store.node_exists(run["run_id"], item["node_id"]):
        raise ValueError("ERR_NODE_NOT_FOUND")
    store.require_scope(run["run_id"], item["node_id"])
    node = store.get_node(run["run_id"], item["node_id"])
    if item["old_text_sha256"] != node["text_sha256"]:
        raise ValueError("ERR_OLD_TEXT_HASH_MISMATCH")
    if item["op"] == "replace_text" and node["edit_safety"] != "plain":
        item["verdict"] = "SKIPPED_COMPLEX_MARKUP"
        return None
    old = store.read_text(run["run_id"], item["node_id"])
    error = _content_error(item, old, run["style_baseline"], allowed_terms=[t["preferred_zh"] for t in terms])
    if error:
        raise ValueError(error)
    witness = _witness(store, run["run_id"], item)
    sig = g.compute_diff_signature(old if item["op"] == "replace_text" else "", item["new_text"], op=item["op"], edits=item.get("edits"))
    slot = g.check_quote_slot_invariance(old, item["new_text"], edits=item.get("edits"),
                                       protected_names=[t["preferred_zh"] for t in terms]) if item["op"] == "replace_text" else None
    if slot and g.CROSS_SLOT_EDIT in slot.reason_codes and sig.deleted_chars and g._quote_tokens(old):
        raise ValueError("ERR_QUOTE_SLOT_SHIFT")
    addition = item["op"] == "insert_after" or sig.has_unexplained_addition
    term_edit = any(variant and old.count(variant) == 1 and item["new_text"] == old.replace(variant, t["preferred_zh"], 1)
                    for t in terms for variant in t.get("variants", []))
    if sig.deleted_chars > 4 and not term_edit and not item.get("evidence_id"):
        raise ValueError("ERR_EXCESSIVE_REWRITE")
    reason = None
    if addition:
        profile = profiles.get(item["node_id"], {"region_role": "unknown", "narrative_positive": 0})
        role = profile["region_role"]
        if role in {"glossary_list", "toc_index", "frontmatter_meta", "heading", "caption", "footnote"} or (
                role == "epigraph" and not (item["op"] == "insert_after" and witness)):
            raise ValueError("ERR_NON_NARRATIVE_INSERT")
        if not profile["narrative_positive"] and role != "epigraph" or not witness:
            reason = "MISSING_EVIDENCE"
    else:
        if not (sig.is_atomic_candidate or term_edit or (witness and item.get("evidence_id")) or sig.quote_tokens_changed):
            raise ValueError("ERR_EXCESSIVE_REWRITE")
        if slot and not slot.exempt and not sig.quote_tokens_changed and not term_edit and not item.get("evidence_id"):
            reason = "AMBIGUOUS_EVIDENCE"
    if reason and item["verdict"] == "APPROVED":
        item["verdict"] = "NEEDS_HUMAN_REVIEW"
        item["downgrade_reason"] = reason
    return reason


def _combination_check(store, run, patches, *, terms):
    """Recompute final authorized streams, including prior calls and insertions."""
    replacements, insertions = defaultdict(list), defaultdict(list)
    for p in patches:
        (replacements if p["op"] == "replace_text" else insertions)[p["node_id"]].append(p)
    composed, independent = {}, set()
    for nid, group in replacements.items():
        old = store.read_text(run["run_id"], nid)
        new, edits = compose_replacements(old, group)
        error = _content_error(dict(group[0], new_text=new, edits=edits), old, run["style_baseline"],
                               allowed_terms=[t["preferred_zh"] for t in terms])
        if error:
            raise ValueError(error)
        slot = g.check_quote_slot_invariance(old, new, edits=edits, protected_names=[t["preferred_zh"] for t in terms])
        sig = g.compute_diff_signature(old, new, edits=edits)
        if g.CROSS_SLOT_EDIT in slot.reason_codes and sig.deleted_chars and g._quote_tokens(old):
            raise ValueError("ERR_QUOTE_SLOT_SHIFT")
        def quote_independent(p):
            local = g.compute_diff_signature(old, p["new_text"], edits=p.get("edits"))
            return (g.check_quote_slot_invariance(old, p["new_text"], edits=p.get("edits"),
                    protected_names=[t["preferred_zh"] for t in terms]).exempt or
                    (local.deleted_chars == 0 and not (local.quote_tokens_changed or
                     local.paragraph_boundaries_changed or local.inline_boundaries_changed)))
        # Composition can expose a continuation prefix or reclassify an apostrophe.
        if all(quote_independent(p) for p in group):
            if g._quote_structure(old) != g._quote_structure(new):
                raise ValueError("ERR_QUOTE_STYLE_BROKEN")
            independent.add(nid)
        composed[nid] = (new, edits)
    ambiguous = set()
    for window, entry, gap in _authorized_windows(store, run["run_id"]):
        if not any(n["node_id"] in replacements or n["node_id"] in insertions for n in window):
            continue
        old_analysis = g.scan_quote_stream(window, entry_state=entry, has_following_scope_gap=gap)
        new_window, old_window, edits_by_node = [], [], {}
        for n in window:
            old_window.append(n)
            new_window.append(dict(n, raw_text=(n["raw_text"] if n["node_id"] in independent else
                                               composed.get(n["node_id"], (n["raw_text"],))[0])))
            if n["node_id"] in composed and n["node_id"] not in independent:
                edits_by_node[n["node_id"]] = composed[n["node_id"]][1]
            for p in sorted(insertions.get(n["node_id"], []), key=lambda p: (p.get("insert_order", 0), p["patch_id"])):
                blank = dict(n, node_id="insert:" + p["patch_id"], raw_text="")
                old_window.append(blank)
                new_window.append(dict(blank, raw_text=p["new_text"]))
        new_analysis = g.scan_quote_stream(new_window, entry_state=entry, has_following_scope_gap=gap)
        if (any(g.MISMATCHED_QUOTE in n.reason_codes for n in new_analysis)
                and not any(g.MISMATCHED_QUOTE in n.reason_codes for n in old_analysis)):
            raise ValueError("ERR_QUOTE_STYLE_BROKEN")
        recovery = {}
        result = g._validate_quote_repair(old_window, new_window, entry_state=entry,
                    has_following_scope_gap=gap, edits_by_node=edits_by_node,
                    protected_names=[t["preferred_zh"] for t in terms], required=recovery)
        recovery_reads = {nid for ids in recovery.values() for nid in ids}
        if result.accepted and recovery:
            for p in patches:
                nid = p["node_id"]
                if p["op"] != "replace_text" or nid not in recovery_reads or nid in independent:
                    continue
                if not g.compute_diff_signature(store.read_text(run["run_id"], nid), p["new_text"]).quote_tokens_changed:
                    continue
                ev = store.get_review_evidence_internal(run["run_id"], p["evidence_id"]) if p.get("evidence_id") else None
                required = set().union(*(ids for ids in recovery.values() if nid in ids))
                if not _blind_recovery_verified(store, run["run_id"], p, ev, required):
                    ambiguous.add(nid)
        if not result.accepted:
            if g.UNKNOWN_QUOTE_CONTEXT in result.reason_codes:
                raise ValueError("ERR_SCOPE_GAP_UNKNOWN_QUOTE")
            if g.BOUNDARY_CHANGED in result.reason_codes:
                affected = [p for p in patches if p["node_id"] in {n["node_id"] for n in window}
                            and p["op"] == "replace_text" and g.compute_diff_signature(
                                store.read_text(run["run_id"], p["node_id"]), p["new_text"]).quote_tokens_changed]
                # Only a separately captured, current blind attribution result
                # may override a known continuation. Patch claims never suffice.
                blind = bool(affected)
                component_ids = {n.component_id for n in old_analysis if n.node_id in {p["node_id"] for p in affected}}
                required = {n.node_id for n in old_analysis if n.component_id in component_ids and n.component_id is not None}
                required.update(recovery_reads)
                new_entries = {n.node_id: n.entry_state.stack for n in new_analysis}
                required.update(n.node_id for n in old_analysis
                                if n.entry_state.stack != new_entries[n.node_id])
                competing = set()
                for p in affected:
                    ev = store.get_review_evidence_internal(run["run_id"], p["evidence_id"]) if p.get("evidence_id") else None
                    blind &= (_blind_recovery_verified(store, run["run_id"], p, ev, required)
                              if recovery else bool(ev and _witness(store, run["run_id"], p)
                                  and (ev.get("stage_c") or {}).get("quote_repair_verified") is True
                                  and required <= set(ev["read_node_ids"])))
                    witness = p.get("source_witness")
                    if witness:
                        source = "".join(store._internal_read_en_text(run["run_id"], nid) for nid in witness["en_node_ids"]).strip()
                        if (source.count('"') >= 2 and source.count('"') % 2 == 0 and source.endswith('"')) or (
                                any(q in source for q in "“‘") and _quote_errors(source) == 0):
                            competing.add(p["node_id"])
                if blind:
                    continue
                if competing and not recovery:
                    ambiguous.update(competing)
                    continue
                raise ValueError("ERR_CROSS_PARAGRAPH_QUOTE")
            if g.ATTRIBUTION_CHANGED in result.reason_codes:
                ambiguous.update(n["node_id"] for n in window if n["node_id"] in replacements
                                 and n["node_id"] not in independent)
            else:
                raise ValueError("ERR_QUOTE_STYLE_BROKEN")
    return ambiguous


def _blind_recovery_verified(store, run_id, patch, ev, required):
    if not ev or not _witness(store, run_id, patch):
        return False
    checks = ev["witness_checks"]
    proposal = checks.get("stage_b") or {}
    return (ev["stage_c"].get("quote_repair_verified") is True
            and checks.get("c_skipped") is not True
            and proposal.get("target_node_id") == patch["node_id"]
            and proposal.get("new_text") == patch["new_text"]
            and required <= set(ev["read_node_ids"]))


def import_patches(store, run_id, patch_items):
    """Single automatic gate. No caller-controlled manual/force bypass exists."""
    run = store.get_run(run_id)
    if run["pause_state"]:
        raise ValueError("ERR_RUN_PAUSED")
    if not isinstance(patch_items, (list, tuple)):
        raise ValueError("ERR_PATCH_ITEMS")
    profiles, terms = _profiles(store, run_id), _terms(store, run_id)
    report = PatchValidationReport(run_id)
    items = []
    for index, submitted in enumerate(patch_items):
        report.results.append(dict(index=index, stored=False, verdict=None, errors=[]))
        error = _validate_fields(submitted)
        if error:
            items.append(None)
            report.results[-1]["errors"].append(error)
        else:
            items.append(deepcopy({k: submitted[k] for k in FIELDS | OPTIONAL_FIELDS if k in submitted}))
    # Connected units share a group or original node; fail all conflicting peers.
    units = []
    for i, submitted in enumerate(patch_items):
        keys = set()
        if isinstance(submitted, dict):
            for kind, value in (("g", submitted.get("group_id")), ("p", submitted.get("patch_id")),
                                ("n", submitted.get("node_id") if submitted.get("op") == "replace_text" else None)):
                if isinstance(value, str):
                    keys.add((kind, value))
        touching = [u for u in units if u[1] & keys]
        indices = {i}
        for u in touching:
            indices |= u[0]
            keys |= u[1]
            units.remove(u)
        units.append((indices, keys))
    with store._db:
        store._db.execute("BEGIN IMMEDIATE")
        for indices, _ in units:
            selected = [items[i] for i in sorted(indices) if items[i] is not None]
            has_group = any(isinstance(patch_items[i], dict) and patch_items[i].get("group_id") for i in indices)
            error = next((report.results[i]["errors"][0] for i in sorted(indices) if report.results[i]["errors"]), None)
            store._db.execute("SAVEPOINT patch_unit")
            try:
                if error and has_group:
                    raise ValueError(error)
                existing = store.approved_patches(run_id)
                existing_by_id = {p["patch_id"]: p for p in existing}
                for item in list(selected):
                    try:
                        _assess_patch(store, run, item, profiles, terms)
                        prior = store._db.execute("SELECT payload FROM patches WHERE run_id=? AND patch_id=?", (run_id, item["patch_id"])).fetchone()
                        if prior:
                            saved = json.loads(prior[0])
                            if any(saved.get(k) != item.get(k) for k in FIELDS | OPTIONAL_FIELDS):
                                raise ValueError("ERR_PATCH_ID_CONFLICT")
                    except (ValueError, TypeError, KeyError) as exc:
                        if has_group:
                            raise
                        i = next(i for i in indices if items[i] is item)
                        report.results[i]["errors"] = [str(exc) if isinstance(exc, ValueError) and re.fullmatch(r"ERR_[A-Z0-9_]+", str(exc)) else "ERR_PATCH_FIELDS"]
                        selected.remove(item)
                if not selected:
                    store._db.execute("RELEASE patch_unit")
                    continue
                candidates = [p for p in selected if p["verdict"] in {"APPROVED", "NEEDS_HUMAN_REVIEW"}]
                combined = {**existing_by_id, **{p["patch_id"]: p for p in candidates}}
                for gid in {p["group_id"] for p in selected if p.get("group_id")}:
                    members = [p for p in combined.values() if p.get("group_id") == gid]
                    if len(members) < 2:
                        raise ValueError("ERR_INCOMPLETE_QUOTE_GROUP")
                ambiguous = _combination_check(store, run, list(combined.values()), terms=terms)
                for item in selected:
                    if item["node_id"] in ambiguous and item["verdict"] == "APPROVED":
                        old = store.read_text(run_id, item["node_id"])
                        if not g.check_quote_slot_invariance(old, item["new_text"], edits=item.get("edits")).exempt:
                            item.update(verdict="NEEDS_HUMAN_REVIEW", downgrade_reason="AMBIGUOUS_EVIDENCE")
                # A soft failure in a group also holds every other member back.
                held_groups = {p.get("group_id") for p in selected if p["verdict"] != "APPROVED" and p.get("group_id")}
                if any(p.get("group_id") in held_groups for p in existing):
                    raise ValueError("ERR_INCOMPLETE_QUOTE_GROUP")
                for p in selected:
                    if p.get("group_id") in held_groups and p["verdict"] == "APPROVED":
                        p.update(verdict="NEEDS_HUMAN_REVIEW", downgrade_reason="AMBIGUOUS_EVIDENCE")
                for i in sorted(indices):
                    item = items[i]
                    if item is None or not any(p is item for p in selected):
                        continue
                    store._save_validated_patch(run_id, item)
                    result = report.results[i]
                    result.update(stored=True, verdict=item["verdict"])
                    if item.get("downgrade_reason"):
                        result["downgrade_reason"] = item["downgrade_reason"]
                    if item["verdict"] == "SKIPPED_COMPLEX_MARKUP":
                        result["errors"].append("ERR_COMPLEX_MARKUP_PROTECTED")
                store._db.execute("RELEASE patch_unit")
            except (ValueError, TypeError, KeyError) as exc:
                store._db.execute("ROLLBACK TO patch_unit")
                store._db.execute("RELEASE patch_unit")
                code = str(exc) if isinstance(exc, ValueError) and re.fullmatch(r"ERR_[A-Z0-9_]+", str(exc)) else "ERR_PATCH_FIELDS"
                for i in indices:
                    report.results[i].update(stored=False, verdict=None, errors=[code])
    return report


def approve_human_patch(store, run_id, item, *, peers=()):
    """Called only by the explicit audited human-resolution service, not import."""
    from .epub import file_sha256
    run = store.get_run(run_id)
    if run["pause_state"]:
        raise ValueError("ERR_RUN_PAUSED")
    if file_sha256(run["zh_source_path"]) != run["zh_sha256"]:
        raise ValueError("ERR_BOOK_HASH_MISMATCH")
    terms, profiles = _terms(store, run_id), _profiles(store, run_id)
    candidate = deepcopy(item)
    candidate["verdict"] = "APPROVED"
    _assess_patch(store, run, candidate, profiles, terms)
    if candidate["verdict"] == "SKIPPED_COMPLEX_MARKUP":
        raise ValueError("ERR_COMPLEX_MARKUP_PROTECTED")
    _combination_check(store, run, [*store.approved_patches(run_id), *peers, candidate], terms=terms)
    candidate["verdict"] = "APPROVED"
    candidate.pop("downgrade_reason", None)
    return candidate
