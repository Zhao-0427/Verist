"""Pure deterministic patch facts and necessary safety checks.

No result here verifies a source anchor, speaker, translation, or terminology
evidence. Callers supply authorized nodes and evidence; these checks neither
fetch context nor authorize a patch. Coordinates are Python code-point offsets.
"""

from dataclasses import dataclass, replace
from difflib import SequenceMatcher
import re
import unicodedata
from collections.abc import Mapping, Sequence

from .unicode_scripts import script, script_extensions, script_long_name


BOUNDARY_CHANGED = "BOUNDARY_CHANGED"
CROSS_SLOT_EDIT = "CROSS_SLOT_EDIT"
AMBIGUOUS_EDIT = "AMBIGUOUS_EDIT"
ATTRIBUTION_CHANGED = "ATTRIBUTION_CHANGED"
NOT_ATOMIC = "NOT_ATOMIC"
UNKNOWN_QUOTE_CONTEXT = "UNKNOWN_QUOTE_CONTEXT"
UNBALANCED_QUOTES = "UNBALANCED_QUOTES"
PARTIAL_QUOTE_REPAIR = "PARTIAL_QUOTE_REPAIR"
STRAIGHT_QUOTE_AMBIGUITY = "STRAIGHT_QUOTE_AMBIGUITY"
MISMATCHED_QUOTE = "MISMATCHED_QUOTE"
UNMATCHED_CLOSER = "UNMATCHED_CLOSER"
SCOPE_CHANGED = "SCOPE_CHANGED"
UNSUPPORTED_SCRIPT = "UNSUPPORTED_SCRIPT"
UNSAFE_CHARACTER = "UNSAFE_CHARACTER"
INVALID_COMBINING_CONTEXT = "INVALID_COMBINING_CONTEXT"
INVALID_MIDDLE_DOT = "INVALID_MIDDLE_DOT"
FOREIGN_REWRITE = "FOREIGN_REWRITE"

_OPEN = {"「": "」", "『": "』", "“": "”", "‘": "’"}
_CLOSE = {v: k for k, v in _OPEN.items()}
_QUOTES = frozenset(_OPEN) | frozenset(_CLOSE) | frozenset("\"'")
_PARAGRAPH = re.compile(r"\r\n|[\r\n\x85\u2028\u2029]")
_BOUNDARY = re.compile(r"<[^>]*>|\r\n|[\r\n\x85\u2028\u2029「」『』“”‘’\"']")
_PRONOUNS = ("我", "你", "您", "他", "她", "它", "牠", "祂", "咱们", "我们",
             "你们", "他们", "她们", "咱們", "我們", "你們", "他們", "她們")
_ATTRIBUTION = ("说", "說", "问", "問", "道", "答", "喊", "叫", "笑", "叹", "嘆",
                "低声", "低聲", "喃喃", "回答", "表示", "嚷", "吼", "解释", "解釋")


@dataclass(frozen=True)
class TextEdit:
    """One original-snapshot [start, end) replacement, not semantic evidence."""

    start: int
    end: int
    replacement: str


@dataclass(frozen=True)
class DiffSignature:
    op: str
    deleted_chars: int
    inserted_chars: int
    hunk_count: int
    edit_spans: tuple[tuple[int, int], ...]
    new_edit_spans: tuple[tuple[int, int], ...]
    added_fragments: tuple[str, ...]
    deleted_fragments: tuple[str, ...]
    quote_tokens_changed: bool
    paragraph_boundaries_changed: bool
    inline_boundaries_changed: bool
    is_atomic_candidate: bool
    has_unexplained_addition: bool
    edits: tuple[TextEdit, ...]
    explicit_coordinates: bool


def _apostrophe(text: str, i: int) -> bool:
    return (text[i] in "‘’'" and 0 < i < len(text) - 1
            and text[i - 1] in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
            and text[i + 1] in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _boundaries(text: str) -> tuple[tuple[int, int, str], ...]:
    return tuple((m.start(), m.end(), m.group()) for m in _BOUNDARY.finditer(text)
                 if not (len(m.group()) == 1 and _apostrophe(text, m.start())))


def _quote_tokens(text: str) -> tuple[str, ...]:
    return tuple(token for _, _, token in _boundaries(text) if token in _QUOTES)


def _stream_tokens(text):
    return [(i, c) for i, c in enumerate(text) if c in _QUOTES and not _apostrophe(text, i)]


def _opening_prefix(text, tokens):
    prefix, cursor = [], 0
    for pos, ch in tokens:
        if ch not in _OPEN or text[cursor:pos].strip():
            break
        prefix.append(ch)
        cursor = pos + 1
    return prefix


def _quote_structure(text):
    tokens = _stream_tokens(text)
    # Unlike markup-aware slots the stream sees quotes even inside inline tags.
    return (tuple(t for _, _, t in _boundaries(text)),
            tuple(tuple(c for _, c in _stream_tokens(part)) for part in _PARAGRAPH.split(text)),
            _PARAGRAPH.findall(text), _opening_prefix(text, tokens))


def _coerce_edits(old: str, new: str, edits) -> tuple[TextEdit, ...]:
    if edits is None:
        return tuple(TextEdit(i, j, new[a:b]) for tag, i, j, a, b in
                     SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
                     if tag != "equal")
    result = tuple(e if isinstance(e, TextEdit) else TextEdit(**e) for e in edits)
    cursor, pieces = 0, []
    previous = None
    for e in result:
        if (type(e.start) is not int or type(e.end) is not int
                or not isinstance(e.replacement, str)
                or not cursor <= e.start <= e.end <= len(old)
                or (previous is not None and e.start == previous.start)):
            raise ValueError("invalid, unordered, or overlapping original edit coordinates")
        if old[e.start:e.end] == e.replacement:
            raise ValueError("explicit edits must change text")
        pieces.extend((old[cursor:e.start], e.replacement))
        cursor, previous = e.end, e
    pieces.append(old[cursor:])
    if "".join(pieces) != new:
        raise ValueError("explicit edits do not reproduce new snapshot")
    return result


def compute_diff_signature(old_text: str, new_text: str, *, op: str = "replace_text",
                           edits=None, quote_style=None) -> DiffSignature:
    """Describe the selected alignment; atomic *candidate* never means verified.

    Inferred edits use SequenceMatcher with autojunk disabled. Explicit edits
    must reproduce the snapshot exactly. A small bounded replacement (<=4 code
    points in either direction, <=2 hunks), or an interior <=2-point insertion,
    is only an objective candidate. Pure insertions still need addition evidence.
    quote_style is advisory; all supported boundary styles are always checked.
    """
    changes = _coerce_edits(old_text, new_text, edits)
    deleted = tuple(old_text[e.start:e.end] for e in changes)
    added = tuple(e.replacement for e in changes)
    d, i = sum(map(len, deleted)), sum(map(len, added))
    offset, new_spans = 0, []
    for e in changes:
        start = e.start + offset
        new_spans.append((start, start + len(e.replacement)))
        offset += len(e.replacement) - (e.end - e.start)
    q = _quote_tokens(old_text) != _quote_tokens(new_text)
    p = _PARAGRAPH.findall(old_text) != _PARAGRAPH.findall(new_text)
    tags = re.findall(r"<[^>]*>", old_text) != re.findall(r"<[^>]*>", new_text)
    atomic = (op == "replace_text" and d <= 4 and i <= 4 and bool(d or i)
              and (d > 0 or i <= 2)
              and len(changes) <= 2 and not (q or p or tags))
    return DiffSignature(op, d, i, len(changes), tuple((e.start, e.end) for e in changes),
                         tuple(new_spans), added, deleted, q, p, tags, atomic,
                         bool(i and (not atomic or d == 0) and any(
                             ch.isalnum() for fragment in added for ch in fragment)), changes, edits is not None)


@dataclass(frozen=True)
class SlotInvarianceResult:
    exempt: bool
    reason_codes: tuple[str, ...]
    edited_slots: tuple[int, ...] = ()


def _slots(text: str):
    bounds = _boundaries(text)
    starts = [0] + [end for _, end, _ in bounds]
    ends = [start for start, _, _ in bounds] + [len(text)]
    # A leading closing quote can close a quote entered in a prior paragraph.
    depth, minimum = 0, 0
    depths = [0]
    for _, _, token in bounds:
        depth += 1 if token in _OPEN else -1 if token in _CLOSE else 0
        minimum = min(minimum, depth)
        depths.append(depth)
    return bounds, tuple(zip(starts, ends)), tuple(d - minimum > 0 for d in depths)


def _ambiguous(old: str, changes: tuple[TextEdit, ...]) -> bool:
    """Reject alternative locations for an inferred edit in its equal context."""
    for index, e in enumerate(changes):
        lo = changes[index - 1].end if index else 0
        hi = changes[index + 1].start if index + 1 < len(changes) else len(old)
        source = old[lo:hi]
        target = old[lo:e.start] + e.replacement + old[e.end:hi]
        width, count = e.end - e.start, 0
        for pos in range(len(source) - width + 1):
            if source[:pos] + e.replacement + source[pos + width:] == target:
                count += 1
                if count > 1:
                    return True
    return False


def _intersects(start: int, end: int, a: int, b: int) -> bool:
    return start < b and a < end if start != end else a < start < b


def check_quote_slot_invariance(old_text: str, new_text: str, *, edits=None,
                                protected_names: Sequence[str] = (),
                                quote_style=None) -> SlotInvarianceResult:
    """Check boundary identity, unique local alignment, and external attribution.

    Placeholders are structured tuples, never user-collidable strings. A
    conservative size bound prevents arbitrary slot rewrites claiming exemption.
    This only exempts the quote check, not other evidence or layout checks.
    """
    sig = compute_diff_signature(old_text, new_text, edits=edits, quote_style=quote_style)
    old_b, old_s, inside = _slots(old_text)
    _, new_s, _ = _slots(new_text)
    if _quote_structure(old_text) != _quote_structure(new_text):
        return SlotInvarianceResult(False, (BOUNDARY_CHANGED,))
    if not sig.edits:
        return SlotInvarianceResult(True, ())
    if edits is None and _ambiguous(old_text, sig.edits):
        return SlotInvarianceResult(False, (AMBIGUOUS_EDIT,))
    located = []
    for e, (a, b) in zip(sig.edits, sig.new_edit_spans):
        candidates = [k for k, ((x, y), (u, v)) in enumerate(zip(old_s, new_s))
                      if x <= e.start <= e.end <= y and u <= a <= b <= v
                      and (e.start != e.end or x < e.start < y)]
        if len(candidates) != 1:
            return SlotInvarianceResult(False, (CROSS_SLOT_EDIT,))
        located.append(candidates[0])
    # A deletion in one slot reappearing in another is not a local correction.
    for i, deleted in enumerate(sig.deleted_fragments):
        if deleted and any(deleted in added and located[i] != located[j]
                           for j, added in enumerate(sig.added_fragments)):
            return SlotInvarianceResult(False, (CROSS_SLOT_EDIT,))
    for k, ((x, y), (u, v)) in enumerate(zip(old_s, new_s)):
        old_parts, new_parts, oc, nc = [], [], x, u
        for index, (e, (a, b), slot) in enumerate(zip(sig.edits, sig.new_edit_spans, located)):
            if slot == k:
                old_parts.extend((old_text[oc:e.start], (index,)))
                new_parts.extend((new_text[nc:a], (index,)))
                oc, nc = e.end, b
        old_parts.append(old_text[oc:y])
        new_parts.append(new_text[nc:v])
        if old_parts != new_parts:
            return SlotInvarianceResult(False, (CROSS_SLOT_EDIT,))
    for e, (a, b), k in zip(sig.edits, sig.new_edit_spans, located):
        if inside[k]:
            continue
        for text, span, slots in ((old_text, (e.start, e.end), old_s),
                                  (new_text, (a, b), new_s)):
            x, y = slots[k]
            for term in (*protected_names, *_PRONOUNS, *_ATTRIBUTION):
                if not term:
                    continue
                for match in re.finditer(re.escape(term), text[x:y]):
                    ts, te = x + match.start(), x + match.end()
                    near_quote = ((k > 0 and old_b[k - 1][2] in _QUOTES and ts - x <= 8)
                                  or (k < len(old_b) and old_b[k][2] in _QUOTES and y - te <= 8))
                    if (term in protected_names or term in _PRONOUNS or near_quote):
                        if _intersects(*span, ts, te):
                            return SlotInvarianceResult(False, (ATTRIBUTION_CHANGED,))
    if not sig.is_atomic_candidate:
        return SlotInvarianceResult(False, (NOT_ATOMIC,))
    return SlotInvarianceResult(True, (), tuple(located))


@dataclass(frozen=True)
class QuoteStreamState:
    stack: tuple[str, ...] = ()
    unknown: bool = False
    component_id: str | None = None


@dataclass(frozen=True)
class QuoteNodeAnalysis:
    node_id: str
    component_id: str | None
    entry_state: QuoteStreamState
    exit_state: QuoteStreamState
    depends_on_unknown: bool
    continued: bool
    unmatched_count: int
    reason_codes: tuple[str, ...]


def _validate_nodes(nodes):
    identifiers = [n["node_id"] for n in nodes]
    if any(not isinstance(i, str) for i in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("authorized nodes require unique string node_id values")
    if any(not isinstance(n["raw_text"], str) for n in nodes):
        raise TypeError("node raw_text must be a string")


def scan_quote_stream(nodes: Sequence[Mapping], *, entry_state: str = "START",
                      has_following_scope_gap: bool = False) -> tuple[QuoteNodeAnalysis, ...]:
    """Scan an already-authorized, ordered window, never reading other nodes.

    `scope_gap_before` explicitly marks an interior authorization discontinuity.
    A spine change/heading is a strong known break. A gap retains UNKNOWN, never
    invents an empty stack. Repeated opening prefixes compatible with the current
    stack are continuations, not additional nesting. Straight quotes remain
    ambiguous. Components are opaque IDs derived only from window positions.
    """
    return _scan_quote_stream(nodes, entry_state=entry_state,
                              has_following_scope_gap=has_following_scope_gap)


def _scan_quote_stream(nodes, *, entry_state, has_following_scope_gap, diagnostics=None,
                       recoveries=None, orphans=None):
    if entry_state not in {"START", "UNKNOWN"}:
        raise ValueError("entry_state must be START or UNKNOWN")
    _validate_nodes(nodes)
    state = QuoteStreamState(unknown=entry_state == "UNKNOWN")
    analyses = []
    serial = 0

    def finish(gap):
        if not analyses:
            return
        last = analyses[-1]
        if gap:
            if state.stack or state.unknown:
                for j, analysis in enumerate(analyses):
                    if state.component_id is not None and analysis.component_id == state.component_id:
                        analyses[j] = replace(analysis, depends_on_unknown=True)
            analyses[-1] = replace(analyses[-1], exit_state=replace(last.exit_state, unknown=True))
        elif state.stack:
            analyses[-1] = replace(last, unmatched_count=last.unmatched_count + len(state.stack),
                                   reason_codes=tuple(dict.fromkeys((*last.reason_codes, UNBALANCED_QUOTES))))

    for index, node in enumerate(nodes):
        strong = (node.get("role") == "heading" or (index and
                  (nodes[index - 1].get("spine_index") != node.get("spine_index")
                   or nodes[index - 1].get("role") == "heading")))
        gap = bool(node.get("scope_gap_before"))
        if strong or gap:
            finish(gap)
            state = QuoteStreamState(unknown=gap)
        entry = state
        stack, component = list(state.stack), state.component_id
        raw_text = node["raw_text"]
        tokens = _stream_tokens(raw_text)
        prefix = _opening_prefix(raw_text, tokens)
        skip = 0
        if prefix and stack:
            for size in range(min(len(prefix), len(stack)), 0, -1):
                if prefix[:size] == stack[:size] or prefix[:size] == stack[-size:]:
                    skip = size
                    break
        continued = bool(skip)
        errors, bad = [], 0
        node_component = component
        for token_index, (pos, ch) in enumerate(tokens):
            if token_index < skip:
                continue
            if component is None:
                if node_component is None:
                    serial += 1
                    node_component = f"quote-{serial}"
                component = node_component
                if node_component is None:
                    node_component = component
            if ch in "\"'":
                errors.append(STRAIGHT_QUOTE_AMBIGUITY)
                bad += 1
            elif ch in _OPEN:
                # Same-style nesting and outer-inside-inner nesting are invalid.
                if stack and (ch == stack[-1] or (stack[-1], ch) in
                              {("『", "「"), ("‘", "“")}):
                    errors.append(MISMATCHED_QUOTE)
                    bad += 1
                stack.append(ch)
            elif stack and stack[-1] == _CLOSE[ch]:
                stack.pop()
            elif stack:
                errors.append(MISMATCHED_QUOTE)
                bad += 1
                # The top did not match. Leave the second closer for the next iteration.
                if (not state.unknown and len(stack) >= 2
                        and (stack[-2], stack[-1]) in {("「", "『"), ("“", "‘")}
                        and _CLOSE[ch] == stack[-2]
                        and token_index + 1 < len(tokens) and tokens[token_index + 1][1] == ch
                        and not _PARAGRAPH.search(raw_text[pos:tokens[token_index + 1][0]])):
                    if recoveries is not None:
                        recoveries.append((index, stack[-2:], tokens[token_index + 1][0] > pos + 1))
                    stack.pop()
                    if diagnostics is not None:
                        diagnostics["quote_recovered_mismatch"] += 1
            elif not state.unknown:
                if orphans is not None:
                    orphans.setdefault(index, set()).add(_CLOSE[ch])
                errors.append(UNMATCHED_CLOSER)
                bad += 1
            if not stack and not state.unknown:
                component = None
        state = QuoteStreamState(tuple(stack), state.unknown, component)
        analyses.append(QuoteNodeAnalysis(node["node_id"], node_component, entry, state,
                                         bool(entry.unknown and tokens), continued, bad,
                                         tuple(dict.fromkeys(errors))))
    finish(has_following_scope_gap)
    return tuple(analyses)


@dataclass(frozen=True)
class QuoteRepairResult:
    accepted: bool
    reason_codes: tuple[str, ...]
    before_unbalanced: int
    after_unbalanced: int
    depends_on_unknown: bool = False


def _recovery_ranges(nodes, before, affected, entry_state, gap, required):
    """Track only actual recovery events and compatible orphan closers.

    An independently balanced dialogue consumes its own closers. It neither
    competes with the recovery nor proves a later orphan impossible.
    """
    if not any(MISMATCHED_QUOTE in before[i].reason_codes for i in affected):
        return False, False
    recoveries, orphans = [], {}
    _scan_quote_stream(nodes, entry_state=entry_state, has_following_scope_gap=gap,
                       recoveries=recoveries, orphans=orphans)
    competing = False
    for i, pair, spaced in recoveries:
        if i not in affected:
            continue
        end = i
        for j in range(i + 1, len(nodes)):
            if nodes[j].get("scope_gap_before"):
                return True, competing
            if (nodes[j].get("role") == "heading" or nodes[i].get("role") == "heading"
                    or nodes[j].get("spine_index") != nodes[i].get("spine_index")):
                break
            if j in orphans and orphans[j].intersection(pair):
                end = j
                competing = True
        else:
            if gap:
                return True, competing
        if spaced or end > i:
            component = before[i].component_id
            required.setdefault(component, {n.node_id for n in before if n.component_id == component})
            required[component].update(n["node_id"] for n in nodes[i:end + 1])
    return False, competing


def validate_quote_repair(old_nodes: Sequence[Mapping], new_nodes: Sequence[Mapping], *,
                          entry_state: str = "START", has_following_scope_gap: bool = False,
                          edits_by_node: Mapping | None = None,
                          protected_names: Sequence[str] = ()) -> QuoteRepairResult:
    """Necessary quote-structure check on the complete connected window.

    Acceptance does not verify speaker identity. Every component must be repaired
    completely; reducing a mismatch count is insufficient. Slot-invariant small
    edits are isolated from unrelated/UNKNOWN outer quote state.
    """
    return _validate_quote_repair(old_nodes, new_nodes, entry_state=entry_state,
        has_following_scope_gap=has_following_scope_gap, edits_by_node=edits_by_node,
        protected_names=protected_names, required={})


def _validate_quote_repair(old_nodes, new_nodes, *, entry_state, has_following_scope_gap,
                           edits_by_node, protected_names, required):
    if (len(old_nodes) != len(new_nodes) or any(
            tuple(a.get(k) for k in ("node_id", "role", "spine_index", "scope_gap_before")) !=
            tuple(b.get(k) for k in ("node_id", "role", "spine_index", "scope_gap_before"))
            for a, b in zip(old_nodes, new_nodes))):
        return QuoteRepairResult(False, (SCOPE_CHANGED,), 0, 0)
    before = scan_quote_stream(old_nodes, entry_state=entry_state,
                               has_following_scope_gap=has_following_scope_gap)
    after = scan_quote_stream(new_nodes, entry_state=entry_state,
                              has_following_scope_gap=has_following_scope_gap)
    bcount, acount = sum(n.unmatched_count for n in before), sum(n.unmatched_count for n in after)
    changed = [i for i, (a, b) in enumerate(zip(old_nodes, new_nodes)) if a["raw_text"] != b["raw_text"]]
    structural = []
    for i in changed:
        node_id = old_nodes[i]["node_id"]
        result = check_quote_slot_invariance(old_nodes[i]["raw_text"], new_nodes[i]["raw_text"],
                    edits=(edits_by_node or {}).get(node_id), protected_names=protected_names)
        if not result.exempt:
            structural.append(i)
    if not structural:
        return QuoteRepairResult(True, (), bcount, acount)
    groups = []
    for stream in (before, after):
        partition = {}
        for i, analysis in enumerate(stream):
            if analysis.component_id is not None:
                partition.setdefault(analysis.component_id, set()).add(i)
        groups.extend(partition.values())
    affected = set(structural)
    while True:
        expanded = affected.union(*(group for group in groups if group & affected))
        if expanded == affected:
            break
        affected = expanded
    bcount = sum(before[j].unmatched_count for j in affected)
    acount = sum(after[j].unmatched_count for j in affected)
    unknown = any(before[j].depends_on_unknown or after[j].depends_on_unknown for j in affected)
    if unknown:
        return QuoteRepairResult(False, (UNKNOWN_QUOTE_CONTEXT,), bcount, acount, True)
    if acount:
        reason = PARTIAL_QUOTE_REPAIR if 0 < acount < bcount else UNBALANCED_QUOTES
        return QuoteRepairResult(False, (reason,), bcount, acount)
    def state(n):
        return (n.unmatched_count, n.reason_codes, n.continued,
                n.entry_state.stack, n.exit_state.stack)

    for j in set(range(len(before))) - affected:
        if state(before[j]) != state(after[j]):
            return QuoteRepairResult(False, (UNBALANCED_QUOTES,), bcount, acount)
    # Unchanged boundaries but changed attribution/cross-slot text cannot be
    # approved by a stack check; they need independent semantic review.
    if any(_quote_tokens(old_nodes[i]["raw_text"]) == _quote_tokens(new_nodes[i]["raw_text"])
           for i in structural):
        return QuoteRepairResult(False, (ATTRIBUTION_CHANGED,), bcount, acount)
    gap, competing = _recovery_ranges(old_nodes, before, affected, entry_state,
                                      has_following_scope_gap, required)
    if gap:
        return QuoteRepairResult(False, (UNKNOWN_QUOTE_CONTEXT,), bcount, acount, True)
    if competing:
        return QuoteRepairResult(False, (BOUNDARY_CHANGED,), bcount, acount)
    if any(before[i].continued != after[i].continued for i in affected):
        return QuoteRepairResult(False, (BOUNDARY_CHANGED,), bcount, acount)
    # A paragraph without a prefix can inherit a different speaker. Preserve the
    # existing single missing-closer path, never a deletion or recovered mismatch.
    if any(before[i].entry_state.stack != after[i].entry_state.stack for i in affected):
        i = structural[0]
        old, new = old_nodes[i]["raw_text"], new_nodes[i]["raw_text"]
        missing_closer = (len(structural) == 1 and not before[i].reason_codes
                          and len(new) == len(old) + 1 and new.startswith(old)
                          and before[i].exit_state.stack == (_CLOSE.get(new[-1]),)
                          and any(UNBALANCED_QUOTES in before[j].reason_codes for j in affected))
        if not missing_closer:
            return QuoteRepairResult(False, (BOUNDARY_CHANGED,), bcount, acount)
    return QuoteRepairResult(True, (), bcount, acount)


@dataclass(frozen=True)
class RegionRoleProfile:
    node_id: str
    functional_role: str
    narrative_positive_evidence: bool
    signals: tuple[str, ...]


_ROLES = frozenset({"heading", "footnote", "caption", "epigraph"})
_META = re.compile(r"ISBN|copyright|all rights reserved|publisher|版权所有|版權所有|出版|版次|印刷|著作权|著作權", re.I)
_HEADING_TOC = re.compile(r"^(目录|目錄|contents|index|索引)$", re.I)
_HEADING_GLOSSARY = re.compile(r"^(词表|詞表|术语表|術語表|glossary)$", re.I)
_BILINGUAL = re.compile(r"^[A-Za-z][A-Za-z0-9 _'’\-]{0,55}\s+[\u3400-\u9fff].{0,40}$")
_DEFINITION = re.compile(r"^[^：:。！？!?]{1,20}[：:]\s*[^。！？!?]{1,60}[。]?$", re.S)
_TOC_LINE = re.compile(r"^(?:\d+[.、 ]|第[一二三四五六七八九十百0-9]+[章节章節]|[A-Z][.)、]\s)|(?:\.{2,}|…{2,})\s*\d+$|\s+\d+$")
_NARRATIVE_CUE = re.compile(r"[我你他她它]|他们|我們|于是|於是|随后|隨後|然后|然後|忽然|走|望|看|听|聽|推|转|轉|回到")


def profile_region_roles(nodes: Sequence[Mapping], *,
                         features_by_node: Mapping[str, Mapping] | None = None) -> tuple[RegionRoleProfile, ...]:
    """Conservative local role profiles; HTML/body labels are never positive proof.

    Features: link_density/link_char_ratio (0..1), ancestors (tag names),
    in_list, in_table, in_nav, epub_type, tag (including EPUB-derived features).
    Evidence families are deduplicated. Neighborhoods stop at spine, heading,
    explicit block_id changes, or scope_gap_before. Mixed regions stay local.
    """
    _validate_nodes(nodes)
    features_by_node = features_by_node or {}
    facts, blocks, headings = [], [], []
    block, heading = 0, ""
    for i, n in enumerate(nodes):
        text = n["raw_text"].strip()
        if (i and (n.get("spine_index") != nodes[i - 1].get("spine_index")
                   or n.get("block_id") != nodes[i - 1].get("block_id"))):
            block, heading = block + 1, ""
        if n.get("scope_gap_before"):
            block, heading = block + 1, ""
        if n.get("role") == "heading":
            block, heading = block + 1, text
        blocks.append(block)
        headings.append(heading)
        f = features_by_node.get(n["node_id"], {})
        ancestors = set(f.get("ancestors", ()))
        han = sum(script(ch) == "Hani" for ch in text)
        sentence = len(re.findall(r"[。！？!?](?:[」』”’])?", text))
        facts.append({"text": text, "features": f,
                      "gloss": bool((_BILINGUAL.fullmatch(text) and not sentence)
                                    or _DEFINITION.fullmatch(text)),
                      "toc": bool(len(text) < 90 and _TOC_LINE.search(text)),
                      "short": bool(text and len(text) <= 65),
                      "list": bool(ancestors & {"ul", "ol", "li", "table", "tr", "td", "dl"}
                                   or f.get("in_list") or f.get("in_table")),
                      "links": f.get("link_density", f.get("link_char_ratio", 0)) >= 0.5,
                      "nav": bool(f.get("in_nav")),
                      "meta": len(_META.findall(text)),
                      "narrative": bool(han >= 16 and sentence >= 1 and _NARRATIVE_CUE.search(text))})
    result = []
    for i, n in enumerate(nodes):
        own = facts[i]
        local = [facts[j] for j in range(max(0, i - 2), min(len(nodes), i + 3))
                 if blocks[j] == blocks[i] and nodes[j].get("role") != "heading"]
        signals = set()
        role = n.get("role")
        semantic = own["features"].get("epub_type", "")
        if role in _ROLES:
            role = str(role)
            signals.add("explicit_structural_role")
        elif semantic in {"footnote", "endnote", "caption", "epigraph"}:
            role = "footnote" if semantic == "endnote" else semantic
            signals.add("html_semantic_role")
        elif own["meta"] >= 2 or (own["meta"] and sum(bool(f["meta"]) for f in local) >= 2):
            role = "frontmatter_meta"
            signals.add("publication_metadata")
        elif own["gloss"] and (sum(f["gloss"] for f in local) >= 2 or
                              own["list"] or _HEADING_GLOSSARY.fullmatch(headings[i])):
            role = "glossary_list"
            signals.add("entry_pattern_sequence")
        elif own["nav"] or (own["short"] and ((own["toc"] and sum(f["toc"] for f in local) >= 2)
                               or (own["links"] and (own["list"] or own["toc"]))
                               or _HEADING_TOC.fullmatch(headings[i]))):
            role = "toc_index"
            signals.add("navigation_sequence")
        elif (own["narrative"] and not (own["list"] or own["links"])
              and sum(f["narrative"] for f in local) >= 2):
            role = "narrative_body"
            signals.update(("continuous_narrative", "sentence_and_action_evidence"))
        else:
            role = "unknown"
        if own["list"]:
            signals.add("html_list_or_table")
        if own["links"]:
            signals.add("link_density")
        if sum(f["short"] for f in local) >= 3:
            signals.add("dense_short_lines")
        keys = [f["text"].split()[0].casefold() for f in local if f["text"]]
        if len(keys) >= 3 and len(set(keys)) == len(keys) and keys == sorted(keys):
            signals.add("ordered_entries")
        if headings[i]:
            signals.add("neighbor_heading_boundary")
        result.append(RegionRoleProfile(n["node_id"], role, role == "narrative_body",
                                        tuple(sorted(signals))))
    return tuple(result)


@dataclass(frozen=True)
class ScriptCheckResult:
    allowed: bool
    reason_codes: tuple[str, ...]
    offending_codepoints: tuple[int, ...]
    checked_spans: tuple[tuple[int, int], ...]


def _term_char(ch: str) -> bool:
    # Han is not a word delimiter in general, but cannot bind a whole Chinese
    # sentence as evidence for an adjacent foreign identifier.
    return script(ch) != "Hani" and (unicodedata.category(ch)[0] in "LMN" or ch in "_-’'")


def _term_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start > 0 and _term_char(text[start - 1]):
        start -= 1
    while end < len(text) and _term_char(text[end]):
        end += 1
    return start, end


def _allowed_term_spans(text: str, terms: Sequence[str]):
    spans = []
    for term in terms:
        if not isinstance(term, str) or not term:
            raise ValueError("allowed_terms requires nonempty literal strings")
        for m in re.finditer(re.escape(term), text):
            a, b = m.span()
            if ((not _term_char(term[0]) or a == 0 or not _term_char(text[a - 1]))
                    and (not _term_char(term[-1]) or b == len(text) or not _term_char(text[b]))):
                spans.append((a, b))
    return spans


def _unsafe(ch: str) -> bool:
    cp = ord(ch)
    return (ch == "\ufffd" or unicodedata.category(ch)[0] == "C"
            or cp in {0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x3164, 0xFFA0}
            or 0x180B <= cp <= 0x180F or 0xFE00 <= cp <= 0xFE0F
            or 0xE0100 <= cp <= 0xE01EF)


def check_incremental_scripts(old_text: str, new_text: str, *, edits=None,
                              allowed_terms: Sequence[str] = (),
                              baseline_scripts: Sequence[str] = ("Hani",)) -> ScriptCheckResult:
    """Check only additions and their bound terms, with literal evidence.

    Existing foreign terms authorize only <=2-point local changes within the
    same term and script, never the same script anywhere else in the paragraph.
    Baseline is explicitly supplied (Chinese by default). An allowed term is
    exact case-sensitive evidence, never a global script grant. No homoglyph
    normalization is performed. Whole Chinese-to-foreign rewrites are forbidden
    even if a caller supplies the resulting foreign text as an allowed term.
    """
    baseline = frozenset(baseline_scripts)
    if not baseline or baseline & {"Zyyy", "Zinh", "Zzzz"}:
        raise ValueError("baseline_scripts requires concrete script codes")
    # Validate canonical short codes using our own generated property values.
    for value in baseline:
        script_long_name(value)
    sig = compute_diff_signature(old_text, new_text, edits=edits)
    authorized = _allowed_term_spans(new_text, allowed_terms)
    reasons, offending, checked = set(), set(), []
    old_han = sum(script(ch) == "Hani" for ch in old_text)
    new_han = sum(script(ch) == "Hani" for ch in new_text)
    removed_han = sum(script(ch) == "Hani" for text in sig.deleted_fragments for ch in text)
    new_foreign = sum(script(ch) not in {"Hani", "Zyyy", "Zinh", "Zzzz"}
                      for text in sig.added_fragments for ch in text)
    if old_han >= 4 and removed_han == old_han and not new_han and new_foreign:
        reasons.add(FOREIGN_REWRITE)
    for e, (a, b) in zip(sig.edits, sig.new_edit_spans):
        if a == b:
            continue
        x, y = _term_span(new_text, a, b)
        u, v = _term_span(old_text, e.start, e.end)
        checked.append((a, b))
        old_term, new_term = old_text[u:v], new_text[x:y]
        old_scripts = {script(ch) for ch in old_term} - {"Zyyy", "Zinh", "Zzzz", "Hani"}
        # Both endpoints must be inside a pre-existing foreign term. Expanding
        # over a Chinese edit cannot borrow evidence from an adjacent key.
        micro = (bool(old_term) and all(_term_char(ch) for ch in old_term)
                 and max(e.end - e.start, b - a) <= 2 and sig.deleted_chars <= 2
                 and sig.inserted_chars <= 2 and len(new_term) >= 2)
        for pos in range(x, y):
            ch, sc = new_text[pos], script(new_text[pos])
            # Retained chars in the affected word must also be legal context;
            # unchanged words elsewhere are deliberately never inspected.
            is_added = a <= pos < b
            if not is_added:
                continue
            authorized_here = any(left <= pos < right for left, right in authorized)
            allowed = baseline | (old_scripts if micro else set())
            if _unsafe(ch):
                reasons.add(UNSAFE_CHARACTER)
                offending.add(ord(ch))
                continue
            if ch == "·":
                if not (0 < pos < len(new_text) - 1 and script(new_text[pos - 1]) == "Hani"
                        and script(new_text[pos + 1]) == "Hani"):
                    reasons.add(INVALID_MIDDLE_DOT)
                    offending.add(ord(ch))
                continue
            if sc == "Zinh":
                base = pos - 1
                while base >= 0 and unicodedata.category(new_text[base])[0] == "M":
                    base -= 1
                base_sc = script(new_text[base]) if base >= 0 else "Zzzz"
                scx = script_extensions(ch)
                if (base_sc not in allowed and not authorized_here) or base_sc in {"Zyyy", "Zinh", "Zzzz"} or (
                        scx != frozenset({"Zinh"}) and base_sc not in scx):
                    reasons.add(INVALID_COMBINING_CONTEXT)
                    offending.add(ord(ch))
            elif sc == "Zyyy":
                scx = script_extensions(ch)
                if ch == "ー" or (unicodedata.category(ch)[0] in "LM" and scx != frozenset({"Zyyy"})):
                    neighbor = script(new_text[pos - 1]) if pos else "Zzzz"
                    if not (neighbor in scx and (neighbor in allowed or authorized_here)):
                        reasons.add(UNSUPPORTED_SCRIPT)
                        offending.add(ord(ch))
                elif unicodedata.category(ch)[0] not in "PNZS":
                    reasons.add(UNSAFE_CHARACTER)
                    offending.add(ord(ch))
            elif sc == "Zzzz" or (sc not in allowed and not authorized_here):
                reasons.add(UNSUPPORTED_SCRIPT)
                offending.add(ord(ch))
    return ScriptCheckResult(not reasons, tuple(sorted(reasons)), tuple(sorted(offending)), tuple(checked))
