"""Deterministic bilingual consensus mining and node-scoped terminology disclosure."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import json
import re


_WORD = r"[A-Z][A-Za-z]*(?:[-‐‑][A-Z][A-Za-z]*)*(?:['’]s)?"
_WORDS = re.compile(_WORD)
_EN_STOP = set("""A An And Are As At Be Been Before But By Can Could Did Do Does For
    From Had Has Have He Her Here Hers Him His How I If In Into Is It Its Me My No
    Not Of On One Or Our She So Some That The Their Them Then There These They This
    Those To Too Two Up Us Was We Were What When Where Which While Who Why Will
    With Would You Your Yes Now After All Another Any Back Both Come Down Even
    First Go Just Know Like Look More Most Much Must Never Next Nothing Only Other
    Out Over Said Say See Shall Should Since Still Such Than Though Through Time
    Very Well Without Something Someone""".lower().split())
_HAN = r"[\u3400-\u9fff]"
_ZH_RUN = re.compile(_HAN + r"+(?:[·．‧]" + _HAN + r"+)*")
_ZH_STOP = set("这个 這個 一个 一個 因为 因為 但是 知道 时候 時候 他们 他們 她们 她們 "
               "自己 什么 什麼 没有 沒有 已经 已經 可以 不是 这样 這樣 那个 那個 现在 現在".split())
# Function words and speech boundaries cannot form the edge of a proper name.
_ZH_EDGE = set("的了著着是我你他她它們们這这那在有也就都而與与和或把被讓让向從从對对於于說说問问道很又還还會会能要將将地得嗎吗呢吧啊呀不")


def _key(term):
    term = re.sub(r"['’]s$", "", term.strip())
    # Conservative simple plural folding, including plural possessives.
    if len(term) > 4 and term.endswith("s") and not term.endswith(("ss", "us", "is")):
        term = term[:-1]
    return term.casefold()


def _english_terms(text):
    """Group adjacent capitalized words without absorbing sentence-start stopwords."""
    group, end = [], -1
    for match in _WORDS.finditer(text):
        word = match.group()
        if word.lower() in _EN_STOP or (match.start() and text[match.start() - 1].isalnum()):
            if group:
                yield " ".join(group)
            group, end = [], -1
            continue
        if group and (not text[end:match.start()].isspace()):
            yield " ".join(group)
            group = []
        group.append(word)
        end = match.end()
    if group:
        yield " ".join(group)


def _zh_candidates(text):
    result = set()
    for match in _ZH_RUN.finditer(text):
        run = match.group()
        for start, char in enumerate(run):
            if char in "·．‧":
                continue
            count = 0
            for end in range(start, min(len(run), start + 12)):
                if run[end] not in "·．‧":
                    count += 1
                if count > 6:
                    break
                if count >= 2 and run[end] not in "·．‧":
                    candidate = run[start:end + 1]
                    if (candidate[0] not in _ZH_EDGE and candidate[-1] not in _ZH_EDGE
                            and not any(stop in candidate for stop in _ZH_STOP)):
                        result.add(candidate)
    return result


def _inline_pairs(text):
    # Explicit dictionary entries; no book or author names are embedded here.
    pattern = re.compile(
        r"(?P<zh>《[^《》\n]{1,80}》|" + _HAN + r"+(?:[·．‧]" + _HAN + r"+)*)"
        r"(?:[（(]\s*(?P<bracket>" + _WORD + r"(?:\s+" + _WORD + r")*)\s*[）)]"
        r"|[ \t]+(?P<bare>" + _WORD + r"(?:[ \t]+" + _WORD + r")*))")
    for match in pattern.finditer(text):
        zh = match["zh"].strip("《》")
        # A whole Chinese sentence before a bracket is ambiguous, not an anchor.
        if (1 <= len(zh) <= 12
                and (match["zh"].startswith("《") or not any(c in _ZH_EDGE for c in zh))):
            yield match["bracket"] or match["bare"], zh


def _shifted_overlap(a, b):
    return (len(a) == len(b) and len(a) >= 3
            and (a[1:] == b[:-1] or a[:-1] == b[1:]))


def mine_glossary(store, run_id) -> dict:
    if store.get_run(run_id)["pause_state"] is not None:
        raise ValueError("ERR_RUN_PAUSED")
    alignments = store.list_alignments_internal(run_id)
    if not alignments:
        raise ValueError("ERR_NOT_ALIGNED")
    cfg = store.get_config(run_id).get("glossary", {})
    minimum, threshold = cfg.get("min_occurrences", 3), cfg.get("min_consensus_ratio", 0.60)
    zh_nodes = store._internal_list_zh_nodes(run_id)
    zh_map = {n["node_id"]: n for n in zh_nodes}
    en_map = {n["en_node_id"]: n for n in store._internal_list_en_nodes(run_id)}
    candidates = {n["node_id"]: _zh_candidates(n["raw_text"]) for n in zh_nodes}
    background = Counter(c for values in candidates.values() for c in values)
    samples, occurrences, forms = [], defaultdict(Counter), defaultdict(Counter)
    anchors, anchor_nodes = defaultdict(Counter), defaultdict(set)
    for a in alignments:
        if a["confidence"] != "high" or a["relation"] != "1:1":
            continue
        index = len(samples)
        samples.append(a["zh_node_ids"])
        for nid in a["en_node_ids"]:
            for term in _english_terms(en_map[nid]["raw_text"]):
                if len(term) >= 3:
                    key = _key(term)
                    occurrences[key][index] += 1
                    forms[key][re.sub(r"['’]s$", "", term)] += 1
    # Explicit bilingual entries are self-contained evidence independent of alignment scores.
    for node in zh_nodes:
        for term, translation in _inline_pairs(node["raw_text"]):
            if len(term) < 3:
                continue
            key = _key(term)
            forms[key][term] += 1
            anchors[key][translation] += 1
            anchor_nodes[key].add(node["node_id"])

    terms = []
    for key in sorted(forms):
        indices = occurrences[key]
        en_count = sum(indices.values())
        if en_count < minimum and not anchors[key]:
            continue
        support = defaultdict(set)
        for index in sorted(indices):
            for candidate in set().union(*(candidates[nid] for nid in samples[index])):
                support[candidate].add(index)
        evidence = {nid for index in indices for nid in samples[index]} | anchor_nodes[key]

        def coverage(seen):
            # Each English occurrence inherits its aligned passage's Chinese evidence.
            return sum(indices[index] for index in seen)

        def rank(candidate):
            count = coverage(support[candidate])
            # Background document frequency penalizes ordinary words used elsewhere.
            precision = len(support[candidate]) / max(background[candidate], len(support[candidate]), 1)
            return (count / max(en_count, 1) * precision, count, len(candidate), candidate)

        if anchors[key]:
            preferred = max(anchors[key], key=lambda c: (anchors[key][c], len(c), c))
            source = "inline_bilingual"
        else:
            # A low floor rejects incidental high-frequency names while allowing
            # rare aliases to share a translation with a more common name.
            eligible = [c for c in support if coverage(support[c]) / en_count >= threshold
                        and len(support[c]) / max(background[c], len(support[c]), 1) >= 0.05]
            if not eligible:
                continue
            # Prefer the maximal span with nearly the same coverage and precision.
            preferred = max(eligible, key=rank)
            preferred_precision = len(support[preferred]) / max(
                background[preferred], len(support[preferred]), 1)
            superstrings = [other for other in eligible
                            if preferred in other and len(other) > len(preferred)
                            and coverage(support[other]) >= 0.95 * coverage(support[preferred])
                            and len(support[other]) / max(background[other], len(support[other]), 1)
                            >= 0.90 * preferred_precision]
            if superstrings:
                preferred = max(superstrings, key=lambda other: (len(other), rank(other)))
            source = "majority_consensus"
        matching = set(support.get(preferred, set()))
        for index in indices:
            if any(preferred in zh_map[nid]["raw_text"] for nid in samples[index]):
                matching.add(index)
        # A standalone inline entry is itself a bilingual observation.
        count = coverage(matching)
        if not en_count:
            en_count = count = len(anchor_nodes[key])
        variants = set(anchors[key]) - {preferred}
        for candidate, seen in support.items():
            if (candidate not in preferred and preferred not in candidate
                    and abs(len(candidate) - len(preferred)) <= 1
                    and len(candidate) >= 2 and len(seen - matching) >= 1
                    and len(seen) / max(background[candidate], len(seen), 1) >= 0.20
                    and not _shifted_overlap(candidate, preferred)
                    and SequenceMatcher(None, candidate, preferred).ratio() >= 0.60):
                variants.add(candidate)
        # Remove truncated candidates with identical supporting passages.
        variants = sorted(v for v in variants if v in anchors[key] or not any(
            v != other and v in other and support.get(v) == support.get(other)
            for other in variants))
        en_term = max(forms[key], key=lambda t: (forms[key][t], -len(t), t))
        terms.append({"term_id": "term_" + hashlib.sha256(key.encode()).hexdigest()[:16],
                      "en_term": en_term, "preferred_zh": preferred, "en_count": en_count,
                      "zh_match_count": count, "consensus_ratio": count / en_count,
                      "source": source, "variants": variants,
                      "evidence_node_ids": [n["node_id"] for n in zh_nodes
                                            if n["node_id"] in evidence]})
    store.save_glossary_terms(run_id, terms)
    return store.get_glossary_summary(run_id)


def glossary_epoch(terms) -> str:
    """Stable content fingerprint, independent of order, counters, or timestamps."""
    rows = sorted((t["term_id"], t["en_term"], t["preferred_zh"], t["source"]) for t in terms)
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def list_glossary(store, run_id, *, limit=100, variants_only=False) -> dict:
    if type(limit) is not int or limit < 0:
        raise ValueError("ERR_GLOSSARY_LIMIT")
    authorized = store.list_authorized_node_ids(run_id)
    terms, hidden, visible = [], 0, 0
    for term in store.list_glossary_terms_internal(run_id):
        ids = [nid for nid in term["evidence_node_ids"] if nid in authorized]
        if not ids:
            hidden += 1
            continue
        if variants_only and not term["variants"]:
            continue
        visible += 1
        if len(terms) < limit:
            terms.append({**term, "evidence_node_ids": ids[:5]})
    return {"run_id": run_id, "total_authorized_terms": visible, "returned_count": len(terms),
            "hidden_out_of_scope_count": hidden, "terms": terms}


def match_authorized_glossary(store, run_id, en_texts, *, authorized=None, terms=None) -> list[dict]:
    if authorized is None:
        authorized = store.list_authorized_node_ids(run_id)
    if terms is None:
        terms = store.list_glossary_terms_internal(run_id)
    matched = []
    for term in terms:
        if not set(term["evidence_node_ids"]).intersection(authorized):
            continue
        stem = _key(term["en_term"])
        phrase = re.escape(stem).replace(r"\ ", r"\s+")
        pattern = re.compile(r"(?<![\w-])" + phrase + r"(?:s|['’]s|s['’])?(?![\w-])", re.I)
        if any(pattern.search(text) for text in en_texts):
            matched.append(term)
    matched.sort(key=lambda t: (-len(t["en_term"]), -t["en_count"], t["en_term"]))
    return [{k: t[k] for k in ("en_term", "preferred_zh", "consensus_ratio", "source")}
            for t in matched[:15]]
