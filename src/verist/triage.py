"""Deterministic anomaly triage and scope-locked bilingual task disclosure."""

import json
import re
import hashlib
from difflib import SequenceMatcher
from collections.abc import Sequence

from .config import canonical_json
from .guards import _scan_quote_stream, _unsafe
from .unicode_scripts import script
from .glossary import _shifted_overlap, match_authorized_glossary
from .patch import _quote_errors, _authorized_windows, _profiles, _terms


KINDS = {"suspected_omission", "alignment_drift", "surface_anomaly", "fact_conflict"}


def _has_unclosed_en_quote(text):
    return text.count('"') % 2 == 1 or text.count('“') > text.count('”')


def _starts_en_quote(text):
    return text.lstrip().startswith(('"', '“'))


def _triage_quote_errors(raw_text, next_text, en_text="", next_en_text=""):
    errors = _quote_errors(raw_text)
    continuation = not any(c in en_text for c in '\"“”') or _has_unclosed_en_quote(en_text)
    if errors == 1 and continuation:
        for opener, closer in (("「", "」"), ("“", "”")):
            if next_text.lstrip().startswith(opener) and _quote_errors(raw_text + closer) == 0:
                return 0
    if errors == 2 and continuation:
        for opener, closer in (("「『", "』」"), ("“‘", "’”")):
            if next_text.lstrip().startswith(opener[0]) and _quote_errors(raw_text + closer) == 0:
                return 0
    if errors in (1, 2) and _has_unclosed_en_quote(en_text) and _starts_en_quote(next_en_text):
        return 0
    return errors


# Candidate retrieval is deliberately finite and conservative; none of these
# lexical witnesses establishes translation correctness or a confirmed defect.
NON_NARRATIVE = {"glossary_list", "toc_index", "frontmatter_meta", "heading", "footnote", "caption"}
_PREDICATES = {
    "open": ("打开", "打開", "推开", "推開"), "close": ("关闭", "關閉", "关上", "關上"),
    "carry": ("搬", "携带", "攜帶", "拿"), "push": ("推",), "hit": ("打", "击", "擊"),
    "attack": ("攻击", "攻擊"), "follow": ("跟随", "跟隨"), "enter": ("走进", "走進", "进入", "進入"),
    "steal": ("偷",), "break": ("打破", "打碎"), "drop": ("放下", "掉落"),
    "wait": ("等",), "watch": ("看", "望"), "hear": ("听", "聽"), "leave": ("离开", "離開"),
}
_FORMS = {"opened":"open", "closed":"close", "carried":"carry", "pushed":"push", "hit":"hit",
          "attacked":"attack", "followed":"follow", "entered":"enter", "stole":"steal",
          "broke":"break", "dropped":"drop", "waited":"wait", "watched":"watch", "heard":"hear", "left":"leave"}
_UNITS = {"boxes": ("箱子", "箱"), "coins": ("硬币", "硬幣"), "guards": ("守卫", "守衛"), "steps": ("步",)}
_EXCLUDE = re.compile(r"not uncommon|not unlikely|not impossible|\b(?:if|unless|about|roughly|approximately)\b|[?？]|不得不|无不|無不|难道|難道|如果|除非|屡见不鲜|屢見不鮮|大约|大約|左右|几十|幾十", re.I)


def split_virtual_clauses(text, *, lang="en") -> list[dict]:
    """Exact code-point slices; virtual boundaries never change EPUB paragraphs."""
    if lang not in {"en", "zh"}:
        raise ValueError("ERR_CLAUSE_LANGUAGE")
    pattern = r"[。！？；，]+[」』”’]?" if lang == "zh" else r"(?<!\d)[.!?;]+[\"”’]?(?=\s|$)|,(?=\s+(?:and|but|then)\b)"
    result, start = [], 0
    for end in [m.end() for m in re.finditer(pattern, text, re.I)] + [len(text)]:
        a, b = start, end
        while a < b and text[a].isspace(): a += 1
        while b > a and text[b-1].isspace(): b -= 1
        if a < b:
            result.append(dict(start=a, end=b, text=text[a:b]))
        start = end
    return result


def _number(text):
    if text.isdecimal(): return int(text)
    digits = dict(zip("零一二三四五六七八九", range(10)))
    digits.update({"两":2, "兩":2})
    total, current = 0, 0
    for ch in text:
        if ch in digits: current = digits[ch]
        elif ch in "十百千":
            total += (current or 1) * {"十":10,"百":100,"千":1000}[ch]; current = 0
        else: return None
    return total + current


def fact_slot_conflicts(en_text, zh_text, *, terms, narrative_positive, confidence, relation, neighbors=()):
    """Whitelist-only independent entity/predicate anchors, never absence-of-negation."""
    if not narrative_positive or confidence != "high" or relation != "1:1" or _EXCLUDE.search(en_text + zh_text):
        return []
    entities = [(t["en_term"], t["preferred_zh"]) for t in terms if t.get("en_count", 0) >= 3 or t.get("source") == "inline_bilingual"]
    bound = [(en, zh) for en, zh in entities if re.search(r"(?<!\w)"+re.escape(en)+r"(?!\w)", en_text, re.I) and zh in zh_text]
    if len(bound) not in (1, 2): return []
    e = en_text.strip().strip('"“”‘’ .!'); z = zh_text.strip().strip('「」『』“”‘’。！')
    result = []
    if len(bound) == 1:
        en, zh = bound[0]
        # The entity, predicate, and object identify the correspondence independently of polarity.
        ep = re.fullmatch(re.escape(en)+r" (did not|didn't|never|cannot|couldn't|was not|wasn't)? ?(open|opened|close|closed) the (gate|door|window)", e, re.I)
        if ep:
            verb = _FORMS.get(ep[2].lower(), ep[2].lower())
            obj = "(?:大?门|大?門)" if ep[3].lower() in {"gate","door"} else "(?:窗|窗户|窗戶)"
            action = "(?:"+"|".join(_PREDICATES[verb])+")"
            affirmative = re.fullmatch(re.escape(zh)+action+"了"+obj, z)
            negative = re.fullmatch(re.escape(zh)+r"(?:没有|沒有|未曾|不曾|未能|不能|没|沒|未|不)"+action+obj, z)
            if (ep[1] and affirmative) or (not ep[1] and negative): result.append("polarity_reversal")
        # Numbers alone never locate a match. Require a bound entity, carry
        # predicate, canonical unit and comparator, with exactly one quantity.
        em = re.fullmatch(re.escape(en)+r" carried (at least |at most )?(\d+) (boxes|coins|guards|steps)", e, re.I)
        zm = re.fullmatch(re.escape(zh)+r"(?:搬了|拿了|携带了|攜帶了)(至少|至多)?([0-9零一二三四五六七八九十百千两兩]+)(?:个|個|枚|名)?(箱子|箱|硬币|硬幣|守卫|守衛|步)", z)
        if em and zm and zm[3] in _UNITS[em[3].lower()]:
            ec = {None:"eq", "at least ":"ge", "at most ":"le"}[em[1].lower() if em[1] else None]
            zc = {None:"eq", "至少":"ge", "至多":"le"}[zm[1]]
            value = _number(zm[2])
            other = any(zh in n and any(unit in n for unit in _UNITS[em[3].lower()]) and
                        any(_number(v) == int(em[2]) for v in re.findall(r"[0-9零一二三四五六七八九十百千两兩]+", n)) for n in neighbors)
            if ec == zc and value is not None and int(em[2]) != value and not other: result.append("numeric_typo")
    if len(bound) == 2:
        (ea, za), (eb, zb) = bound
        for verb, forms in (("push",("pushed","推了","推倒了")), ("hit",("hit","打了","击打了")),
                            ("attack",("attacked","攻击了","攻擊了")), ("follow",("followed","跟随了","跟隨了"))):
            def english_actor(a,b):
                return bool(re.fullmatch(re.escape(a)+" "+forms[0]+" "+re.escape(b), e, re.I) or
                            re.fullmatch(re.escape(b)+" was "+forms[0]+" by "+re.escape(a), e, re.I))
            def chinese_actor(a,b):
                return any(z == a+v+b or z == a+"把"+b+v or z == b+"被"+a+v for v in forms[1:])
            if (english_actor(ea,eb) and chinese_actor(zb,za)) or (english_actor(eb,ea) and chinese_actor(za,zb)):
                result.append("entity_role_swap")
    return result


def _surface_findings(text, baseline, terms, en_text, *, region_role=None,
                      min_occurrences=3, min_consensus_ratio=0.60, diagnostics=None):
    found = []
    if any(_unsafe(c) and c not in "\r\n\t" for c in text): found.append("unsafe_characters")
    for m in re.finditer(r"[^\s，。！？；：、]+", text):
        token=m.group()
        cy = [c for c in token if script(c)=="Cyrl"]
        if cy and ((len(cy)==1 and any(script(c)=="Hani" for c in token)) or any(script(c)=="Latn" for c in token)):
            found.append("foreign_script_contamination"); break
    phrase = {"zh-Hant":r"頭發(?=花白|烏黑|凌亂|柔軟|很長|很短)|(?:房間|箱子|盒子|口袋)里面|里面(?:裝著|放著)",
              "zh-Hans":r"頭髮(?=花白|烏黑|凌亂|柔軟)|(?:房间|箱子|盒子|口袋)裡面"}.get(baseline, r"(?!)")
    if re.search(phrase,text): found.append("script_phrase")
    duplicate_text=text
    for idiom in ("的的确确","的的確確","是是非非","不了了之","了了分明"):
        duplicate_text=duplicate_text.replace(idiom,"")
    if re.search(r"的的|了了|是是|我们我们|我們我們|他们他们|他們他們", duplicate_text): found.append("adjacent_duplicate")
    if region_role in NON_NARRATIVE:
        return tuple(found)
    minimum = max(3, min_occurrences)
    for t in terms:
        if t.get("en_count", 0) < minimum: continue
        if t.get("consensus_ratio", 0.0) < min_consensus_ratio:
            if diagnostics is not None:
                diagnostics["glossary_low_consensus"] = diagnostics.get("glossary_low_consensus", 0) + 1
            continue
        pref = t["preferred_zh"]
        if pref in text:
            if diagnostics is not None:
                diagnostics["glossary_preferred_present"] = diagnostics.get("glossary_preferred_present", 0) + 1
            continue
        if en_text and not re.search(r"(?<!\w)" + re.escape(t["en_term"]) + r"(?!\w)", en_text, re.I): continue
        for v in t.get("variants", ()):
            if len(v) < 2 or v == pref or v in pref or pref in v or v not in text: continue
            if _shifted_overlap(v, pref):
                if diagnostics is not None:
                    diagnostics["glossary_shifted_overlap"] = diagnostics.get("glossary_shifted_overlap", 0) + 1
                continue
            if SequenceMatcher(None, v, pref).ratio() >= 0.60:
                found.append("glossary_variant")
                break
    return tuple(dict.fromkeys(found))


def _authorized_en_nodes(store,run_id,alignments):
    ids=sorted({nid for a in alignments for nid in a["en_node_ids"]})
    result={}
    for start in range(0,len(ids),500):
        batch=ids[start:start+500]
        rows=store._db.execute("SELECT * FROM en_nodes WHERE run_id=? AND en_node_id IN ("+
                               ",".join("?" for _ in batch)+")",(run_id,*batch))
        result.update((r["en_node_id"],dict(r)) for r in rows)
    return result


def run_triage(store, run_id) -> dict:
    run, cfg = store.get_run(run_id), store.get_config(run_id)
    if run["pause_state"]: raise ValueError("ERR_RUN_PAUSED")
    diagnostics = dict(
        rule_version="triage-v1.2", quote_recovered_mismatch=0, quote_largest_component_nodes=0,
        glossary_low_consensus=0, glossary_preferred_present=0, glossary_shifted_overlap=0,
        glossary_low_precision=0, omission_neighbor_carry=0, omission_weak_predicate_only=0,
        vector_unavailable=0, non_narrative_drift=0, suspected_mismatch_regions=0,
        isolated_mismatch_regions=0,
    )
    alignments = store.list_alignments_internal(run_id)
    if not alignments and run["en_source_path"] is not None: raise ValueError("ERR_NOT_ALIGNED")
    windows = _authorized_windows(store,run_id)
    zh_map = {n["node_id"]:{**store.get_node(run_id,n["node_id"]),"raw_text":n["raw_text"]} for w,_,_ in windows for n in w}
    authorized = set(zh_map)
    profiles, terms = _profiles(store,run_id), _terms(store,run_id)
    previous, following = _scope_anchors(alignments)
    visible = [a for a in alignments if _visible(a["zh_node_ids"],a,authorized,previous,following)]
    en_map = _authorized_en_nodes(store,run_id,visible)
    associated = {nid:a for a in visible for nid in a["zh_node_ids"]}
    alignment_index={nid:i for i,a in enumerate(alignments) for nid in a["zh_node_ids"]}
    items=[]
    def add(a, kind, subkind, metrics=None, zh_ids=None, en_ids=None):
        ids = a["zh_node_ids"] if zh_ids is None else zh_ids
        ens = a["en_node_ids"] if en_ids is None else en_ids
        key = canonical_json([kind,subkind,ids,ens])
        items.append(dict(task_id="task_"+hashlib.sha256(key.encode()).hexdigest()[:20], align_id=a["align_id"],
            kind=kind, severity="high" if kind in {"suspected_omission","fact_conflict"} else "medium",
            zh_node_ids=ids,en_node_ids=ens,metrics={"subkind":subkind,**(metrics or {})}))
    glossary = cfg.get("glossary", {})
    for nid,n in zh_map.items():
        a=associated.get(nid,dict(align_id="zh_only:"+nid,zh_node_ids=[nid],en_node_ids=[]))
        for subkind in _surface_findings(
                n["raw_text"], run["style_baseline"].get("script"), terms,
                " ".join(en_map[e]["raw_text"] for e in a["en_node_ids"]),
                region_role=profiles.get(nid, {}).get("region_role"),
                min_occurrences=glossary.get("min_occurrences", 3),
                min_consensus_ratio=glossary.get("min_consensus_ratio", 0.60),
                diagnostics=diagnostics):
            add(a,"surface_anomaly",subkind,zh_ids=[nid])
    for window, entry, gap in windows:
        analyses=_scan_quote_stream(window,entry_state=entry,has_following_scope_gap=gap,
                                    diagnostics=diagnostics)
        components={}
        for n,analysis in zip(window,analyses):
            if analysis.component_id: components.setdefault(analysis.component_id,[]).append((n,analysis))
        for cid,members in components.items():
            diagnostics["quote_largest_component_nodes"] = max(
                diagnostics["quote_largest_component_nodes"], len(members))
            bad=sum(x.unmatched_count for _,x in members)
            unknown=any(x.depends_on_unknown for _,x in members)
            if not bad and not unknown: continue
            ids=[n["node_id"] for n,_ in members]
            a=associated.get(ids[0],dict(align_id="zh_only:"+ids[0],zh_node_ids=ids,en_node_ids=[]))
            ens=list(dict.fromkeys(e for nid in ids for e in associated.get(nid,{}).get("en_node_ids",[])))
            add(a,"surface_anomaly","quote_structure",dict(quote_component_id=ids[0]+":"+cid,
                depends_on_unknown=unknown,quote_errors=bad),zh_ids=ids,en_ids=ens)
        # Use the full authorized component, as for ordinary quote tasks: Stage C
        # must read every continuation, including components longer than context ±2.
        emitted = {item["metrics"].get("quote_component_id") for item in items}
        for idx in range(len(window)-1):
            cur,nxt=analyses[idx:idx+2]
            ai,aj=alignment_index.get(cur.node_id),alignment_index.get(nxt.node_id)
            if (ai is None or aj is None or ai==aj or not _quote_errors(window[idx]["raw_text"])
                    or not cur.exit_state.stack or not nxt.continued
                    or cur.depends_on_unknown or nxt.depends_on_unknown): continue
            a=alignments[ai]
            if any(e not in en_map for e in a["en_node_ids"]): continue
            en_text=" ".join(en_map[e]["raw_text"] for e in a["en_node_ids"])
            if not any(q in en_text for q in '\"“”') or _has_unclosed_en_quote(en_text): continue
            members=components[cur.component_id]
            ids=[n["node_id"] for n,_ in members]
            cid=ids[0]+":"+cur.component_id
            if cid in emitted: continue
            ens=list(dict.fromkeys(e for nid in ids for e in associated.get(nid,{}).get("en_node_ids",[])))
            add(a,"surface_anomaly","quote_structure",dict(quote_component_id=cid,
                continuation_mismatch=True,depends_on_unknown=False,quote_errors=_quote_errors(window[idx]["raw_text"])),
                zh_ids=ids,en_ids=ens)
            emitted.add(cid)
    for a in visible:
        ids=a["zh_node_ids"]
        anchors=ids or ((previous[a["align_id"]] or [])[-1:]+(following[a["align_id"]] or [])[:1])
        if not anchors: continue
        narrative=all(profiles.get(nid,{}).get("narrative_positive",0) for nid in anchors)
        non_narrative=any(profiles.get(nid,{}).get("region_role") in NON_NARRATIVE for nid in anchors)
        en_text=" ".join(en_map[e]["raw_text"] for e in a["en_node_ids"])
        zh_text="".join(zh_map[nid]["raw_text"] for nid in ids)
        neighbors=[]
        for window,_,_ in windows:
            positions=[i for i,n in enumerate(window) if n["node_id"] in anchors]
            if positions:
                neighbors=[n["raw_text"] for n in window[max(0,min(positions)-2):max(positions)+3] if n["node_id"] not in ids]
                break
        unmatched=[]
        zclauses=[c["text"] for txt in [zh_text,*neighbors] for c in split_virtual_clauses(txt,lang="zh")]
        clauses_by_predicate={p:[] for p in _PREDICATES}
        for eid in a["en_node_ids"]:
            for clause in split_virtual_clauses(en_map[eid]["raw_text"]):
                words=re.findall(r"[A-Za-z]+",clause["text"])
                if len(words)<6 or not re.search(r"[.!?][\"”’]?$",clause["text"]): continue
                span=dict(node_id=eid,start=clause["start"],end=clause["end"])
                if a["relation"]=="1:0": unmatched.append(span)
                for p in {_FORMS.get(w.lower(),w.lower()) for w in words} & set(_PREDICATES):
                    clauses_by_predicate[p].append(span)
        for p,spans in clauses_by_predicate.items():
            # One Chinese clause supplies at most one event, even with synonyms.
            zh_count=sum(any(v in z for v in _PREDICATES[p]) for z in zclauses)
            if len(spans)>=2 and zh_count<len(spans):
                for span in spans:
                    if span not in unmatched: unmatched.append(span)
        en_chars=sum(en_map[e]["char_count"] for e in a["en_node_ids"])
        low_length=(a["relation"] in {"1:1","1:2","2:1"} and en_chars>=200 and len(zh_text)/en_chars<0.14)
        if not non_narrative and ((a["relation"]=="1:0" and en_chars>=cfg["align"].get("max_omission_anchor_chars",40)) or unmatched or low_length):
            add(a,"suspected_omission","virtual_clause_omission",dict(unmatched_en_clause_spans=unmatched,score=a["score"]))
        elif not non_narrative and a["confidence"]=="low" and a["relation"] in {"1:1","1:2","2:1"}:
            add(a,"alignment_drift","low_alignment_score",dict(score=a["score"]))
        elif non_narrative and a["confidence"]=="low" and a["relation"] in {"1:1","1:2","2:1"}:
            diagnostics["non_narrative_drift"] += 1
        zfacts=split_virtual_clauses(zh_text,lang="zh")
        for ec in split_virtual_clauses(en_text):
            matches={}
            for index,zc in enumerate(zfacts):
                for subkind in fact_slot_conflicts(ec["text"],zc["text"],terms=terms,narrative_positive=narrative,
                        confidence=a["confidence"],relation=a["relation"],
                        neighbors=[*neighbors,*(c["text"] for j,c in enumerate(zfacts) if j!=index)]):
                    matches.setdefault(subkind,[]).append(index)
            for subkind,indices in matches.items():
                if len(indices)==1: add(a,"fact_conflict",subkind)
    items=list({item["task_id"]:item for item in items}.values())
    store.save_triage_items(run_id,items)
    return {**store.get_triage_summary(run_id),"bilingual_checked":bool(alignments),
            "diagnostics":diagnostics}


def _scope_anchors(alignments):
    """Nearest nonempty Chinese alignments on either side, in linear time."""
    previous, following = {}, {}
    nodes = None
    for a in alignments:
        previous[a["align_id"]] = nodes
        if a["zh_node_ids"]:
            nodes = a["zh_node_ids"]
    nodes = None
    for a in reversed(alignments):
        following[a["align_id"]] = nodes
        if a["zh_node_ids"]:
            nodes = a["zh_node_ids"]
    return previous, following


def _visible(zh_ids, alignment, authorized, previous, following):
    if zh_ids:
        return all(nid in authorized for nid in zh_ids)
    if alignment["relation"] != "1:0":
        return False
    before, after = previous[alignment["align_id"]], following[alignment["align_id"]]
    return bool(before and before[-1] in authorized
                and (after is None or after[0] in authorized))


def allowed_task_kinds(kind=None, kinds=None):
    if kind is not None and kinds is not None:
        raise ValueError("ERR_TRIAGE_KIND")
    if kind is not None and (not isinstance(kind, str) or kind not in KINDS):
        raise ValueError("ERR_TRIAGE_KIND")
    if kinds is not None and (not isinstance(kinds, Sequence)
            or isinstance(kinds, (str, bytes)) or not kinds
            or any(not isinstance(k, str) or k not in KINDS for k in kinds)):
        raise ValueError("ERR_TRIAGE_KIND")
    return {kind} if kind is not None else set(kinds) if kinds is not None else set(KINDS)


def scoped_triage_items(store, run_id):
    """Return visible triage rows and hidden counts by kind, without text payloads."""
    authorized = store.list_authorized_node_ids(run_id)
    alignments = store.list_alignments_internal(run_id)
    by_id = {a["align_id"]: a for a in alignments}
    previous, following = _scope_anchors(alignments)
    allowed_en={nid for a in alignments if _visible(a["zh_node_ids"],a,authorized,previous,following) for nid in a["en_node_ids"]}
    visible, hidden = [], {}
    rows = store._db.execute(
        "SELECT * FROM triage_items WHERE run_id=? ORDER BY task_id", (run_id,)).fetchall()
    for row in rows:
        a = by_id.get(row["align_id"], dict(align_id=row["align_id"], relation="zh_only",
                zh_node_ids=json.loads(row["zh_node_ids_json"]),en_node_ids=[]))
        if (set(json.loads(row["en_node_ids_json"]))<=allowed_en and _visible(json.loads(row["zh_node_ids_json"]), a, authorized, previous, following)
                and _visible(a["zh_node_ids"], a, authorized, previous, following)):
            visible.append(row)
        else:
            hidden[row["kind"]] = hidden.get(row["kind"], 0) + 1
    return visible, hidden


def export_tasks(store, run_id, *, kind=None, kinds=None, limit=50, context_window=None,
                 unreviewed_only=False) -> dict:
    cfg=store.get_config(run_id)
    context_window=cfg["review"]["context_window"] if context_window is None else context_window
    allowed=allowed_task_kinds(kind,kinds)
    if type(limit) is not int or limit<0: raise ValueError("ERR_TASK_LIMIT")
    if type(context_window) is not int or context_window<0: raise ValueError("ERR_CONTEXT_WINDOW")
    authorized=store.list_authorized_node_ids(run_id)
    metadata=[dict(r) for r in store._db.execute("SELECT node_id,spine_index,role FROM nodes WHERE run_id=? ORDER BY spine_index,block_seq",(run_id,))]
    positions={n["node_id"]:i for i,n in enumerate(metadata)}
    # Read only authorized text, including for region fallback and neighbors.
    zh={n["node_id"]:{**store.get_node(run_id,n["node_id"]),"raw_text":store.read_text(run_id,n["node_id"])} for n in metadata if n["node_id"] in authorized}
    alignments=store.list_alignments_internal(run_id)
    by_id={a["align_id"]:a for a in alignments}
    previous,following=_scope_anchors(alignments)
    visible_a=[a for a in alignments if _visible(a["zh_node_ids"],a,authorized,previous,following)]
    en=_authorized_en_nodes(store,run_id,visible_a)
    by_node={nid:a for a in visible_a for nid in a["zh_node_ids"]}
    profiles=_profiles(store,run_id)
    rows,hidden=scoped_triage_items(store,run_id)
    done={r["task_id"] for r in store.list_review_records_internal(run_id)} if unreviewed_only else set()
    rows=[r for r in rows if r["kind"] in allowed and r["task_id"] not in done]
    def chinese(ids):
        return [{k:zh[nid][k] for k in ("node_id","role","edit_safety","text_sha256","raw_text")} for nid in ids]
    def english(ids):
        return [{k:en[nid][k] for k in ("en_node_id","role","text_sha256","raw_text")} for nid in ids]
    tasks=[]
    for row in rows[:limit]:
        a=by_id.get(row["align_id"],dict(relation="zh_only",score=0,zh_node_ids=[],en_node_ids=[]))
        ids=json.loads(row["zh_node_ids_json"]); ens=json.loads(row["en_node_ids_json"])
        anchor=ids[0] if ids else previous[row["align_id"]][-1]
        writable=ids or [anchor]
        lo=min(positions[nid] for nid in writable); hi=max(positions[nid] for nid in writable)
        before,after=[],[]
        flags=dict(scope_gap_before=False,scope_gap_after=False,chapter_boundary_before=False,
                   chapter_boundary_after=False,bilingual_available=bool(ens),window_budget_truncated=False)
        used=sum(len(zh[nid]["raw_text"]) for nid in writable)+sum(len(en[nid]["raw_text"]) for nid in ens)
        for direction,start,dest,label in ((-1,lo,before,"before"),(1,hi,after,"after")):
            count=0
            for index in range(start+direction,len(metadata) if direction>0 else -1,direction):
                n=metadata[index]
                chapter=n["spine_index"]!=metadata[start]["spine_index"] or n["role"]=="heading"
                scope=n["node_id"] not in authorized
                if chapter: flags["chapter_boundary_"+label]=True
                if scope: flags["scope_gap_"+label]=True
                if chapter or scope: break
                if count>=context_window: break
                if not zh[n["node_id"]]["raw_text"].strip(): continue
                other=by_node.get(n["node_id"])
                zids=[n["node_id"]]
                eids=other["en_node_ids"] if other else []
                cost=sum(len(zh[nid]["raw_text"]) for nid in zids)+sum(len(en[nid]["raw_text"]) for nid in eids)
                if used+cost>cfg["review"]["max_window_chars"]:
                    flags["window_budget_truncated"]=True; break
                used+=cost;count+=1
                dest.append(dict(align_id=other["align_id"] if other else "zh_only:"+n["node_id"],
                    relation=other["relation"] if other else "zh_only",score=other["score"] if other else 0,
                    zh_nodes=chinese(zids),en_nodes=english(eids)))
        before.reverse()
        read=list(dict.fromkeys([nid for c in before for nid in [n["node_id"] for n in c["zh_nodes"]]]+writable+
                               [n["node_id"] for c in after for n in c["zh_nodes"]]))
        read_en=list(dict.fromkeys(ens+[n["en_node_id"] for c in before+after for n in c["en_nodes"]]))
        if used>cfg["review"]["max_window_chars"]: flags["window_budget_truncated"]=True
        matched=match_authorized_glossary(store,run_id,[en[nid]["raw_text"] for nid in ens],authorized=authorized)
        text_window="".join(zh[nid]["raw_text"] for nid in read)
        selected={t["en_term"] for t in matched}
        for term in _terms(store,run_id):
            if term["en_term"] not in selected and any(v and v in text_window for v in
                    [term["preferred_zh"],*term.get("variants",())]):
                matched.append({k:term[k] for k in ("en_term","preferred_zh","consensus_ratio","source")})
        tasks.append(dict(task_id=row["task_id"],align_id=row["align_id"],kind=row["kind"],severity=row["severity"],
            relation=a["relation"],score=a["score"],metrics=json.loads(row["metrics_json"]),
            anchor_zh_node_id=anchor,anchor_old_text_sha256=zh[anchor]["text_sha256"],anchor_edit_safety=zh[anchor]["edit_safety"],
            anchor_zh_node=chinese([anchor])[0],
            zh_nodes=chinese(ids),en_nodes=english(ens),context_before=before,context_after=after,
            writable_node_ids=writable,read_node_ids=read+["en:"+nid for nid in read_en],boundary_flags=flags,
            region_roles={nid:{k:profiles.get(nid,{}).get(k) for k in ("region_role","narrative_positive")} for nid in read},
            matched_glossary=matched))
    return dict(run_id=run_id,total_authorized_tasks=len(rows),returned_count=len(tasks),
                hidden_out_of_scope_count=sum(v for k,v in hidden.items() if k in allowed),tasks=tasks)
