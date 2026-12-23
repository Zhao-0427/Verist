"""Private bilingual alignment with bounded DP and spoiler-free diagnostics."""

from bisect import bisect_left
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .epub import extract_epub, file_sha256
from .runtime import LlamaServerEmbedder, PausedError, check_vram_or_pause, gpu_process_lock
from .security import ensure_within_root


def _is_effective_node(node):
    return not node["image_only"] and any(ch.isalnum() for ch in node["raw_text"])


def _normalize(vectors, count):
    vectors = np.asarray(vectors, dtype=np.float32)
    if (vectors.ndim != 2 or vectors.shape[0] != count or vectors.shape[1] == 0
            or not np.isfinite(vectors).all()):
        raise ValueError("ERR_EMBEDDINGS")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("ERR_EMBEDDINGS")
    return vectors / norms


def _embeddings(store, run_id, run, cfg, zh, en, embedder, free_vram_mb):
    root = ensure_within_root(store.root, store.root / "cache" / "embeddings")
    root.mkdir(parents=True, exist_ok=True)
    model_id = str(embedder.model_id) if embedder is not None else Path(
        cfg["align"]["embedding_model"]).name
    model_hash = hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:8]
    vectors, missing = {}, []
    for side, nodes in (("zh", zh), ("en", en)):
        key = f"{run[side + '_sha256'][:16]}_{model_hash}_{side}"
        matrix_path = ensure_within_root(store.root, root / (key + ".npy"))
        manifest_path = ensure_within_root(store.root, root / (key + ".json"))
        id_key = "node_id" if side == "zh" else "en_node_id"
        manifest = {"node_ids": [n[id_key] for n in nodes],
                    "text_sha256": [n["text_sha256"] for n in nodes]}
        try:
            if json.loads(manifest_path.read_text(encoding="utf-8")) == manifest:
                vectors[side] = _normalize(np.load(matrix_path, allow_pickle=False), len(nodes))
                continue
        except (OSError, ValueError, EOFError):
            pass
        missing.append((side, nodes, matrix_path, manifest_path, manifest))

    def fill(worker):
        for side, nodes, matrix_path, manifest_path, manifest in missing:
            matrix = _normalize(worker.embed([n["raw_text"] for n in nodes]), len(nodes))
            # Revalidate each destination immediately before writing.
            with ensure_within_root(store.root, matrix_path).open("wb") as stream:
                np.save(stream, matrix, allow_pickle=False)
            ensure_within_root(store.root, manifest_path).write_text(
                json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            vectors[side] = matrix

    if missing:
        if embedder is not None:
            fill(embedder)
        else:
            with gpu_process_lock(store.root):
                check_vram_or_pause(store, run_id, cfg["vram"]["aligner_estimated_vram_mb"],
                                    free_vram_mb=free_vram_mb)
                if not Path(cfg["tools"]["llama_server"]).is_file():
                    raise ValueError("ERR_TOOL_MISSING")
                if not Path(cfg["align"]["embedding_model"]).is_file():
                    raise ValueError("ERR_MODEL_MISSING")
                options = cfg["align"]
                with LlamaServerEmbedder(
                        cfg["tools"]["llama_server"], options["embedding_model"],
                        ctx_size=options["ctx_size"], batch_size=options["batch_size"],
                        startup_timeout_sec=options["startup_timeout_sec"]) as worker:
                    fill(worker)
    return vectors["zh"], vectors["en"]


def _anchors(zh, en):
    """Chunked, band-limited mutual top-1 pairs followed by strict LIS."""
    n, m = len(zh), len(en)
    best_j = np.full(n, -1, dtype=np.int64)
    best_i = np.full(m, -1, dtype=np.int64)
    best_scores = np.full(m, -np.inf, dtype=np.float32)
    zh_scores = np.full(n, -np.inf, dtype=np.float32)
    for start in range(0, n, 128):
        stop = min(start + 128, n)
        lo = max(0, math.ceil((start / n - 0.30) * m))
        hi = min(m, math.floor(((stop - 1) / n + 0.30) * m) + 1)
        if hi <= lo:
            continue
        # Bound both axes rather than allocating even a chunk-by-entire-book matrix.
        for left in range(lo, hi, 512):
            right = min(left + 512, hi)
            scores = zh[start:stop] @ en[left:right].T
            band = np.abs(np.arange(start, stop)[:, None] / n
                          - np.arange(left, right)[None, :] / m) <= 0.30
            scores[~band] = -np.inf
            cols = scores.argmax(axis=1)
            vals = scores[np.arange(stop - start), cols]
            update = vals > zh_scores[start:stop]
            best_j[start:stop][update] = left + cols[update]
            zh_scores[start:stop][update] = vals[update]
            rows = scores.argmax(axis=0)
            vals = scores[rows, np.arange(right - left)]
            update = vals > best_scores[left:right]
            best_i[left:right][update] = start + rows[update]
            best_scores[left:right][update] = vals[update]
    pairs = [(i, int(j)) for i, j in enumerate(best_j)
             if j >= 0 and best_i[j] == i and zh_scores[i] >= 0.72]
    tails, indices, parents = [], [], []
    for k, (_, j) in enumerate(pairs):
        pos = bisect_left(tails, j)
        parents.append(indices[pos - 1] if pos else -1)
        if pos == len(tails):
            tails.append(j)
            indices.append(k)
        else:
            tails[pos], indices[pos] = j, k
    chain = []
    k = indices[-1] if indices else -1
    while k >= 0:
        chain.append(pairs[k])
        k = parents[k]
    selected = []
    previous = (-1, -1)
    for pair in reversed(chain):
        if max(pair[0] - previous[0], pair[1] - previous[1]) >= 150:
            selected.append(pair)
            previous = pair
    return selected


def _combined(vectors):
    sums = vectors[:-1] + vectors[1:]
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    return sums / np.where(norms == 0, 1, norms)


def _segment(zh, en, zv, ev):
    """Return (zh start, en start, zh count, en count, similarity) tuples."""
    n, m = len(zh), len(en)
    similarities = {(1, 1): np.maximum(0, zv @ ev.T),
                    (1, 2): np.maximum(0, zv @ _combined(ev).T),
                    (2, 1): np.maximum(0, _combined(zv) @ ev.T)}
    zchars = np.array([x["char_count"] for x in zh], dtype=np.float64)
    echars = np.array([x["char_count"] for x in en], dtype=np.float64)
    costs = {}
    for (dz, de), sim in similarities.items():
        zc = zchars if dz == 1 else zchars[:-1] + zchars[1:]
        ec = echars if de == 1 else echars[:-1] + echars[1:]
        ratio = (ec[None, :] + 12) / (2.8 * (zc[:, None] + 4))
        penalty = 0.05 * np.minimum(2, np.abs(np.log(np.maximum(ratio, 1e-3))))
        costs[dz, de] = 1 - sim + penalty + (0.08 if dz != de else 0)
        if dz != de:
            singles = similarities[1, 1]
            s1 = singles[:, :-1] if de == 2 else singles[:-1, :]
            s2 = singles[:, 1:] if de == 2 else singles[1:, :]
            degradation = 1.5 * np.maximum(0, np.maximum(s1, s2) - sim)
            costs[dz, de] += degradation
            # Both halves must relate; an unrelated omission stays unmatched.
            costs[dz, de][np.minimum(s1, s2) < 0.25] = np.inf
    transitions = ((1, 1), (1, 2), (2, 1), (0, 1), (1, 0))
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    trace = np.zeros((n + 1, m + 1), dtype=np.uint8)
    dp[0, 0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == j == 0:
                continue
            best, move = math.inf, 0
            for code, (dz, de) in enumerate(transitions):
                if i < dz or j < de:
                    continue
                cost = costs[dz, de][i - dz, j - de] if dz and de else 0.62
                candidate = dp[i - dz, j - de] + cost
                if candidate < best:
                    best, move = candidate, code
            dp[i, j], trace[i, j] = best, move
    path = []
    i, j = n, m
    while i or j:
        dz, de = transitions[trace[i, j]]
        i, j = i - dz, j - de
        score = float(similarities[dz, de][i, j]) if dz and de else 0.0
        path.append((i, j, dz, de, score))
    return list(reversed(path))


def _align_sequences(zh_eff, en_eff, zh_vecs, en_vecs, cfg):
    zv, ev = _normalize(zh_vecs, len(zh_eff)), _normalize(en_vecs, len(en_eff))
    if zv.shape[1] != ev.shape[1]:
        raise ValueError("ERR_EMBEDDINGS")
    anchors = _anchors(zv, ev) if max(len(zv), len(ev)) > 300 else []
    output = []
    high, gray = cfg["align"]["high_confidence"], cfg["align"]["gray_confidence"]

    def append(i, j, dz, de, score, group):
        zh, en = zh_eff[i:i + dz], en_eff[j:j + de]
        relation = f"{de}:{dz}"  # EN:ZH, including unmatched nodes.
        seq = len(output)
        output.append({"align_id": f"al_{seq:06d}", "seq": seq, "relation": relation,
                       "zh_node_ids": [x["node_id"] for x in zh],
                       "en_node_ids": [x["en_node_id"] for x in en], "score": score,
                       "length_ratio": round(sum(x["char_count"] for x in zh)
                                             / max(sum(x["char_count"] for x in en), 1), 4),
                       "confidence": "high" if score >= high else "gray" if score >= gray else "low",
                       "anchor_group": group})

    zstart = estart = group = 0
    for zend, eend in anchors + [(len(zv), len(ev))]:
        zn, en = zend - zstart, eend - estart
        pieces = max(1, math.ceil(max(zn, en) / 450))
        for part in range(pieces):
            za, ea = zstart + zn * part // pieces, estart + en * part // pieces
            zb, eb = zstart + zn * (part + 1) // pieces, estart + en * (part + 1) // pieces
            for i, j, dz, de, score in _segment(
                    zh_eff[za:zb], en_eff[ea:eb], zv[za:zb], ev[ea:eb]):
                append(za + i, ea + j, dz, de, score, group)
            group += 1
        if zend < len(zv) and eend < len(ev):
            append(zend, eend, 1, 1, max(0.0, float(zv[zend] @ ev[eend])), group - 1)
        zstart, estart = zend + 1, eend + 1
    return output


def align_run(store, run_id, *, embedder=None, force_continue=False, free_vram_mb=None) -> dict:
    run, cfg = store.get_run(run_id), store.get_config(run_id)
    if run["pause_state"]:
        raise ValueError("ERR_RUN_PAUSED")
    if not run["en_source_path"] or not run["en_sha256"]:
        raise ValueError("ERR_EN_SOURCE_MISSING")
    if file_sha256(run["en_source_path"]) != run["en_sha256"]:
        raise ValueError("ERR_BOOK_HASH_MISMATCH")
    if not store.has_en_nodes(run_id):
        extraction = extract_epub(run["en_source_path"], tolerant=True)
        if extraction["book_sha256"] != run["en_sha256"]:
            raise ValueError("ERR_BOOK_HASH_MISMATCH")
        nodes = [{**n, "en_node_id": n["node_id"]} for n in extraction["nodes"]]
        store.save_en_nodes(run_id, nodes)
        if file_sha256(run["en_source_path"]) != run["en_sha256"]:
            raise ValueError("ERR_BOOK_HASH_MISMATCH")
    zh = [n for n in store._internal_list_zh_nodes(run_id)
          if _is_effective_node(n)]
    en = [n for n in store._internal_list_en_nodes(run_id)
          if _is_effective_node(n)]
    if not zh or not en:
        raise ValueError("ERR_EMPTY_EFFECTIVE_TEXT")
    zv, ev = _embeddings(store, run_id, run, cfg, zh, en, embedder, free_vram_mb)
    alignments = _align_sequences(zh, en, zv, ev, cfg)
    count = max(len(alignments), 1)
    unmatched = sum(a["relation"] in ("1:0", "0:1") for a in alignments) / count
    node_div = abs(len(zh) - len(en)) / max(len(zh), len(en), 1)
    match = sum(a["confidence"] in ("high", "gray") for a in alignments) / count
    ratio = sum(n["char_count"] for n in en) / max(sum(n["char_count"] for n in zh), 1)
    length_div = 0.0 if 1.5 <= ratio <= 4.5 else min(
        abs(ratio - 1.5) / 1.5, abs(ratio - 4.5) / 4.5)
    continued = store._db.execute(
        "SELECT 1 FROM pause_records WHERE run_id=? AND reason='PAUSED_EDITION_MISMATCH' "
        "AND action='continue_conservative' LIMIT 1", (run_id,)).fetchone() is not None
    checks = cfg["edition_check"]
    if not force_continue and not continued and (
            unmatched > checks["max_unmatched_chapter_ratio"]
            or node_div > checks.get("max_node_count_divergence_ratio", 0.30)
            or length_div > checks["max_length_divergence_ratio"]):
        store.save_alignments(run_id, alignments, set_status=None)
        state = store.pause(run_id, "PAUSED_EDITION_MISMATCH", {
            "zh_effective_nodes": len(zh), "en_effective_nodes": len(en),
            "match_ratio": round(match, 4), "unmatched_ratio": round(unmatched, 4),
            "length_divergence_ratio": round(length_div, 4)})
        raise PausedError("PAUSED_EDITION_MISMATCH", state)
    store.save_alignments(run_id, alignments, set_status="ALIGNED")
    return store.get_alignment_summary(run_id)
