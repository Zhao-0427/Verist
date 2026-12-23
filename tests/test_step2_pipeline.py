"""Core pipeline regressions; original public-domain prose, no GPU or network."""

import json
from pathlib import Path
import re
import unittest
import uuid
import zipfile

from lxml import etree
import numpy as np

from golden_epub import (IMAGE_PATH, NS, RESTORED, SECRET, SECRET_PATH,
                         SECRET_TITLE, SHARED_PATH, build_epub, xhtml)
from verist.align import _align_sequences, _is_effective_node, _segment, align_run
from verist.config import load_config
from verist.epub import export_epub, extract_epub, file_sha256, init_run_from_epub
from verist.patch import _quote_errors, import_patches
from verist.runtime import PausedError, check_vram_or_pause
from verist.store import Store
from verist.triage import (_has_unclosed_en_quote, _starts_en_quote, _triage_quote_errors,
                           export_tasks, run_triage)


class TopicEmbedder:
    """Orthogonal topics; cross-language cosine .95, unrelated cosine zero."""

    model_id = "synthetic-topic-v1"
    topics = [f"{story}{i:02d}" for story in "ABX" for i in range(40)]

    def __init__(self):
        self.calls = 0
        self.texts = []

    def embed(self, texts):
        self.calls += 1
        self.texts.extend(texts)
        vectors = np.zeros((len(texts), 2 * len(self.topics)), dtype=np.float32)
        for row, text in enumerate(texts):
            tags = re.findall(r"\[([ABX]\d{2})\]", text)
            assert tags, "Blank or untagged text reached the embedder"
            for tag in tags:
                col = self.topics.index(tag)
                vectors[row, col] = .95 if text.startswith("EN ") else 1
                if text.startswith("EN "):
                    vectors[row, col + len(self.topics)] = np.sqrt(1 - .95 ** 2)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def paragraph(tags, *, english=False, secret=False, anomaly=False):
    prefix = "EN " if english else ""
    prose = ("The quiet traveller watched the river beside the old garden and waited for dawn."
             if english else "這個旅人望著舊花園旁的河流，一直等待著黎明。")
    return prefix + "".join(f"[{tag}]" for tag in tags) + (
        SECRET + " " if secret else "") + prose + ("「" if anomaly else "")


def bilingual_book(path, *, english=False, mismatch=False):
    sections = []
    for story, count in (("A", 9), ("B", 8)):
        blocks = []
        for i in range(count):
            if not english and (i == (6 if story == "A" else 2) or (story == "A" and i == 4)):
                continue
            tags = [f"{story}{i:02d}"]
            if not english and story == "A" and i == 3:
                tags.append("A04")  # One Chinese paragraph translates two English paragraphs.
            text = paragraph(tags, english=english, secret=story == "B",
                             anomaly=not english and (story, i) in (("A", 8), ("B", 3)))
            if story == "B" and i == 0:
                text += " " + SECRET_TITLE
            tag = "h1" if i == 0 else "p"
            blocks.append(f'<{tag} id="{story}{i:02d}" class="block_2">{text}</{tag}>')
            if not english:
                # XML-safe spelling of Calibre/Word's &nbsp; spacer paragraph.
                blocks.append('<p class="block_2">&#160;</p>')
        sections.append(f'<section id="story-{story}">' + "".join(blocks) + '</section>')
    if mismatch:
        sections.extend(f'<p>{paragraph([f"X{i:02d}"], english=True, secret=True)}</p>'
                        for i in range(30))
    return build_epub(path, overrides={
        SHARED_PATH: xhtml("".join(sections)), IMAGE_PATH: xhtml(""), SECRET_PATH: xhtml(""),
    })


class AlignmentTransitionTests(unittest.TestCase):
    def test_english_quote_signals_ignore_apostrophes(self):
        for text in ('"Don\'t stop.', '“Don’t stop.', '“First. ” “Second.'):
            with self.subTest(text=text):
                self.assertTrue(_has_unclosed_en_quote(text))
        for text in ("Don't stop.", "Don’t stop.", '"Don\'t stop."', '“Don’t stop.”'):
            with self.subTest(text=text):
                self.assertFalse(_has_unclosed_en_quote(text))
        self.assertTrue(_starts_en_quote(' \t"Continue.'))
        self.assertTrue(_starts_en_quote('  “Continue.'))
        self.assertFalse(_starts_en_quote('Narration.'))

    def test_nested_and_english_assisted_quote_continuation(self):
        for first, second in (("「『第一段……", "「第二段。』」"),
                              ("“‘第一段……", "“第二段。’”")):
            with self.subTest(first=first):
                self.assertEqual(_triage_quote_errors(first, second), 0)
                self.assertEqual(_triage_quote_errors(first, "普通敘述。"), 2)
        for en, next_en in (('"First paragraph.', ' "Second paragraph."'),
                            ('“First paragraph.', ' “Second paragraph.”')):
            for first in ("「第一段……", "「『第一段……"):
                with self.subTest(en=en, first=first):
                    self.assertEqual(_triage_quote_errors(first, "接著說。", en, next_en), 0)
        self.assertGreater(_triage_quote_errors("「漏閉引號", "普通敘述。"), 0)
        self.assertGreater(_triage_quote_errors("「漏閉引號", "* * *"), 0)

    def test_relations_are_en_to_zh(self):
        pair = np.array([[1.0, 0.0]])
        halves = np.array([[0.6, 0.8], [0.6, -0.8]])
        unrelated = np.array([[0.95, np.sqrt(1 - 0.95 ** 2)], [0.0, 1.0]])
        cfg = {"align": {"high_confidence": 0.85, "gray_confidence": 0.6}}
        for zv, ev, expected in (
                (halves, pair, ["1:2"]), (pair, halves, ["2:1"]),
                (pair, unrelated, ["1:1", "1:0"]),
                (unrelated, pair, ["1:1", "0:1"])):
            with self.subTest(expected=expected):
                zh = [{"node_id": f"z{i}", "char_count": 30} for i in range(len(zv))]
                en = [{"en_node_id": f"e{i}", "char_count": 84} for i in range(len(ev))]
                alignments = _align_sequences(zh, en, zv, ev, cfg)
                self.assertEqual([a["relation"] for a in alignments], expected)
                for a in alignments:
                    en_count, zh_count = map(int, a["relation"].split(":"))
                    self.assertEqual(len(a["en_node_ids"]), en_count)
                    self.assertEqual(len(a["zh_node_ids"]), zh_count)

    def test_three_matching_pairs_do_not_zigzag(self):
        zv = np.tile([1.0, 0.0], (3, 1))
        ev = np.tile([0.84, np.sqrt(1 - 0.84 ** 2)], (3, 1))
        path = _segment([{"char_count": 30}] * 3, [{"char_count": 84}] * 3, zv, ev)
        self.assertEqual([(dz, de) for _, _, dz, de, _ in path], [(1, 1)] * 3)

    def test_effective_node_preserves_unicode_letters_and_digits(self):
        for text in ("Latin", "123", "漢字", "かな", "한글"):
            with self.subTest(text=text):
                self.assertTrue(_is_effective_node({"raw_text": text, "image_only": False}))
        self.assertFalse(_is_effective_node({"raw_text": "image caption", "image_only": True}))

    def test_merge_requires_two_related_halves_in_both_directions(self):
        pair = np.array([[1.0, 0.0]])
        cases = (
            ("unrelated", np.array([[0.95, np.sqrt(1 - 0.95 ** 2)], [0.0, 1.0]]),
             [(1, 1), (0, 1)]),
            ("related", np.array([[0.6, 0.8], [0.6, -0.8]]), [(1, 2)]),
        )
        for name, halves, expected in cases:
            for reverse in (False, True):
                with self.subTest(case=name, reverse=reverse):
                    zv, ev = (halves, pair) if reverse else (pair, halves)
                    zh = [{"char_count": 30} for _ in zv]
                    en = [{"char_count": 84} for _ in ev]
                    path = _segment(zh, en, zv, ev)
                    moves = [(dz, de) for _, _, dz, de, _ in path]
                    self.assertEqual(moves, [(de, dz) for dz, de in expected]
                                     if reverse else expected)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1] / ".runtime" / "tests" / (
            "pipeline-" + uuid.uuid4().hex)
        self.root.mkdir(parents=True)
        config_path = self.root / "verist.toml"
        config_path.write_text('[paths]\nworkspace_dir = "workspace"\n', encoding="utf-8")
        self.config = load_config(config_path)
        self.zh = bilingual_book(self.root / "zh.epub")
        self.en = bilingual_book(self.root / "en.epub", english=True)
        self.store = Store(self.config.workspace_dir)
        self.addCleanup(self.store.close)
        self.run_id = init_run_from_epub(self.store, self.config, self.zh, self.en)["run_id"]
        self.nodes = extract_epub(self.zh)["nodes"]
        self.by_tag = {tag: n for n in self.nodes
                       for tag in re.findall(r"\[([AB]\d{2})\]", n["raw_text"])}
        self.a_ids = {n["node_id"] for tag, n in self.by_tag.items() if tag.startswith("A")}

    def align_and_triage(self):
        align_run(self.store, self.run_id, embedder=TopicEmbedder())
        self.store.grant_scope(self.run_id, nodes=f"{min(self.a_ids)}..{max(self.a_ids)}")
        run_triage(self.store, self.run_id)
        return export_tasks(self.store, self.run_id, context_window=100)

    def test_english_unclosed_img_fallback_and_alignment(self):
        with zipfile.ZipFile(self.en) as archive:
            data = archive.read(SHARED_PATH).replace(b'<body>', b'<body><img src="dot.png">')
            expected = extract_epub(self.en)["nodes"]
        build_epub(self.en, overrides={SHARED_PATH: data, IMAGE_PATH: xhtml(""),
                                       SECRET_PATH: xhtml("")})
        original_hash = file_sha256(self.en)
        with self.assertRaisesRegex(ValueError, '^ERR_UNSAFE_OR_INVALID_XML$'):
            extract_epub(self.en)
        with self.assertRaisesRegex(ValueError, '^ERR_UNSAFE_OR_INVALID_XML$'):
            init_run_from_epub(self.store, self.config, self.en)
        actual = extract_epub(self.en, tolerant=True)["nodes"]
        self.assertEqual([n["raw_text"] for n in actual], [n["raw_text"] for n in expected])
        run_id = init_run_from_epub(self.store, self.config, self.zh, self.en)["run_id"]
        summary = align_run(self.store, run_id, embedder=TopicEmbedder())
        self.assertEqual(summary["status"], "ALIGNED")
        self.assertEqual(summary["by_relation"], {"1:1": 13, "2:1": 1, "1:0": 2})
        self.assertEqual(file_sha256(self.en), original_hash)

    def assert_no_hidden_prose(self, result):
        serialized = json.dumps(result, ensure_ascii=False)
        for token in ("SECRET", SECRET, SECRET_TITLE):
            self.assertNotIn(token, serialized)
        for node in self.nodes + self.store._internal_list_en_nodes(self.run_id):
            if "[B" in node["raw_text"] or "[X" in node["raw_text"]:
                self.assertNotIn(node["raw_text"], serialized)

    def omission_task(self, exported):
        tasks = [t for t in exported["tasks"] if t["kind"] == "suspected_omission"]
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["relation"], "1:0")
        self.assertEqual(tasks[0]["zh_nodes"], [])
        self.assertIn("[A06]", tasks[0]["en_nodes"][0]["raw_text"])
        self.assertEqual(tasks[0]["anchor_zh_node_id"], self.by_tag["A05"]["node_id"])
        self.assertEqual(tasks[0]["anchor_old_text_sha256"], self.by_tag["A05"]["text_sha256"])
        return tasks[0]

    def test_blank_filter_alignment_triage_and_embedding_cache(self):
        worker = TopicEmbedder()
        summary = align_run(self.store, self.run_id, embedder=worker)
        self.assertEqual(worker.calls, 2)
        blanks = {n["node_id"] for n in self.nodes if n["raw_text"] == "\u00a0"}
        self.assertEqual(len(blanks), len(self.a_ids) + 7)
        alignments = self.store.list_alignments_internal(self.run_id)
        aligned_ids = [nid for a in alignments for nid in a["zh_node_ids"]]
        effective = {n["node_id"] for n in self.nodes if n["raw_text"].strip()}
        self.assertEqual(set(aligned_ids), effective)
        self.assertEqual(len(aligned_ids), len(effective))
        self.assertTrue(blanks.isdisjoint(aligned_ids))
        self.assertTrue(all(text.strip() for text in worker.texts))
        self.assertEqual(summary["zh_effective_nodes"], len(effective))
        self.assertEqual(summary["by_relation"], {"1:1": 13, "2:1": 1, "1:0": 2})
        merged = next(a for a in alignments if a["relation"] == "2:1")
        self.assertEqual(merged["zh_node_ids"], [self.by_tag["A03"]["node_id"]])
        en_map = {n["en_node_id"]: n for n in self.store._internal_list_en_nodes(self.run_id)}
        self.assertEqual([re.findall(r"\[(A\d+)\]", en_map[n]["raw_text"])[0]
                          for n in merged["en_node_ids"]], ["A03", "A04"])
        cache = list((self.store.root / "cache" / "embeddings").glob("*.npy"))
        self.assertEqual(len(cache), 2)
        for path in cache:
            self.assertTrue(path.resolve().is_relative_to(self.store.root.resolve()))
            self.assertIn(np.load(path, allow_pickle=False).shape[0], (14, 17))
        cached_worker = TopicEmbedder()
        self.assertEqual(align_run(self.store, self.run_id, embedder=cached_worker), summary)
        self.assertEqual(cached_worker.calls, 0)
        self.store.grant_scope(self.run_id, nodes=f"{min(self.a_ids)}..{max(self.a_ids)}")
        run_triage(self.store, self.run_id)
        tasks = export_tasks(self.store, self.run_id)
        self.omission_task(tasks)
        surface = next(t for t in tasks["tasks"] if t["kind"] == "surface_anomaly")
        self.assertEqual(surface["zh_nodes"][0]["node_id"], self.by_tag["A08"]["node_id"])
        self.assertEqual(surface["metrics"]["quote_errors"], 0)
        self.assertTrue(surface["metrics"]["depends_on_unknown"])
        for row in self.store._db.execute("SELECT metrics_json FROM triage_items WHERE run_id=?",
                                          (self.run_id,)):
            metrics = json.loads(row[0])
            self.assertTrue(metrics)
            self.assertIn(metrics["subkind"], {"quote_structure", "virtual_clause_omission", "low_alignment_score"})
            for text in worker.texts:
                self.assertNotIn(text, row[0])

    def test_symbol_separators_are_not_embedded_or_aligned_and_raw_nodes_survive(self):
        separators = ("\u3000\u3000◉", "*   *   *", "□", "***", "---", "—…◆•", "\u00a0")
        sources = []
        for english in (False, True):
            blocks = [f'<p>{paragraph([f"A{i:02d}"], english=english)}</p>'
                      for i in range(3)]
            blocks.extend(f'<p>{text}</p>' for text in separators)
            sources.append(build_epub(self.root / f"separators-{english}.epub", overrides={
                SHARED_PATH: xhtml("".join(blocks)), SECRET_PATH: xhtml(""),
            }))
        run_id = init_run_from_epub(self.store, self.config, *sources)["run_id"]
        worker = TopicEmbedder()
        summary = align_run(self.store, run_id, embedder=worker)
        self.assertEqual(summary["by_relation"], {"1:1": 3})
        self.assertEqual((summary["zh_effective_nodes"], summary["en_effective_nodes"]), (3, 3))
        self.assertEqual(len(worker.texts), 6)
        self.assertTrue(all(text not in worker.texts for text in separators))
        alignments = self.store.list_alignments_internal(run_id)
        for side, source, stored in (
                ("zh", sources[0], self.store._internal_list_zh_nodes(run_id)),
                ("en", sources[1], self.store._internal_list_en_nodes(run_id))):
            with self.subTest(side=side):
                raw = extract_epub(source)["nodes"]
                self.assertEqual([(n["raw_text"], n["text_sha256"]) for n in stored],
                                 [(n["raw_text"], n["text_sha256"]) for n in raw])
                id_key = "node_id" if side == "zh" else "en_node_id"
                skipped = {n[id_key] for n in stored
                           if n["image_only"] or n["raw_text"] in separators}
                self.assertTrue(skipped.isdisjoint(
                    nid for a in alignments for nid in a[side + "_node_ids"]))
        run_triage(self.store, run_id)
        self.assertEqual(self.store._db.execute(
            "SELECT count(*) FROM triage_items WHERE run_id=? AND kind='suspected_omission'",
            (run_id,)).fetchone()[0], 0)

    def test_triage_continuous_dialogue_keeps_strict_patch_quote_guard(self):
        texts = ["「第一段……", "\u3000「第二段。」", "“First paragraph…", "  “Second paragraph.”",
                 "「未結束", "普通段落。", "」缺少開引號", "「『嵌套錯誤」",
                 "「不同引號", "“另一種引號。”", "「最後一段"]
        # Blanks and image-only nodes must not interrupt dialogue continuation.
        body = '<p>\u00a0</p><div><img src="dot.png" alt=""/></div>'.join(
            f'<p>{text}</p>' for text in texts)
        source = build_epub(self.root / "dialogue.epub", overrides={
            SHARED_PATH: xhtml(body), IMAGE_PATH: xhtml(""), SECRET_PATH: xhtml(""),
        })
        run_id = init_run_from_epub(self.store, self.config, source)["run_id"]
        nodes = self.store._internal_list_zh_nodes(run_id)
        self.store.save_en_nodes(run_id, [{**n, "en_node_id": n["node_id"]} for n in nodes])
        effective = [n for n in nodes if not n["image_only"] and n["raw_text"].strip()]
        self.assertEqual([n["raw_text"] for n in effective], texts)
        self.store.save_alignments(run_id, [
            {"align_id": f"dialogue_{i}", "seq": i, "relation": "1:1",
             "zh_node_ids": [n["node_id"]], "en_node_ids": [n["node_id"]],
             "score": 1.0, "confidence": "high", "length_ratio": 1.0}
            for i, n in enumerate(effective)])
        self.store.grant_scope(run_id, grant_all=True)
        run_triage(self.store, run_id)
        surface = {r["align_id"]: json.loads(r["metrics_json"]) for r in self.store._db.execute(
            "SELECT * FROM triage_items WHERE run_id=? AND kind='surface_anomaly'", (run_id,))}
        for i in (0, 1, 2, 3, 5, 9):
            self.assertEqual(surface.get(f"dialogue_{i}", {}).get("quote_errors", 0), 0)
        # The stream groups related nodes; a closer in a following paragraph
        # must not be independently reported as a missing opener.
        self.assertTrue(any(m["quote_errors"] > 0 for m in surface.values()))
        self.assertTrue(all(m["subkind"] == "quote_structure" for m in surface.values()))
        for i in (0, 2):
            self.assertEqual(_quote_errors(texts[i]), 1)

    def test_triage_group_balance_and_english_next_effective_node(self):
        cases = (
            (["「前半段，", "後半段。」"], ['"A complete sentence."'], True, 0),
            (["「『前段……", "「後段。』」"], ['First.', 'Second.'], False, 0),
            (["「前段……", "後段。」"], ['"First.', '"Second."'], False, 0),
            (["「前段……", "後段。」"], ['“First.', '“Second.”'], False, 0),
            (["「漏閉引號", "普通敘述。"], ['"Complete."', 'Narration.'], False, 1),
            (["「漏閉引號", "「另一位說話者。」"], ['"Complete."', '"Another speaker."'], False, 0),
            (["「漏閉引號", "* * *", "「另段。」"],
             ['"First.', '* * *', '"Second."'], False, 0),
        )
        spacer = '<p>\u00a0</p><div><img src="dot.png" alt=""/></div>'
        for index, (zh, en, merged, expected) in enumerate(cases):
            with self.subTest(case=index):
                sources = [build_epub(self.root / f"quotes-{index}-{side}.epub", overrides={
                    SHARED_PATH: xhtml(spacer.join(f'<p>{text}</p>' for text in texts)),
                    IMAGE_PATH: xhtml(""), SECRET_PATH: xhtml(""),
                }) for side, texts in (("zh", zh), ("en", en))]
                run_id = init_run_from_epub(self.store, self.config, *sources)["run_id"]
                en_nodes = extract_epub(sources[1])["nodes"]
                self.store.save_en_nodes(run_id, [{**n, "en_node_id": n["node_id"]} for n in en_nodes])
                zh_nodes = [n for n in self.store._internal_list_zh_nodes(run_id)
                            if not n["image_only"] and n["raw_text"].strip()]
                en_nodes = [n for n in en_nodes if not n["image_only"] and n["raw_text"].strip()]
                self.store.save_alignments(run_id, [dict(
                    align_id=f"q{i}", seq=i, relation="1:2" if merged else "1:1",
                    zh_node_ids=[n["node_id"] for n in zh_nodes] if merged else [z["node_id"]],
                    en_node_ids=[e["node_id"]], score=1.0, confidence="high", length_ratio=1.0)
                    for i, (z, e) in enumerate(zip(zh_nodes, en_nodes))])
                self.store.grant_scope(run_id, grant_all=True)
                run_triage(self.store, run_id)
                row = self.store._db.execute(
                    "SELECT metrics_json FROM triage_items WHERE run_id=? "
                    "AND align_id='q0' AND kind='surface_anomaly'", (run_id,)).fetchone()
                self.assertEqual(json.loads(row[0])["quote_errors"] if row else 0, expected)

    def test_scope_lock_empty_zh_omissions_and_boundary_context(self):
        exported = self.align_and_triage()
        self.omission_task(exported)
        self.assertEqual(exported["returned_count"], 2)
        self.assertEqual(exported["hidden_out_of_scope_count"], 0)
        hidden = self.store._db.execute(
            "SELECT kind,zh_node_ids_json,en_node_ids_json FROM triage_items WHERE run_id=?",
            (self.run_id,)).fetchall()
        en_map = {n["en_node_id"]: n for n in self.store._internal_list_en_nodes(self.run_id)}
        b_rows = [r for r in hidden if any("[B" in en_map[n]["raw_text"]
                                          for n in json.loads(r["en_node_ids_json"]))]
        self.assertEqual(b_rows, [], "unauthorized prose must not be scanned to create hidden tasks")
        for result in (exported, self.store.get_alignment_summary(self.run_id),
                       self.store.get_triage_summary(self.run_id)):
            self.assert_no_hidden_prose(result)
        boundary = next(t for t in exported["tasks"] if t["kind"] == "surface_anomaly")
        self.assertTrue(boundary["context_before"])
        self.assertEqual(boundary["context_after"], [])
        for task in exported["tasks"]:
            for context in task["context_before"] + task["context_after"]:
                self.assertTrue({n["node_id"] for n in context["zh_nodes"]} <= self.a_ids)
        self.assertEqual(self.store.get_triage_summary(self.run_id)["hidden_out_of_scope_count"], 0)

    def test_omission_task_insert_after_marked_epub_closure(self):
        task = self.omission_task(self.align_and_triage())
        original_hashes = [file_sha256(p) for p in (self.zh, self.en)]
        report = import_patches(self.store, self.run_id, [{
            "patch_id": "restore-a06", "run_id": self.run_id,
            "book_sha256": original_hashes[0], "node_id": task["anchor_zh_node_id"],
            "old_text_sha256": task["anchor_old_text_sha256"], "op": "insert_after",
            "category": "omission_restore", "new_text": RESTORED,
            "reason": "Restore synthetic omitted paragraph", "verdict": "APPROVED",
            "source_witness": {"align_id": task["align_id"],
                "en_node_ids": [n["en_node_id"] for n in task["en_nodes"]],
                "en_text_sha256": {n["en_node_id"]: n["text_sha256"] for n in task["en_nodes"]}},
        }])
        self.assertEqual(report.approved_count, 1)
        self.assertEqual(report.imported_count, 1)
        result = export_epub(self.store, self.run_id, "marked", "restored.epub", tag_metadata=True)
        self.assertEqual(result["applied_patch_count"], 1)
        with zipfile.ZipFile(result["output_path"]) as archive:
            tree = etree.fromstring(archive.read(SHARED_PATH))
            anchor = tree.xpath('//x:p[@id="A05"]', namespaces=NS)[0]
            self.assertEqual(anchor.getnext().text, RESTORED)
            self.assertEqual(anchor.getnext().get("class"), "block_2 verist-restored")
            self.assertEqual(anchor.text, self.by_tag["A05"]["raw_text"])
            self.assertEqual(len(tree.xpath('//x:p[text()=$text]', namespaces=NS, text=RESTORED)), 1)
            metadata = etree.fromstring(archive.read("OEBPS/content.opf"))
            self.assertTrue(metadata.xpath('//*[local-name()="title"]')[0].text.endswith(" [marked]"))
        self.assertEqual([file_sha256(p) for p in (self.zh, self.en)], original_hashes)

    def test_edition_mismatch_pause_and_conservative_resume(self):
        mismatch = bilingual_book(self.root / "mismatch.epub", english=True, mismatch=True)
        run_id = init_run_from_epub(self.store, self.config, self.zh, mismatch)["run_id"]
        with self.assertRaises(PausedError) as raised:
            align_run(self.store, run_id, embedder=TopicEmbedder())
        self.assertEqual(raised.exception.code, "PAUSED_EDITION_MISMATCH")
        state = self.store.get_pause(run_id)
        self.assertEqual(state, raised.exception.state)
        self.assertEqual(self.store.get_run(run_id)["status"], "PAUSED_EDITION_MISMATCH")
        diagnostics = state["diagnostics"]
        self.assertTrue(all(type(v) in (int, float) for v in diagnostics.values()))
        self.assertGreater(diagnostics["unmatched_ratio"],
                           self.config.data["edition_check"]["max_unmatched_chapter_ratio"])
        divergence = abs(diagnostics["en_effective_nodes"] - diagnostics["zh_effective_nodes"])
        self.assertGreater(divergence / diagnostics["en_effective_nodes"],
                           self.config.data["edition_check"]["max_node_count_divergence_ratio"])
        self.assert_no_hidden_prose(state)
        for operation in (lambda: run_triage(self.store, run_id),
                          lambda: export_epub(self.store, run_id, "marked", "paused.epub")):
            with self.assertRaisesRegex(ValueError, "^ERR_RUN_PAUSED$"):
                operation()
        self.assertFalse((self.store.root / "paused.epub").exists())
        self.store.resume(run_id, "continue_conservative")
        summary = align_run(self.store, run_id, embedder=TopicEmbedder())
        self.assertEqual(summary["status"], "ALIGNED")
        self.assertIsNone(summary["pause_state"])

    def test_vram_precheck_pause_and_external_handoff_resume(self):
        previous = self.store.get_run(self.run_id)["status"]
        with self.assertRaises(PausedError) as raised:
            check_vram_or_pause(self.store, self.run_id, estimated_vram_mb=9200, free_vram_mb=4000)
        self.assertEqual(raised.exception.code, "PAUSED_INSUFFICIENT_VRAM")
        state = self.store.get_pause(self.run_id)
        self.assertEqual(state, raised.exception.state)
        self.assertEqual(self.store.get_run(self.run_id)["status"], "PAUSED_INSUFFICIENT_VRAM")
        self.assertEqual(state["diagnostics"], {
            "free_vram_mb": 4000, "estimated_vram_mb": 9200, "safety_buffer_mb": 1024})
        self.store.resume(self.run_id, "handoff_external_agent")
        self.assertIsNone(self.store.get_pause(self.run_id))
        self.assertEqual(self.store.get_run(self.run_id)["status"], previous)
