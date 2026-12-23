"""Step 1 regression tests using real Core/CLI calls and generated EPUBs only."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch
import uuid
import zipfile

from lxml import etree

from golden_epub import (CORRECTED, IMAGE_PATH, NS, PLAIN, RESTORED, SECRET,
                         SECRET_PATH, SECRET_TITLE, SHARED_PATH, build_epub, xhtml)
from verist.cli import main
from verist.config import load_config
from verist.epub import (_xml, detect_quote_style, detect_script, export_epub, extract_epub,
                         file_sha256, init_run_from_epub)
from verist.patch import _content_error, import_patches
from verist.security import SecurityError, create_safe_xml_parser, ensure_within_root
from verist.store import Store


ROOT = Path(__file__).resolve().parents[1]


def raw_records(path):
    """Read original local headers, compressed payloads and descriptors independently."""
    data = path.read_bytes()
    with zipfile.ZipFile(path) as archive:
        ordered = sorted(archive.infolist(), key=lambda i: i.header_offset)
        return {info.filename: data[info.header_offset:
                    ordered[i + 1].header_offset if i + 1 < len(ordered) else archive.start_dir]
                for i, info in enumerate(ordered)}


class Step1Tests(unittest.TestCase):
    def setUp(self):
        runtime = ROOT / ".runtime" / "tests"
        runtime.mkdir(parents=True, exist_ok=True)
        # Python 3.13+ Windows mode 0700 omits the sandbox's inherited ACL.
        # Retain TemporaryDirectory lifecycle while inheriting the workspace ACL.
        mkdir = os.mkdir
        with patch("tempfile._os.mkdir", side_effect=lambda path, mode: mkdir(path, 0o777)):
            temporary = tempfile.TemporaryDirectory(prefix="step1-", dir=runtime)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = build_epub(self.root / "golden.epub")
        self.config_path = self.root / "verist.toml"
        self.config_path.write_text('[paths]\nworkspace_dir = "workspace"\n', encoding="utf-8")
        self.config = load_config(self.config_path)
        self.workspace = self.config.workspace_dir
        self.store = Store(self.workspace)
        self.addCleanup(self.store.close)
        self.run = init_run_from_epub(self.store, self.config, self.source)
        self.run_id = self.run["run_id"]
        self.extraction = extract_epub(self.source)
        self.nodes = self.extraction["nodes"]
        self.by_id = {}
        with zipfile.ZipFile(self.source) as archive:
            trees = {n["xhtml_path"]: etree.fromstring(archive.read(n["xhtml_path"])) for n in self.nodes}
        for node in self.nodes:
            element = trees[node["xhtml_path"]].getroottree().xpath(node["dom_xpath"])[0]
            if element.get("id"):
                self.by_id[element.get("id")] = node
        self.a_nodes = [n for key, n in self.by_id.items() if key.startswith("a-")]

    def grant_a(self):
        return self.store.grant_scope(self.run_id, nodes=",".join(n["node_id"] for n in self.a_nodes))

    def patch(self, element_id="a-plain", **changes):
        node = self.by_id[element_id]
        item = {"patch_id": "p_001", "run_id": self.run_id,
                "book_sha256": self.run["zh_sha256"], "node_id": node["node_id"],
                "op": "replace_text", "category": "typo",
                "old_text_sha256": node["text_sha256"], "new_text": CORRECTED,
                "reason": "合成錯字修復", "verdict": "APPROVED"}
        return {**item, **changes}

    def bind_source_witnesses(self, run_id, items):
        """Authentic synthetic aligned references for export/layout tests."""
        english = build_epub(self.root / ("witness-" + uuid.uuid4().hex + ".epub"), overrides={
            SHARED_PATH: xhtml("<p>A synthetic reference passage.</p>" * len(items)),
            IMAGE_PATH: xhtml(""), SECRET_PATH: xhtml("")})
        en = [n for n in extract_epub(english)["nodes"] if n["raw_text"].strip()]
        self.store.save_en_nodes(run_id, [dict(n, en_node_id=n["node_id"]) for n in en])
        self.store.save_alignments(run_id, [dict(align_id=f"support{i}", seq=i, relation="1:1",
            zh_node_ids=[p["node_id"]], en_node_ids=[en[i]["node_id"]], score=0.99,
            confidence="high", length_ratio=1.0) for i, p in enumerate(items)])
        return [dict(p, source_witness=dict(align_id=f"support{i}", en_node_ids=[en[i]["node_id"]],
            en_text_sha256={en[i]["node_id"]: en[i]["text_sha256"]})) for i,p in enumerate(items)]

    def cli(self, *args, expected=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main([*args, "--config", str(self.config_path), "--json"])
        self.assertEqual(code, expected, stderr.getvalue() + stdout.getvalue())
        self.assert_no_spoilers(stdout.getvalue() + stderr.getvalue())
        return json.loads(stdout.getvalue() or stderr.getvalue())

    def assert_no_spoilers(self, value):
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        # Decode JSON before comparing so ASCII escaping cannot hide a leak.
        self.assertNotIn(SECRET, text)
        self.assertNotIn(SECRET_TITLE, text)
        self.assertNotIn(json.dumps(SECRET_TITLE)[1:-1], text)

    def assert_unchanged(self, output, changed=()):
        before, after = raw_records(self.source), raw_records(output)
        self.assertEqual(before.keys(), after.keys())
        with zipfile.ZipFile(self.source) as original, zipfile.ZipFile(output) as exported:
            first = exported.infolist()[0]
            self.assertEqual((first.filename, first.compress_type, first.header_offset),
                             ("mimetype", zipfile.ZIP_STORED, 0))
            self.assertIsNone(exported.testzip())
            self.assertEqual(original.comment, exported.comment)
            for name in before.keys() - set(changed):
                with self.subTest(entry=name):
                    self.assertEqual(before[name], after[name])
                    self.assertEqual(original.read(name), exported.read(name))

    def test_fixture_determinism_and_extraction_contract(self):
        duplicate = build_epub(self.root / "same.epub")
        self.assertEqual(self.source.read_bytes(), duplicate.read_bytes())
        self.assertEqual(self.extraction, extract_epub(self.source))
        self.assertEqual(self.run["style_baseline"], {
            "script": "zh-Hant", "quote_style": "corner_brackets", "has_vertical_writing": True})
        self.assertEqual(len(self.nodes), 10)
        self.assertEqual(self.by_id["a-epigraph"]["role"], "epigraph")
        self.assertEqual(self.by_id["a-footnote"]["role"], "footnote")
        self.assertEqual(self.by_id["a-title"]["role"], "heading")
        self.assertEqual(self.by_id["a-plain"]["edit_safety"], "plain")
        self.assertEqual(self.by_id["a-complex"]["edit_safety"], "complex_markup")
        self.assertTrue(next(n for n in self.nodes if n["xhtml_path"] == IMAGE_PATH)["image_only"])
        for node in self.nodes:
            self.assertEqual(node["char_count"], len(node["raw_text"]))
            self.assertEqual(node["text_sha256"], hashlib.sha256(node["raw_text"].encode()).hexdigest())
            self.assertRegex(node["node_id"], r"^\d{4}:[0-9a-f]{8}:\d{5}$")

    def test_no_patch_export_preserves_every_raw_record(self):
        original = self.source.read_bytes()
        for mode in ("marked", "clean"):
            with self.subTest(mode=mode):
                out = self.workspace / f"empty-{mode}.epub"
                result = export_epub(self.store, self.run_id, mode, out)
                self.assertEqual(result["applied_patch_count"], 0)
                self.assertIs(result["tag_metadata"], False)
                self.assert_unchanged(out)
        self.assertEqual(self.source.read_bytes(), original)

    def test_static_entities_roundtrip_patch_and_raw_entries(self):
        expected = PLAIN + "\u00a0—≂̸"
        for encoding in ("utf-8", "utf-16", "utf-16-le", "utf-16-be", "gb18030"):
            with self.subTest(encoding=encoding):
                data = xhtml(f'<p>{PLAIN}&nbsp;&mdash;&NotEqualTilde;</p>').decode()
                data = data.replace('encoding="UTF-8"', f'encoding="{encoding}"')
                build_epub(self.source, overrides={SHARED_PATH: data.encode(encoding)})
                original_hash = file_sha256(self.source)
                run = init_run_from_epub(self.store, self.config, self.source)
                node = extract_epub(self.source)["nodes"][0]
                self.assertEqual(node["raw_text"], expected)
                self.assertEqual(node["text_sha256"], hashlib.sha256(expected.encode()).hexdigest())
                self.store.grant_scope(run["run_id"], nodes=node["node_id"])
                item = self.patch(run_id=run["run_id"], book_sha256=run["zh_sha256"],
                                  node_id=node["node_id"], old_text_sha256=node["text_sha256"],
                                  new_text=expected.replace("明亮", "明朗"))
                report = import_patches(self.store, run["run_id"], [item])
                self.assertEqual(report.approved_count, 1, report.to_dict())
                for mode in ("clean", "marked"):
                    out = self.workspace / f"entities-{encoding}-{mode}.epub"
                    export_epub(self.store, run["run_id"], mode, out)
                    self.assert_unchanged(out, [SHARED_PATH])
                    with zipfile.ZipFile(out) as archive:
                        changed = archive.read(SHARED_PATH)
                    self.assertEqual(etree.fromstring(changed, create_safe_xml_parser()).xpath(
                        '//x:p/text()', namespaces=NS), [item["new_text"]])
                    self.assertIn(b"encoding='utf-8'", changed)
                self.assertEqual(file_sha256(self.source), original_hash)

    def test_static_entities_are_safe_in_attributes_and_skip_cdata(self):
        data = (b'<p title="&QUOT;&LT;&GT;&AMP;&apos;">'
                b'&nbsp;&mdash;&NotEqualTilde;<![CDATA[&nbsp;&custom_evil;]]></p>')
        tree = _xml(data)
        self.assertEqual(tree.get("title"), '\"<>&\'')
        self.assertEqual(tree.text, "\u00a0—≂̸&nbsp;&custom_evil;")

    def test_unsafe_entities_rejected_even_in_tolerant_content(self):
        payloads = [
            '<!ENTITY evil "bad"><html><body><img></body></html>',
            '<!DOCTYPE html []><html><body><img></body></html>',
            '<!DOCTYPE html [<!ENTITY a "lol"><!ENTITY b "&a;&a;">]>'
            '<html><body><p>&b;</p></body></html>',
            '<!DOCTYPE html SYSTEM "file:///never-read.dtd">'
            '<html><body><p>&custom_evil;</p><img></body></html>',
            '<html><body><p>&custom_evil;</p></body></html>',
        ]
        for payload in payloads:
            for encoding in ("utf-8", "utf-16", "utf-32"):
                source = build_epub(self.root / "unsafe.epub", overrides={
                    SHARED_PATH: payload.encode(encoding)})
                for tolerant in (False, True):
                    with self.subTest(payload=payload, encoding=encoding, tolerant=tolerant):
                        with self.assertRaisesRegex(ValueError, '^ERR_UNSAFE_OR_INVALID_XML$'):
                            extract_epub(source, tolerant=tolerant)

    def test_tolerant_content_does_not_relax_package_or_container(self):
        for path, payload in (("META-INF/container.xml", b'<container><rootfiles></container>'),
                              ("OEBPS/content.opf", b'<package><manifest></package>')):
            source = build_epub(self.root / "bad-package.epub", overrides={path: payload})
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, '^ERR_UNSAFE_OR_INVALID_XML$'):
                    extract_epub(source, tolerant=True)

    def test_tagged_export_is_deterministic_and_preserves_unmodified_entries(self):
        self.grant_a()
        self.assertEqual(import_patches(self.store, self.run_id, [self.patch()]).approved_count, 1)
        with zipfile.ZipFile(self.source) as archive:
            original = _xml(archive.read("OEBPS/content.opf"))
        dc = {"dc": "http://purl.org/dc/elements/1.1/"}
        original_title = original.find(".//dc:title", dc)
        original_ident = original.find(".//dc:identifier", dc)
        uids = {}
        for mode in ("marked", "clean"):
            seed = f"verist:{self.run_id}:{mode}:{self.run['zh_sha256']}"
            expected_uid = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, seed)}"
            for repeat in range(2):
                with self.subTest(mode=mode, repeat=repeat):
                    out = self.workspace / f"tagged-{mode}-{repeat}.epub"
                    result = export_epub(self.store, self.run_id, mode, out, tag_metadata=True)
                    self.assertIs(result["tag_metadata"], True)
                    self.assertEqual(result["modified_entry_count"], 2)
                    self.assert_no_spoilers(result)
                    self.assert_unchanged(out, ["OEBPS/content.opf", SHARED_PATH])
                    with zipfile.ZipFile(out) as archive:
                        opf = _xml(archive.read("OEBPS/content.opf"))
                        chapter = _xml(archive.read(SHARED_PATH))
                    title, ident = opf.find(".//dc:title", dc), opf.find(".//dc:identifier", dc)
                    self.assertEqual(title.text, original_title.text + f" [{mode}]")
                    self.assertEqual(title.attrib, original_title.attrib)
                    self.assertEqual(ident.attrib, original_ident.attrib)
                    self.assertEqual(ident.text, expected_uid)
                    self.assertNotEqual(ident.text, original_ident.text)
                    self.assertEqual(chapter.xpath('//*[@id="a-plain"]/text()'), [CORRECTED])
                    uids[mode] = ident.text
        self.assertNotEqual(uids["marked"], uids["clean"])

    def test_metadata_tag_cli_config_and_explicit_overrides(self):
        for configured in (False, True):
            self.config_path.write_text(
                '[paths]\nworkspace_dir = "workspace"\n[export]\n'
                f'tag_metadata = {str(configured).lower()}\n', encoding="utf-8")
            config = load_config(self.config_path)
            self.assertIs(config.data["export"]["tag_metadata"], configured)
            # API uses the immutable run snapshot; CLI uses its current configuration.
            run = init_run_from_epub(self.store, config, self.source)
            api_out = self.workspace / f"config-api-{configured}.epub"
            result = export_epub(self.store, run["run_id"], "clean", api_out)
            self.assertIs(result["tag_metadata"], configured)
            self.assert_unchanged(api_out, ["OEBPS/content.opf"] if configured else [])
            for flags, expected in (((), configured), (("--tag-metadata",), True),
                                    (("--no-tag-metadata",), False)):
                with self.subTest(configured=configured, flags=flags):
                    out = self.workspace / "config-cli.epub"
                    result = self.cli("export-epub", "--run-id", self.run_id, "--mode", "clean",
                                      "--out", str(out), *flags)
                    self.assertIs(result["tag_metadata"], expected)
                    self.assert_unchanged(out, ["OEBPS/content.opf"] if expected else [])
                    with zipfile.ZipFile(out) as archive:
                        opf = _xml(archive.read("OEBPS/content.opf"))
                    title = opf.find(".//{http://purl.org/dc/elements/1.1/}title").text
                    self.assertEqual(title.endswith(" [clean]"), expected)
                    self.assertNotIn(title.removesuffix(" [clean]"), json.dumps(result, ensure_ascii=False))
            out = self.workspace / "config-api-disabled.epub"
            result = export_epub(self.store, run["run_id"], "clean", out, tag_metadata=False)
            self.assertIs(result["tag_metadata"], False)
            self.assert_unchanged(out)

    def test_epub2_metadata_tags_sync_primary_identifier_and_ncx(self):
        dc = {"dc": "http://purl.org/dc/elements/1.1/"}
        with zipfile.ZipFile(self.source) as archive:
            original_opf = archive.read("OEBPS/content.opf").decode()
        ncx_path = "OEBPS/toc.ncx"
        ncx = (b'<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><head>'
               b'<meta name="dtb:uid" content=" urn:verist:golden:1 "/>'
               b'<meta name="dtb:uid" content="other"/></head><navMap/></ncx>')
        for primary in ('unique-identifier="book"', '', 'unique-identifier="missing"'):
            with self.subTest(primary=primary):
                opf = original_opf.replace('version="3.0"', 'version="2.0"').replace(
                    'unique-identifier="book"', primary).replace(
                    '<dc:title>', f'<dc:title xml:lang="zh-Hant">{SECRET_TITLE} [clean]</dc:title><dc:title>')
                # A referenced primary may follow another identifier; fallback uses the first.
                secondary = '<dc:identifier id="secondary">other</dc:identifier>'
                opf = opf.replace('<dc:identifier id="book">',
                                  (secondary if primary == 'unique-identifier="book"' else '')
                                  + '<dc:identifier id="book">')
                opf = opf.replace('<manifest>', '<manifest><item id="ncx" href="toc.ncx" '
                                  'media-type="application/x-dtbncx+xml"/>')
                build_epub(self.source, overrides={"OEBPS/content.opf": opf.encode()},
                           extra_entries={ncx_path: ncx})
                run = init_run_from_epub(self.store, self.config, self.source)
                for tag in (False, True):
                    out = self.workspace / "ncx.epub"
                    result = export_epub(self.store, run["run_id"], "clean", out, tag_metadata=tag)
                    self.assert_no_spoilers(result)
                    self.assert_unchanged(out, ["OEBPS/content.opf", ncx_path] if tag else [])
                    if not tag:
                        continue
                    with zipfile.ZipFile(out) as archive:
                        tagged = _xml(archive.read("OEBPS/content.opf"))
                        synced = _xml(archive.read(ncx_path))
                    ident = tagged.xpath(".//dc:identifier[@id='book']", namespaces=dc)[0]
                    seed = f"verist:{run['run_id']}:clean:{run['zh_sha256']}"
                    self.assertEqual(ident.text, f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, seed)}")
                    self.assertEqual(tagged.find(".//dc:title", dc).text, SECRET_TITLE + " [clean]")
                    self.assertEqual(tagged.find(".//dc:title", dc).get(
                        "{http://www.w3.org/XML/1998/namespace}lang"), "zh-Hant")
                    self.assertEqual(synced.xpath("//*[local-name()='meta']/@content"),
                                     [ident.text, "other"])
                    if primary == 'unique-identifier="book"':
                        self.assertEqual(tagged.find(".//dc:identifier", dc).text, "other")

    def test_traditional_baseline_tolerates_minor_noise_and_enforces_script(self):
        legal_words = "里程皇后人云亦云茶几么女"
        self.assertEqual(detect_script(legal_words), "unknown")
        text = (f"「這個國家的{legal_words}。」" * 30
                + "这“引文”don’t don‘t")
        source = build_epub(self.root / "noisy.epub",
                            overrides={SHARED_PATH: xhtml(f'<p>{text}</p>')})
        run = init_run_from_epub(self.store, self.config, source)
        self.assertEqual(run["style_baseline"]["script"], "zh-Hant")
        self.assertEqual(run["style_baseline"]["quote_style"], "corner_brackets")
        node = extract_epub(source)["nodes"][0]
        self.store.grant_scope(run["run_id"], nodes=node["node_id"])
        for traditional, simplified in (("這", "这"), ("國", "国")):
            with self.subTest(simplified=simplified):
                item = self.patch(run_id=run["run_id"], book_sha256=run["zh_sha256"],
                                  node_id=node["node_id"], old_text_sha256=node["text_sha256"],
                                  new_text=text.replace(traditional, simplified, 1))
                report = import_patches(self.store, run["run_id"], [item])
                self.assertEqual(report.results[0]["errors"], ["ERR_SCRIPT_MISMATCH"])
                self.assertEqual(report.imported_count, 0)

    def test_script_and_quote_dominance_boundaries(self):
        for text, expected in [("", "unknown"), ("這这", "mixed"),
                               ("這" * 19 + "这", "zh-Hant"),
                               ("这" * 19 + "這", "zh-Hans"),
                               ("這" * 18 + "这" * 2, "mixed")]:
            with self.subTest(text=text):
                self.assertEqual(detect_script(text), expected)
        for text, expected in [("don’t don‘t", "none"), ("「」“”", "mixed"),
                               ("「」" * 19 + "“”", "corner_brackets"),
                               ("“”" * 19 + "「」", "curly_quotes"),
                               ("「」" * 18 + "“”" * 2, "mixed")]:
            with self.subTest(text=text):
                self.assertEqual(detect_quote_style(text), expected)

    def test_insert_after_inherits_only_paragraph_classes(self):
        cases = [("p", "block_2", "block_2"),
                 ("p", " block_2  verist-restored verist-restored ", "block_2"),
                 ("p", "   ", None), ("blockquote", "epigraph", None)]
        body = "".join(f'<{tag} class="{classes}">{PLAIN}</{tag}>'
                       for tag, classes, _ in cases)
        source = build_epub(self.root / "classed.epub", overrides={SHARED_PATH: xhtml(body)})
        run = init_run_from_epub(self.store, self.config, source)
        nodes = [n for n in extract_epub(source)["nodes"] if n["xhtml_path"] == SHARED_PATH]
        self.store.grant_scope(run["run_id"], nodes=",".join(n["node_id"] for n in nodes))
        items = [self.patch(patch_id=f"p_{i:03d}", run_id=run["run_id"],
                            book_sha256=run["zh_sha256"], node_id=node["node_id"],
                            old_text_sha256=node["text_sha256"], op="insert_after",
                            category="omission_restore", new_text=RESTORED)
                 for i, node in enumerate(nodes)]
        self.assertEqual(import_patches(self.store, run["run_id"], self.bind_source_witnesses(run["run_id"], items)).approved_count, len(cases))
        for mode in ("clean", "marked"):
            out = self.workspace / f"classed-{mode}.epub"
            export_epub(self.store, run["run_id"], mode, out)
            with zipfile.ZipFile(out) as archive:
                tree = etree.fromstring(archive.read(SHARED_PATH))
            children = tree.xpath('//x:body/*', namespaces=NS)
            self.assertEqual(len(children), 2 * len(cases))
            for i, (tag, classes, inherited) in enumerate(cases):
                with self.subTest(mode=mode, tag=tag, classes=classes):
                    anchor, restored = children[2 * i:2 * i + 2]
                    self.assertEqual(anchor.get("class"), classes)
                    self.assertEqual(restored.tag, f'{{{NS["x"]}}}p')
                    self.assertEqual(restored.text, RESTORED)
                    expected = (f"{inherited} verist-restored" if inherited
                                else "verist-restored") if mode == "marked" else inherited
                    self.assertEqual(restored.get("class"), expected)

    def test_default_marked_border_matches_example(self):
        css = self.config.data["export"]["marked_border_css"]
        self.assertEqual(css, "border-left: 2px solid #999999; padding-left: 0.7em;")
        with (ROOT / "verist.example.toml").open("rb") as stream:
            self.assertEqual(tomllib.load(stream)["export"]["marked_border_css"], css)

    def test_approved_patches_dual_export_preserves_inline_anchor(self):
        self.grant_a()
        source_hash = file_sha256(self.source)
        items = [self.patch(), self.patch("a-complex", patch_id="p_002", op="insert_after",
                                          category="omission_restore", new_text=RESTORED)]
        report = import_patches(self.store, self.run_id, self.bind_source_witnesses(self.run_id, items))
        self.assertEqual(report.approved_count, 1)
        self.assertEqual(report.results[1]["verdict"], "NEEDS_HUMAN_REVIEW")
        self.store.resolve_human_review(self.run_id, "p_002", "APPROVE")
        self.assertTrue(all(not r["errors"] for r in report.results))
        with zipfile.ZipFile(self.source) as archive:
            original = etree.fromstring(archive.read(SHARED_PATH))
        original_anchor = original.xpath('//*[@id="a-complex"]')[0]
        original_b = original.xpath('//*[@id="part-b"]')[0]
        for mode in ("marked", "clean"):
            with self.subTest(mode=mode):
                out = self.workspace / f"patched-{mode}.epub"
                result = export_epub(self.store, self.run_id, mode, out)
                self.assertEqual(result["modified_entry_count"], 1)
                self.assert_unchanged(out, [SHARED_PATH])
                with zipfile.ZipFile(out) as archive:
                    tree = etree.fromstring(archive.read(SHARED_PATH))
                self.assertEqual(tree.xpath('//*[@id="a-plain"]/text()'), [CORRECTED])
                anchor = tree.xpath('//*[@id="a-complex"]')[0]
                self.assertEqual(etree.tostring(anchor), etree.tostring(original_anchor))
                self.assertEqual(etree.tostring(tree.xpath('//*[@id="part-b"]')[0]),
                                 etree.tostring(original_b))
                restored = anchor.getnext()
                self.assertEqual(restored.tag, f'{{{NS["x"]}}}p')
                self.assertEqual(restored.text, RESTORED)
                self.assertEqual(anchor.xpath('x:sup/x:a/@href', namespaces=NS), ["#fn1"])
                styles = tree.xpath('//x:style[@title="verist-restored"]', namespaces=NS)
                if mode == "marked":
                    self.assertEqual(restored.attrib, {"class": "verist-restored"})
                    self.assertEqual(len(styles), 1)
                    self.assertEqual(styles[0].attrib, {"type": "text/css", "title": "verist-restored"})
                    self.assertIn(self.config.data["export"]["marked_border_css"], styles[0].text)
                else:
                    self.assertEqual(restored.attrib, {})
                    self.assertEqual(styles, [])
                    self.assertNotIn(b"verist-restored", etree.tostring(tree))
        self.assertEqual(file_sha256(self.source), source_hash)

    def test_complex_replacement_is_recorded_but_never_approved(self):
        self.grant_a()
        item = self.patch("a-complex", new_text="這個段落不可覆寫。")
        report = import_patches(self.store, self.run_id, [item])
        self.assertEqual(report.imported_count, 1)
        self.assertEqual(report.approved_count, 0)
        self.assertEqual(report.results[0]["verdict"], "SKIPPED_COMPLEX_MARKUP")
        self.assertEqual(report.results[0]["errors"], ["ERR_COMPLEX_MARKUP_PROTECTED"])
        self.assertEqual(self.store.approved_patches(self.run_id), [])
        self.assertEqual(self.store.query_report(self.run_id)["patches"][0]["verdict"],
                         "SKIPPED_COMPLEX_MARKUP")
        out = self.workspace / "protected.epub"
        export_epub(self.store, self.run_id, "marked", out)
        self.assert_unchanged(out)

    def test_changed_entry_discards_original_data_descriptor_and_sizes(self):
        class Unseekable(io.BytesIO):
            def seek(self, *args):
                raise OSError("unseekable fixture output")

        buffer = Unseekable()
        with zipfile.ZipFile(self.source) as original, zipfile.ZipFile(buffer, "w") as streamed:
            for info in original.infolist():
                streamed.writestr(info, original.read(info.filename))
        self.source.write_bytes(buffer.getvalue())
        with zipfile.ZipFile(self.source) as original:
            info = original.getinfo(SHARED_PATH)
            self.assertTrue(info.flag_bits & 0x08)
            compression, date_time = info.compress_type, info.date_time
        self.run = init_run_from_epub(self.store, self.config, self.source)
        self.run_id = self.run["run_id"]
        self.grant_a()
        self.assertEqual(import_patches(self.store, self.run_id, [self.patch()]).approved_count, 1)
        output = self.workspace / "descriptor.epub"
        export_epub(self.store, self.run_id, "clean", output)
        self.assert_unchanged(output, [SHARED_PATH])
        with zipfile.ZipFile(output) as exported:
            info = exported.getinfo(SHARED_PATH)
            data = exported.read(SHARED_PATH)
            self.assertFalse(info.flag_bits & 0x08)
            self.assertEqual(info.file_size, len(data))
            self.assertEqual((info.compress_type, info.date_time), (compression, date_time))
            self.assertEqual(etree.fromstring(data).xpath('//*[@id="a-plain"]/text()'), [CORRECTED])

    def test_scope_is_node_level_and_default_outputs_are_spoiler_free(self):
        self.grant_a()
        self.assertEqual(self.by_id["a-plain"]["xhtml_path"], self.by_id["b-shared"]["xhtml_path"])
        self.assertFalse(self.store.is_authorized(self.run_id, self.by_id["b-shared"]["node_id"]))
        structure = self.cli("inspect-structure", "--run-id", self.run_id)
        for item in structure["spine"]:
            self.assertEqual(set(item), {"spine_index", "anonymous_id", "node_count",
                                         "char_count", "image_only", "edit_safety"})
        report = import_patches(self.store, self.run_id, [self.patch("b-shared", new_text=SECRET)])
        self.assertEqual(report.results[0]["errors"], ["ERR_OUT_OF_SCOPE"])
        self.assertFalse(report.results[0]["stored"])
        self.assert_no_spoilers(report.to_dict())
        import_patches(self.store, self.run_id, [self.patch()])
        visible = self.cli("query-report", "--run-id", self.run_id)
        self.assertEqual(len(visible["patches"]), 1)
        self.assert_no_spoilers(visible)
        self.assertEqual(self.cli("query-report", "--run-id", self.run_id, "--keyword", SECRET)["patches"], [])
        denied = self.cli("query-report", "--run-id", self.run_id, "--node-id",
                          self.by_id["b-shared"]["node_id"], expected=1)
        self.assertEqual(denied, {"error": "ERR_OUT_OF_SCOPE"})

    def test_deterministic_guards_reject_without_persistence(self):
        self.grant_a()
        cases = [
            ({"book_sha256": "0" * 64, "node_id": "missing"}, "ERR_BOOK_HASH_MISMATCH"),
            ({"node_id": "missing"}, "ERR_NODE_NOT_FOUND"),
            ({"old_text_sha256": "0" * 64}, "ERR_OLD_TEXT_HASH_MISMATCH"),
            ({"new_text": "以下是修正後的內容：這是一段說明。"}, "ERR_AI_CHATTER_DETECTED"),
            ({"new_text": "完全重寫這個段落，與原書內容毫無關係。"}, "ERR_EXCESSIVE_REWRITE"),
            ({"new_text": PLAIN.replace("這", "这")}, "ERR_SCRIPT_MISMATCH"),
            ({"new_text": PLAIN.replace("「", "“").replace("」", "”")}, "ERR_QUOTE_STYLE_BROKEN"),
            ({"new_text": PLAIN.replace("」", "「")}, "ERR_QUOTE_STYLE_BROKEN"),
        ]
        for changes, error in cases:
            with self.subTest(error=error):
                report = import_patches(self.store, self.run_id, [self.patch(**changes)])
                self.assertEqual(report.results[0]["errors"], [error])
                self.assertEqual(report.imported_count, 0)
                self.assert_no_spoilers(report.to_dict())
        self.assertEqual(self.store.query_report(self.run_id)["patches"], [])

    def test_chinese_target_language_and_translation_retention(self):
        # v1.1 checks actual new script, not paragraph Latin percentages or 80% retention.
        for op in ("replace_text", "insert_after"):
            for category in ("typo", "omission_restore", "proper_noun"):
                expected = "ERR_TARGET_LANGUAGE_MISMATCH" if op == "replace_text" else "ERR_FOREIGN_SCRIPT_INJECTED"
                self.assertEqual(_content_error(dict(op=op, category=category,
                    new_text="An entirely English replacement."), PLAIN, {}), expected)
        self.assertIsNone(_content_error(dict(op="replace_text", category="proper_noun", new_text="张晓明"), "张小明", {}))
        self.assertIsNone(_content_error(dict(op="replace_text", category="typo", new_text="cacheTimeout"), "cacheTiemout", {}))
        self.assertEqual(_content_error(dict(op="insert_after", category="omission_restore", new_text=RESTORED + " IV"),
                                       PLAIN, {}), "ERR_FOREIGN_SCRIPT_INJECTED")

    def test_insert_anchor_roles_are_checked_before_persistence(self):
        self.grant_a()
        for element in ("a-title", "a-footnote", "a-plain", "a-epigraph"):
            with self.subTest(element=element):
                result = import_patches(self.store, self.run_id, [self.patch(element,
                    patch_id=element, op="insert_after", category="omission_restore",
                    new_text=RESTORED)]).results[0]
                allowed = element == "a-plain"
                self.assertEqual(result["stored"], allowed)
                self.assertEqual(result["errors"], [] if allowed else ["ERR_NON_NARRATIVE_INSERT"])

    def test_quote_repairs_must_close_all_errors_or_preserve_outer_continuation(self):
        cases = (
            ("「『他讀過那封信。」", "「『他讀過那封信。』", "ERR_QUOTE_STYLE_BROKEN"),
            ("「『他讀過那封信。」", "「『他讀過那封信。』」", None),
            ("「他讀過那封信。", "「他讀過這封信。", None),
            ("“他讀過那封信。", "“他讀過這封信。", None),
            ("「他讀過那封信。", "『他讀過那封信。", "ERR_QUOTE_STYLE_BROKEN"),
            ("『他讀過那封信。", "『他讀過這封信。", None),
            ("「『他讀過那封信。", "「『他讀過這封信。", None),
        )
        for old, new, expected in cases:
            with self.subTest(old=old, new=new):
                from verist.guards import validate_quote_repair
                base = dict(node_id="synthetic", role="body", spine_index=0)
                result = validate_quote_repair([dict(base, raw_text=old)], [dict(base, raw_text=new)])
                self.assertEqual(None if result.accepted else "ERR_QUOTE_STYLE_BROKEN", expected)

    def test_fields_enums_and_patch_idempotency(self):
        self.grant_a()
        for changes, error in [({"op": "delete"}, "ERR_PATCH_OP"),
                               ({"category": "rewrite"}, "ERR_PATCH_CATEGORY"),
                               ({"verdict": "MAYBE"}, "ERR_PATCH_VERDICT"),
                               ({"run_id": "other"}, "ERR_RUN_ID_MISMATCH"),
                               ({"new_text": "bad\x00text"}, "ERR_PATCH_TEXT")]:
            with self.subTest(error=error):
                result = import_patches(self.store, self.run_id, [self.patch(**changes)])
                self.assertEqual(result.results[0]["errors"], [error])
        missing = self.patch()
        missing.pop("reason")
        self.assertEqual(import_patches(self.store, self.run_id, [missing]).results[0]["errors"],
                         ["ERR_PATCH_FIELDS"])
        self.assertEqual(import_patches(self.store, self.run_id, [self.patch()]).approved_count, 1)
        self.assertEqual(import_patches(self.store, self.run_id, [self.patch()]).approved_count, 1)
        conflict = import_patches(self.store, self.run_id, [self.patch(reason="另一個理由")])
        self.assertEqual(conflict.results[0]["errors"], ["ERR_PATCH_ID_CONFLICT"])
        self.assertEqual(len(self.store.approved_patches(self.run_id)), 1)

    def test_rejected_verdict_does_not_change_export(self):
        self.grant_a()
        result = import_patches(self.store, self.run_id, [self.patch(verdict="REJECTED_KEEP_ORIGINAL")])
        self.assertEqual(result.imported_count, 1)
        self.assertEqual(result.approved_count, 0)
        out = self.workspace / "rejected.epub"
        export_epub(self.store, self.run_id, "clean", out)
        self.assert_unchanged(out)

    def test_zip_slip_is_checked_before_any_xhtml_is_parsed(self):
        for name in ("../escape", "/absolute", "C:/drive", "dir\\escape", "dir/../escape"):
            with self.subTest(member=name):
                hostile = build_epub(self.root / "hostile.epub", extra_entries={name: b"bad"},
                                     overrides={SHARED_PATH: b"invalid XML"})
                with self.assertRaisesRegex(SecurityError, "^ERR_ZIP_MEMBER_PATH$"):
                    extract_epub(hostile)
        self.assertFalse((self.root / "escape").exists())

    def test_xxe_is_rejected_by_parser_and_epub_ingestion(self):
        private = self.root / "private.txt"
        private.write_text(SECRET, encoding="utf-8")
        payload = ('<?xml version="1.0"?><!DOCTYPE html [<!ENTITY leak SYSTEM "'
                   + private.as_uri() + '">]><html'
                   + xhtml('<p>&leak;</p>').decode().split('<html', 1)[1])
        payload = payload.encode()
        # The low-level parser never expands entities; the ingestion gate rejects them.
        tree = etree.fromstring(payload, create_safe_xml_parser())
        self.assertTrue(any(isinstance(n, etree._Entity) for n in tree.iter()))
        self.assertNotIn(SECRET.encode(), etree.tostring(tree))
        hostile = build_epub(self.root / "xxe.epub", overrides={SHARED_PATH: payload})
        with self.assertRaisesRegex(ValueError, "^ERR_UNSAFE_OR_INVALID_XML$") as caught:
            extract_epub(hostile)
        self.assert_no_spoilers(str(caught.exception))
        self.assertEqual(self.cli("init-run", "--zh", str(hostile), expected=1),
                         {"error": "ERR_UNSAFE_OR_INVALID_XML"})

    def test_standard_doctypes_and_safe_character_references(self):
        for declaration, root in [
            ('<!DOCTYPE html>', 'html'),
            ('<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" '
             '"http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">', 'html'),
            ('<!DOCTYPE ncx PUBLIC "-//NISO//DTD ncx 2005-1//EN" '
             '"http://www.daisy.org/z3986/2005/ncx-2005-1.dtd">', 'ncx'),
            ('<!DOCTYPE package PUBLIC "+//ISBN 0-9673008-1-9//DTD OEB 1.2 Package//EN" '
             '"http://openebook.org/dtds/oeb-1.2/oebpkg12.dtd">', 'package'),
        ]:
            with self.subTest(root=root, declaration=declaration):
                tree = _xml((declaration + f'<{root}>&amp;&lt;&gt;&quot;&apos;&#160;</{root}>').encode())
                self.assertEqual(tree.text, '&<>"\'\u00a0')
        with zipfile.ZipFile(self.source) as archive:
            self.assertIn(b'<!DOCTYPE html>', archive.read(SHARED_PATH))
            self.assertIn(b'-//W3C//DTD XHTML 1.1//EN', archive.read(SECRET_PATH))

    def test_internal_subsets_and_unresolved_entities_are_rejected(self):
        for xml in [
            '<!DOCTYPE html []><html/>',
            '<!DOCTYPE html [<!ENTITY harmless "text">]><html/>',
            '<!DOCTYPE html SYSTEM "https://invalid.example/external.dtd"><html>&xxe;</html>',
            '<html>&unknown;</html>',
        ]:
            for encoding in ('utf-8', 'utf-16', 'utf-32'):
                with self.subTest(xml=xml, encoding=encoding):
                    with self.assertRaisesRegex(ValueError, '^ERR_UNSAFE_OR_INVALID_XML$'):
                        _xml(xml.encode(encoding))

    def test_path_guards_source_protection_and_failed_export_is_atomic(self):
        with self.assertRaisesRegex(SecurityError, "ERR_PATH_TRAVERSAL"):
            ensure_within_root(self.workspace, "../escape.epub")
        with self.assertRaisesRegex(SecurityError, "ERR_PATH_OUTSIDE_WORKSPACE"):
            export_epub(self.store, self.run_id, "clean", self.root / "escape.epub")
        with self.assertRaisesRegex(ValueError, "ERR_RESERVED_OUTPUT"):
            export_epub(self.store, self.run_id, "clean", self.workspace / "verist.sqlite")
        inside = build_epub(self.workspace / "source.epub")
        run = init_run_from_epub(self.store, self.config, inside)
        original = inside.read_bytes()
        with self.assertRaisesRegex(ValueError, "ERR_SOURCE_READ_ONLY"):
            export_epub(self.store, run["run_id"], "clean", inside)
        self.assertEqual(inside.read_bytes(), original)
        self.grant_a()
        import_patches(self.store, self.run_id, [self.patch()])
        target = self.workspace / "existing.epub"
        target.write_bytes(b"previous output")
        self.source.write_bytes(self.source.read_bytes() + b"tampered")
        with self.assertRaisesRegex(ValueError, "ERR_BOOK_HASH_MISMATCH"):
            export_epub(self.store, self.run_id, "marked", target)
        self.assertEqual(target.read_bytes(), b"previous output")
        self.assertEqual(list(self.workspace.glob(".verist-*.epub")), [])

    def test_english_source_is_only_hashed_and_snapshots_are_immutable(self):
        english = self.root / "english.epub"
        english.write_bytes(b"opaque English source: must not be parsed or aligned")
        original = english.read_bytes()
        run = init_run_from_epub(self.store, self.config, self.source, english)
        self.assertEqual(run["en_sha256"], file_sha256(english))
        self.assertEqual(run["en_source_path"], str(english))
        self.assertEqual(english.read_bytes(), original)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "ERR_IMMUTABLE_SNAPSHOT"):
            with self.store._db:
                self.store._db.execute("UPDATE runs SET zh_sha256=? WHERE run_id=?", ("0" * 64, self.run_id))

    def test_pause_states_persist_and_resume_without_touching_services(self):
        cases = [("PAUSED_EDITION_MISMATCH", {"zh_chapter_count": 3, "en_chapter_count": 8},
                  "continue_conservative"),
                 ("PAUSED_INSUFFICIENT_VRAM", {"free_vram_mb": 100, "estimated_vram_mb": 9200,
                                               "safety_buffer_mb": 1024}, "handoff_external_agent")]
        for reason, diagnostics, action in cases:
            with self.subTest(reason=reason):
                state = self.store.pause(self.run_id, reason, diagnostics)
                self.assertEqual(self.store.pause(self.run_id, reason, diagnostics), state)
                with Store(self.workspace) as reopened:
                    self.assertEqual(reopened.get_run(self.run_id)["status"], reason)
                    self.assertEqual(reopened.get_pause(self.run_id), state)
                    with self.assertRaisesRegex(ValueError, "ERR_RUN_PAUSED"):
                        export_epub(reopened, self.run_id, "clean", self.workspace / "paused.epub")
                    with self.assertRaisesRegex(ValueError, "ERR_RESUME_ACTION"):
                        reopened.resume(self.run_id, "invalid")
                    if reason == "PAUSED_EDITION_MISMATCH":
                        with self.assertRaisesRegex(ValueError, "ERR_NEW_RUN_REQUIRED"):
                            reopened.resume(self.run_id, "replace_english_source")
                    result = reopened.resume(self.run_id, action)
                    self.assertEqual(result["status"], "EXTRACTED")
                    self.assertIsNone(result["pause_state"])
                self.assertIsNone(self.store.get_pause(self.run_id))

    def test_cli_node_list_range_and_spine_grants(self):
        ids = [self.by_id[key]["node_id"] for key in ("a-title", "a-epigraph", "a-plain", "a-complex")]
        result = self.cli("grant-scope", "--run-id", self.run_id, "--nodes",
                          f"{ids[0]}..{ids[2]},{ids[3]}", "--label", "試閱")
        self.assertEqual(result["granted_count"], 4)
        self.assertTrue(all(self.store.is_authorized(self.run_id, node) for node in ids))
        self.assertFalse(self.store.is_authorized(self.run_id, self.by_id["b-shared"]["node_id"]))
        result = self.cli("grant-scope", "--run-id", self.run_id, "--spine-indices", "1..1,2")
        self.assertEqual(result["granted_count"], 3)

    def test_cli_end_to_end_module_and_installed_entrypoint(self):
        env = {**os.environ, "PYTHONIOENCODING": "ascii", "PYTHONDONTWRITEBYTECODE": "1",
               "PYTHONPATH": str(ROOT / "src"), "TEMP": str(self.root), "TMP": str(self.root)}

        def invoke(*args, expected=0, prefix=None):
            command = [*(prefix or [sys.executable, "-m", "verist.cli"]), *args,
                       "--config", str(self.config_path), "--workspace", str(self.root / "cli-work"), "--json"]
            result = subprocess.run(command, cwd=self.root, env=env, capture_output=True,
                                    encoding="utf-8", timeout=20)
            self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
            self.assert_no_spoilers(result.stdout + result.stderr)
            if args[0] == "query-report":
                self.assertIn(CORRECTED, result.stdout)
                self.assertNotIn("\\u9019", result.stdout)
            return json.loads(result.stdout or result.stderr)

        run = invoke("init-run", "--zh", str(self.source), "--en", str(self.source))
        rid = run["run_id"]
        self.assertEqual(run["en_sha256"], run["zh_sha256"])
        self.assertEqual(len(invoke("inspect-structure", "--run-id", rid)["spine"]), 3)
        ids = [n["node_id"] for n in self.a_nodes]
        invoke("grant-scope", "--run-id", rid, "--nodes", ",".join(ids))
        items = [self.patch(run_id=rid), self.patch("a-complex", run_id=rid, patch_id="p_002",
                  op="insert_after", category="omission_restore", new_text=RESTORED)]
        package = self.root / "patches.json"
        package.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        self.assertEqual(invoke("import-patches", "--run-id", rid, "--file", str(package))["approved_count"], 1)
        invoke("resolve-patch", "--run-id", rid, "--patch-id", "p_002", "--decision", "APPROVE")
        for mode in ("marked", "clean"):
            output = self.root / "cli-work" / f"{mode}.epub"
            invoke("export-epub", "--run-id", rid, "--mode", mode, "--out", str(output))
            self.assert_unchanged(output, [SHARED_PATH])
        self.assertEqual(len(invoke("query-report", "--run-id", rid, "--node-id", ids[2],
                                    "--keyword", "明朗")["patches"]), 1)
        package.write_text(json.dumps([self.patch("b-shared", run_id=rid, new_text=SECRET)]), encoding="utf-8")
        denied = invoke("import-patches", "--run-id", rid, "--file", str(package), expected=1)
        self.assertEqual(denied["results"][0]["errors"], ["ERR_OUT_OF_SCOPE"])
        entry = next(e for e in importlib.metadata.entry_points(group="console_scripts") if e.name == "verist")
        self.assertEqual(entry.value, "verist.cli:main")
        self.assertIs(entry.load(), main)
        executable = Path(sys.executable).with_name("verist.exe" if os.name == "nt" else "verist")
        self.assertTrue(executable.is_file(), "Expected installed project console entry point")
        self.assertEqual(invoke("inspect-structure", "--run-id", rid, prefix=[str(executable)])["run_id"], rid)

    def test_cli_errors_do_not_echo_inputs_or_tracebacks(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as caught:
                main(["export-epub", "--run-id", self.run_id, "--mode", SECRET,
                      "--out", SECRET_TITLE, "--json"])
        self.assertEqual(caught.exception.code, 2)
        self.assert_no_spoilers(stderr.getvalue())
        self.assertEqual(json.loads(stderr.getvalue()), {"error": "ERR_ARGUMENTS"})
        package = self.root / "invalid.json"
        package.write_text(SECRET + SECRET_TITLE, encoding="utf-8")
        result = self.cli("import-patches", "--run-id", self.run_id, "--file", str(package), expected=1)
        self.assertEqual(result, {"error": "ERR_INVALID_INPUT"})
        self.assertNotIn("Traceback", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
