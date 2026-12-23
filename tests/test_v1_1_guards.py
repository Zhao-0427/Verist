"""Phase 1a: synthetic, copyright-free guard cases and official UCD oracle.

No original books, stores, models, network calls, or formal workspaces are used.
The optional exhaustive oracle reads only the three pinned local UCD files.
"""

import ast
from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch
import hashlib
from pathlib import Path
import unittest

from verist import guards as g
from verist import unicode_scripts as u


ROOT = Path(__file__).resolve().parents[1]
UCD = ROOT / ".runtime" / "ucd-16.0.0"
HASHES = {
    "Scripts.txt": "9e88f0a677df47311106340be8ede2ecdacd9c1c931831218d2be6d5508e0039",
    "ScriptExtensions.txt": "049117ce26b9769fe2749b06eef51a50a89faef4a97764dd2d81daa715980700",
    "PropertyValueAliases.txt": "440fd3e5460b9bfe31da67b6f923992e1989d31fe2ed91e091c4b8f8e2620bf9",
}


def nodes(*texts, spine=0, role="body"):
    return [{"node_id": f"n{i}", "raw_text": text, "role": role, "spine_index": spine}
            for i, text in enumerate(texts)]


def changed(original, **replacements):
    return [dict(n, raw_text=replacements.get(n["node_id"], n["raw_text"])) for n in original]


class UnicodeTests(unittest.TestCase):
    def test_version_aliases_and_key_boundaries(self):
        self.assertEqual(u.UNICODE_VERSION, "16.0.0")
        for ch, expected in (("汉", "Hani"), ("a", "Latn"), ("а", "Cyrl"),
                             ("あ", "Hira"), ("カ", "Kana"), ("。", "Zyyy"),
                             ("\u0301", "Zinh"), ("\u0378", "Zzzz"),
                             ("\ud800", "Zzzz"), ("\U0010ffff", "Zzzz"),
                             ("\U0001e5d0", "Onao")):
            with self.subTest(cp=f"U+{ord(ch):04X}"):
                self.assertEqual(u.script(ch), expected)
                self.assertEqual(u.script(ord(ch)), expected)
        self.assertEqual(u.script_long_name("Hani"), "Han")
        self.assertEqual(u.script_long_name("Zzzz"), "Unknown")
        with self.assertRaises(KeyError):
            u.script_long_name("Han")

    def test_exact_scx_not_union_with_script(self):
        self.assertEqual(u.script("ー"), "Zyyy")
        self.assertEqual(u.script_extensions("ー"), frozenset({"Hira", "Kana"}))
        self.assertNotIn("Zyyy", u.script_extensions("·"))
        self.assertIn("Hani", u.script_extensions("·"))
        self.assertEqual(u.script_extensions("a"), frozenset({"Latn"}))
        self.assertEqual(u.script_extensions(0x10FFFF), frozenset({"Zzzz"}))

    def test_input_contract(self):
        for fn in (u.script, u.script_extensions):
            for value in ("", "ab", -1, 0x110000):
                with self.subTest(fn=fn.__name__, value=value), self.assertRaises(ValueError):
                    fn(value)
            for value in (None, True, 3.0, b"a"):
                with self.subTest(fn=fn.__name__, value=value), self.assertRaises(TypeError):
                    fn(value)

    @unittest.skipUnless(UCD.is_dir(), "local Unicode 16.0.0 UCD directory is absent")
    def test_all_1114112_codepoints_against_independent_ucd_oracle(self):
        # Independent direct, dense expansion: no bisect or module range data.
        # If the directory exists but is incomplete/corrupt this FAILS, not skips.
        for name, digest in HASHES.items():
            self.assertEqual(hashlib.sha256((UCD / name).read_bytes()).hexdigest(), digest, name)
        aliases = {}
        for line in (UCD / "PropertyValueAliases.txt").read_text(encoding="utf-8").splitlines():
            fields = [s.strip() for s in line.split("#", 1)[0].split(";")]
            if fields[0] == "sc":
                for alias in fields[1:]:
                    aliases[alias] = fields[1]
        expected_scripts = ["Zzzz"] * 0x110000
        expected_extensions = {}
        for name in ("Scripts.txt", "ScriptExtensions.txt"):
            for line in (UCD / name).read_text(encoding="utf-8").splitlines():
                payload = line.partition("#")[0].strip()
                if not payload:
                    continue
                span, value = map(str.strip, payload.split(";"))
                ends = span.split("..")
                lo, hi = int(ends[0], 16), int(ends[-1], 16)
                if name == "Scripts.txt":
                    expected_scripts[lo:hi + 1] = [aliases[value]] * (hi - lo + 1)
                else:
                    values = frozenset(aliases[s] for s in value.split())
                    for cp in range(lo, hi + 1):
                        expected_extensions[cp] = values
        singletons = {s: frozenset({s}) for s in set(expected_scripts)}
        for cp in range(0x110000):
            expected = expected_scripts[cp]
            actual = u.script(cp)
            if actual != expected:
                self.fail(f"Script mismatch at U+{cp:06X}: {actual} != {expected}")
            expected_scx = expected_extensions.get(cp, singletons[expected])
            if u.script_extensions(cp) != expected_scx:
                self.fail(f"Script_Extensions mismatch at U+{cp:06X}")


class DiffTests(unittest.TestCase):
    def test_replacement_counts_both_sides_and_codepoint_coordinates(self):
        sig = g.compute_diff_signature("甲😀乙丙", "甲😀丁戊丙")
        self.assertEqual((sig.deleted_chars, sig.inserted_chars, sig.hunk_count), (1, 2, 1))
        self.assertEqual(sig.edit_spans, ((2, 3),))
        self.assertEqual(sig.new_edit_spans, ((2, 4),))
        self.assertEqual(sig.deleted_fragments, ("乙",))
        self.assertEqual(sig.added_fragments, ("丁戊",))

    def test_explicit_snapshot_edits_and_validation(self):
        old, new = "甲乙丙丁", "甲戊丙己"
        edits = (g.TextEdit(1, 2, "戊"), g.TextEdit(3, 4, "己"))
        sig = g.compute_diff_signature(old, new, edits=edits)
        self.assertEqual(sig.hunk_count, 2)
        self.assertTrue(sig.explicit_coordinates)
        for invalid in ((g.TextEdit(2, 5, "X"),), (g.TextEdit(1, 2, "戊"),),
                        (g.TextEdit(1, 3, "戊"), g.TextEdit(2, 3, "己")),
                        (g.TextEdit(-1, 1, "戊"),), (g.TextEdit(True, 2, "戊"),)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                g.compute_diff_signature(old, new, edits=invalid)
        with self.assertRaises(FrozenInstanceError):
            sig.hunk_count = 9

    def test_addition_cannot_self_attest_semantic_evidence(self):
        sig = g.compute_diff_signature("Alpha 甲", "Alpha 甲。他走进了院子。", op="replace_text")
        self.assertTrue(sig.has_unexplained_addition)
        self.assertFalse(sig.is_atomic_candidate)
        self.assertFalse(hasattr(sig, "verified_source_anchor"))
        self.assertTrue(g.compute_diff_signature("张小明", "张晓明").is_atomic_candidate)
        self.assertTrue(g.compute_diff_signature("cacheTiemout", "cacheTimeout").is_atomic_candidate)

    def test_quote_paragraph_and_inline_boundaries(self):
        for old, new, field in (("甲", "「甲」", "quote_tokens_changed"),
                                ("甲\n乙", "甲乙", "paragraph_boundaries_changed"),
                                ("<i>甲</i>", "<b>甲</b>", "inline_boundaries_changed")):
            with self.subTest(field=field):
                sig = g.compute_diff_signature(old, new)
                self.assertTrue(getattr(sig, field))
                self.assertFalse(sig.is_atomic_candidate)
        self.assertFalse(g.compute_diff_signature("can't", "can’t").quote_tokens_changed)


class SlotTests(unittest.TestCase):
    def test_r04_dialogue_local_replacement_even_with_unclosed_outer(self):
        for old, new in (("「天汽转凉。", "「天气转凉。"),
                         ("「天气凉了。", "「天气转凉了。"),
                         ("『天汽转凉。』」", "『天气转凉。』」"),
                         ("「他说：『天汽转凉。", "「他说：『天气转凉。")):
            with self.subTest(old=old):
                self.assertTrue(g.check_quote_slot_invariance(old, new).exempt)

    def test_cross_slot_movement_with_unchanged_quote_sequence(self):
        old, new = "「风停了。」灯亮了。", "「风停了。灯亮了。」"
        self.assertFalse(g.compute_diff_signature(old, new).quote_tokens_changed)
        result = g.check_quote_slot_invariance(old, new)
        self.assertFalse(result.exempt)
        self.assertIn(g.CROSS_SLOT_EDIT, result.reason_codes)

    def test_cross_slot_movement_explicit_delete_insert(self):
        old, new = "「甲乙」丙丁", "「甲乙丙」丁"
        result = g.check_quote_slot_invariance(old, new,
                    edits=(g.TextEdit(3, 3, "丙"), g.TextEdit(4, 5, "")))
        self.assertFalse(result.exempt)

    def test_repeated_phrase_requires_explicit_unambiguous_location(self):
        result = g.check_quote_slot_invariance("「风风停了。」", "「风停了。」")
        self.assertFalse(result.exempt)
        self.assertIn(g.AMBIGUOUS_EDIT, result.reason_codes)
        self.assertTrue(g.check_quote_slot_invariance("「风风停了。」", "「风停了。」",
                        edits=(g.TextEdit(1, 2, ""),)).exempt)

    def test_narrative_pronouns_names_and_attribution_are_protected(self):
        for old, new, names in (("他望着门。", "她望着门。", ()),
                                 ("张三望着门。", "张四望着门。", ("张三",)),
                                 ("他说：「风停了。」", "他问：「风停了。」", ()),
                                 ("天晴了，他低声：「走吧。」", "天晴了，他高声：「走吧。」", ())):
            with self.subTest(old=old):
                result = g.check_quote_slot_invariance(old, new, protected_names=names)
                self.assertFalse(result.exempt)
                self.assertIn(g.ATTRIBUTION_CHANGED, result.reason_codes)
        self.assertTrue(g.check_quote_slot_invariance("「他己走了。」", "「他已走了。」").exempt)
        self.assertTrue(g.check_quote_slot_invariance("天汽转凉了。", "天气转凉了。").exempt)

    def test_apostrophes_inline_tags_and_paragraph_identity(self):
        self.assertTrue(g.check_quote_slot_invariance("「don't wiat.」", "「don't wait.」").exempt)
        for old, new in (("「甲」\n乙", "「甲」乙\n"),
                         ("「<i>天汽</i>。」", "「<i>天气。</i>」"),
                         ("「甲」", "“甲”")):
            with self.subTest(old=old):
                self.assertFalse(g.check_quote_slot_invariance(old, new).exempt)

    def test_large_slot_rewrite_does_not_gain_exemption(self):
        self.assertFalse(g.check_quote_slot_invariance("「甲乙丙丁戊己。」", "「天地山川日月。」").exempt)


class QuoteStreamTests(unittest.TestCase):
    def test_q01_q02_double_outer_closer_recovers_only_inner(self):
        for text in ("「『甲」」", "“‘甲””"):
            with self.subTest(text=text):
                result, = g.scan_quote_stream(nodes(text))
                self.assertEqual(result.reason_codes, (g.MISMATCHED_QUOTE,))
                self.assertEqual(result.unmatched_count, 1)
                self.assertEqual(result.exit_state.stack, ())
                self.assertIsNone(result.exit_state.component_id)
        deeper, = g.scan_quote_stream(nodes("“「『甲」」"))
        self.assertEqual(deeper.exit_state.stack, ("“",))

    def test_q05_next_quote_token_preserves_error_without_distance_limit(self):
        for middle in [" ", "It's", "don’t"] + ["乙"*n for n in (1, 14, 26, 32, 36, 256)]:
            for text in ("「『甲」"+middle+"」", "“‘甲”"+middle+"”"):
                with self.subTest(text=text):
                    result, = g.scan_quote_stream(nodes(text))
                    self.assertEqual(result.reason_codes, (g.MISMATCHED_QUOTE,))
                    self.assertEqual(result.unmatched_count, 1)
                    self.assertEqual(result.exit_state.stack, ())
                    self.assertIsNone(result.exit_state.component_id)

    def test_q05_q06_recovery_requires_local_next_known_pair(self):
        for text in ("「『甲」", "「『甲」『乙』」", "「‘甲」」", "「『甲””",
                     *("「『甲」"+middle+"」" for middle in
                       ("”", "’", "'", '"', "\r", "\n", "\r\n", "\x85", "\u2028", "\u2029"))):
            with self.subTest(text=text):
                first, _ = g.scan_quote_stream(nodes(text, "」"))
                self.assertEqual(first.exit_state.stack, tuple(text[:2]))
        unknown, = g.scan_quote_stream(nodes("「『甲」」"), entry_state="UNKNOWN")
        self.assertTrue(unknown.depends_on_unknown)
        self.assertEqual(unknown.exit_state.stack, ("「", "『"))

    def test_recovery_distinguishes_competing_closers_and_independent_dialogue(self):
        for middle in ("", "乙"):
            old = nodes("「『甲」"+middle+"」", "「对话。」", "丙』」")
            new = changed(old, n0="「『甲』"+middle+"」")
            self.assertEqual(g.validate_quote_repair(old, new).reason_codes, (g.BOUNDARY_CHANGED,))
            old[2]["raw_text"] = "「『独立。』」"
            new = changed(old, n0="「『甲』"+middle+"」")
            self.assertTrue(g.validate_quote_repair(old, new).accepted)
            self.assertTrue(g.validate_quote_repair(old, new, has_following_scope_gap=True).depends_on_unknown)
            old[2]["scope_gap_before"] = new[2]["scope_gap_before"] = True
            self.assertTrue(g.validate_quote_repair(old, new).depends_on_unknown)

    def test_q08_q09_partial_and_artificial_boundary(self):
        old = nodes("「『甲」」「乙", "「『丙」」")
        partial = g.validate_quote_repair(old, changed(old, n0="「『甲』」「乙"))
        self.assertFalse(partial.accepted)
        self.assertEqual(partial.reason_codes, (g.PARTIAL_QUOTE_REPAIR,))
        self.assertEqual((partial.before_unbalanced, partial.after_unbalanced), (2, 1))
        old = nodes("「『甲」", "乙』」")
        split = g.validate_quote_repair(old, changed(old, n0="「『甲」」"))
        self.assertFalse(split.accepted)
        self.assertEqual(split.after_unbalanced, 3)

    def test_recovery_cannot_reassign_unprefixed_following_paragraph(self):
        old = nodes("「『甲」」", "乙」")
        result = g.validate_quote_repair(old, changed(old, n0="「『甲』"))
        self.assertFalse(result.accepted)
        self.assertEqual(result.after_unbalanced, 0)
        self.assertEqual(result.reason_codes, (g.BOUNDARY_CHANGED,))

    def test_local_closure_ignores_distant_errors_and_serial_shifts(self):
        old = nodes("孤立的闭引。」", "普通段落。", "「第一段。", "「最后一段。」", "远端闭引。」")
        new = changed(old, n2="「第一段。」")
        before, after = g.scan_quote_stream(old), g.scan_quote_stream(new)
        self.assertNotEqual(before[4].component_id, after[4].component_id)
        result = g.validate_quote_repair(old, new)
        self.assertEqual(result.reason_codes, (g.BOUNDARY_CHANGED,))
        self.assertEqual((result.before_unbalanced, result.after_unbalanced), (0, 0))
        local = nodes("孤立的闭引。」", "「真正缺闭。")
        self.assertTrue(g.validate_quote_repair(local, changed(local, n1="「真正缺闭。」")).accepted)
        # Even if an outside analysis is corrupted without changing its ID,
        # the distant-node invariant must reject it.
        corrupt = list(after)
        corrupt[4] = replace(corrupt[4], unmatched_count=0, reason_codes=())
        with patch.object(g, "scan_quote_stream", side_effect=[before, tuple(corrupt)]):
            self.assertEqual(g.validate_quote_repair(old, new).reason_codes, (g.UNBALANCED_QUOTES,))
        partial = nodes("孤立的闭引。」", "「甲『乙“丙")
        result = g.validate_quote_repair(partial, changed(partial, n1="「甲『乙“丙”』"))
        self.assertEqual(result.reason_codes, (g.PARTIAL_QUOTE_REPAIR,))
        self.assertEqual((result.before_unbalanced, result.after_unbalanced), (3, 1))

    def test_traditional_continuation_and_component_identity(self):
        stream = g.scan_quote_stream(nodes("「第一段说到这里。", "「第二段仍在说。", "「最后结束。」"))
        self.assertFalse(stream[0].continued)
        self.assertTrue(stream[1].continued)
        self.assertTrue(stream[2].continued)
        self.assertEqual(stream[1].entry_state.stack, ("「",))
        self.assertEqual(stream[-1].exit_state.stack, ())
        self.assertEqual(len({n.component_id for n in stream}), 1)
        self.assertEqual(sum(n.unmatched_count for n in stream), 0)

    def test_nested_continuation_for_both_styles(self):
        for texts in (("「他说『第一段。", "「『第二段。』」"),
                      ("“他说‘第一段。", "“‘第二段。’”")):
            with self.subTest(texts=texts):
                stream = g.scan_quote_stream(nodes(*texts))
                self.assertEqual(stream[0].exit_state.stack, tuple(texts[0][i] for i in (0, 3)))
                self.assertEqual(stream[-1].exit_state.stack, ())
                self.assertTrue(stream[-1].continued)
                self.assertEqual(sum(n.unmatched_count for n in stream), 0)

    def test_english_apostrophes_are_not_boundaries_straight_quotes_ambiguous(self):
        stream = g.scan_quote_stream(nodes("「It's fine; don’t worry.」"))
        self.assertEqual(stream[0].unmatched_count, 0)
        result = g.scan_quote_stream(nodes('"synthetic quote"'))[0]
        self.assertIn(g.STRAIGHT_QUOTE_AMBIGUITY, result.reason_codes)

    def test_unknown_entry_does_not_invent_unmatched_closer(self):
        stream = g.scan_quote_stream(nodes("天汽转凉了。」"), entry_state="UNKNOWN")
        self.assertTrue(stream[0].depends_on_unknown)
        self.assertTrue(stream[0].exit_state.unknown)
        self.assertNotIn(g.UNMATCHED_CLOSER, stream[0].reason_codes)
        self.assertIn(g.UNMATCHED_CLOSER, g.scan_quote_stream(nodes("天气转凉了。」"))[0].reason_codes)

    def test_unknown_entry_slot_edit_allowed_boundary_edit_blocked(self):
        old = nodes("天汽转凉了。」")
        good = g.validate_quote_repair(old, changed(old, n0="天气转凉了。」"), entry_state="UNKNOWN")
        self.assertTrue(good.accepted)
        bad = g.validate_quote_repair(old, changed(old, n0="天汽转凉了。"), entry_state="UNKNOWN")
        self.assertFalse(bad.accepted)
        self.assertIn(g.UNKNOWN_QUOTE_CONTEXT, bad.reason_codes)

    def test_following_gap_propagates_only_to_open_component(self):
        old = nodes("「天汽转凉了。", "「我们明天再走。")
        stream = g.scan_quote_stream(old, has_following_scope_gap=True)
        self.assertTrue(all(n.depends_on_unknown for n in stream))
        self.assertEqual(sum(n.unmatched_count for n in stream), 0)
        self.assertTrue(g.validate_quote_repair(old, changed(old, n0="「天气转凉了。"),
                                               has_following_scope_gap=True).accepted)
        result = g.validate_quote_repair(old, changed(old, n1="「我们明天再走。」"),
                                         has_following_scope_gap=True)
        self.assertFalse(result.accepted)
        self.assertIn(g.UNKNOWN_QUOTE_CONTEXT, result.reason_codes)
        closed = g.scan_quote_stream(nodes("「已经结束。」"), has_following_scope_gap=True)
        self.assertFalse(closed[0].depends_on_unknown)

    def test_following_gap_cannot_hide_new_opening_in_earlier_node(self):
        old = nodes("天气转凉了。", "明天再出发。")
        result = g.validate_quote_repair(old, changed(old, n0="「天气转凉了。"),
                                         has_following_scope_gap=True)
        self.assertFalse(result.accepted)
        self.assertIn(g.UNKNOWN_QUOTE_CONTEXT, result.reason_codes)

    def test_spine_heading_and_explicit_scope_breaks(self):
        for boundary in ("spine", "heading", "gap"):
            book = nodes("「未结束。", "结束。」")
            if boundary == "spine":
                book[1]["spine_index"] = 1
            elif boundary == "heading":
                book[1]["role"] = "heading"
            else:
                book[1]["scope_gap_before"] = True
            stream = g.scan_quote_stream(book)
            self.assertFalse(stream[1].continued)
            if boundary == "gap":
                self.assertTrue(stream[0].depends_on_unknown)
                self.assertTrue(stream[1].entry_state.unknown)
            else:
                self.assertIn(g.UNBALANCED_QUOTES, stream[0].reason_codes)
                self.assertIn(g.UNMATCHED_CLOSER, stream[1].reason_codes)

    def test_f09_partial_repair_and_complete_repair(self):
        old = nodes("「甲『乙“丙")
        partial = g.validate_quote_repair(old, changed(old, n0="「甲『乙“丙”』"))
        self.assertEqual((partial.before_unbalanced, partial.after_unbalanced), (3, 1))
        self.assertFalse(partial.accepted)
        self.assertIn(g.PARTIAL_QUOTE_REPAIR, partial.reason_codes)
        self.assertTrue(g.validate_quote_repair(old, changed(old, n0="「甲『乙“丙”』」")).accepted)

    def test_minimal_missing_closer_has_structural_path(self):
        old = nodes("「天气很好。")
        self.assertTrue(g.validate_quote_repair(old, changed(old, n0="「天气很好。」")).accepted)

    def test_legal_continuation_cannot_be_sealed_early(self):
        old = nodes("「第一段。", "「最后一段。」")
        result = g.validate_quote_repair(old, changed(old, n0="「第一段。」"))
        self.assertFalse(result.accepted)
        self.assertIn(g.BOUNDARY_CHANGED, result.reason_codes)

    def test_cross_slot_and_speaker_changes_not_approved_by_balanced_stack(self):
        for old, new in (("「风停了。」灯亮了。", "「风停了。灯亮了。」"),
                         ("他说：「好。」", "她说：「好。」")):
            book = nodes(old)
            self.assertFalse(g.validate_quote_repair(book, changed(book, n0=new)).accepted)

    def test_duplicate_nodes_and_scope_mutation_rejected(self):
        book = nodes("甲", "乙")
        book[1]["node_id"] = "n0"
        with self.assertRaises(ValueError):
            g.scan_quote_stream(book)
        original = nodes("甲")
        modified = [dict(original[0], spine_index=2)]
        self.assertIn(g.SCOPE_CHANGED, g.validate_quote_repair(original, modified).reason_codes)


class RoleTests(unittest.TestCase):
    def test_r09_bilingual_glossary_body_p_is_not_narrative(self):
        book = nodes("Alpha 甲词", "Beta 乙词", "Gamma 丙词")
        profiles = g.profile_region_roles(book, features_by_node={n["node_id"]: {"tag": "p"} for n in book})
        self.assertTrue(all(p.functional_role == "glossary_list" for p in profiles))
        self.assertTrue(all(not p.narrative_positive_evidence for p in profiles))
        sig = g.compute_diff_signature(book[0]["raw_text"], "Alpha 甲词。他随后推门走了出去。")
        self.assertTrue(sig.has_unexplained_addition)

    def test_chinese_definition_entries(self):
        profiles = g.profile_region_roles(nodes("晨星：黎明时可见的星。", "晚星：傍晚可见的星。", "北星：北方的一颗星。"))
        self.assertTrue(all(p.functional_role == "glossary_list" for p in profiles))

    def test_toc_and_link_dense_navigation(self):
        for book, features in ((nodes("1. 起点 1", "2. 路途 12", "3. 终点 24"), {}),
                                (nodes("起点", "路途", "终点"), {f"n{i}": {"link_density": 0.9,
                                 "ancestors": ["ul", "li"]} for i in range(3)})):
            profiles = g.profile_region_roles(book, features_by_node=features)
            self.assertTrue(all(p.functional_role == "toc_index" for p in profiles))
            self.assertTrue(all(not p.narrative_positive_evidence for p in profiles))

    def test_copyright_and_publication_metadata(self):
        profiles = g.profile_region_roles(nodes("版权所有，禁止复制。", "出版单位：合成出版社", "ISBN 000-0-0000，版次 1"))
        self.assertTrue(all(p.functional_role == "frontmatter_meta" for p in profiles))
        self.assertTrue(all(not p.narrative_positive_evidence for p in profiles))

    def test_continuous_chinese_narrative_positive_evidence(self):
        book = nodes("他推开院门，望见远处的树影，随后慢慢走到了桥边。",
                     "她听见门外传来轻轻的脚步声，于是放下书本走到窗前。",
                     "我们沿着小路继续向前，直到暮色落下才回到安静的屋里。")
        profiles = g.profile_region_roles(book)
        self.assertTrue(all(p.functional_role == "narrative_body" for p in profiles))
        self.assertTrue(all(p.narrative_positive_evidence for p in profiles))

    def test_foreign_names_do_not_turn_real_narrative_into_bilingual_entries(self):
        book = nodes("Alice 她推开院门，望见远处的树影，随后慢慢走到了桥边。",
                     "Bob 他听见门外传来轻轻的脚步声，于是放下书本走到窗前。")
        self.assertTrue(all(p.narrative_positive_evidence for p in g.profile_region_roles(book)))

    def test_plain_p_body_or_single_short_line_does_not_prove_narrative(self):
        for book in (nodes("这是一行普通文字"), nodes("Alpha"), nodes("甲", "乙", "丙")):
            profiles = g.profile_region_roles(book, features_by_node={"n0": {"tag": "p"}})
            self.assertTrue(all(not p.narrative_positive_evidence for p in profiles))

    def test_mixed_block_profiles_remain_local(self):
        book = nodes("Alpha 甲词", "Beta 乙词",
                     "他推开院门，望见远处的树影，随后慢慢走到了桥边。",
                     "她听见门外传来轻轻的脚步声，于是放下书本走到窗前。")
        profiles = g.profile_region_roles(book)
        self.assertEqual([p.functional_role for p in profiles],
                         ["glossary_list", "glossary_list", "narrative_body", "narrative_body"])

    def test_strong_roles_and_neighborhood_boundaries(self):
        for role in ("heading", "footnote", "caption", "epigraph"):
            self.assertEqual(g.profile_region_roles(nodes("合成短行", role=role))[0].functional_role, role)
        book = nodes("目录", "起点", "路途")
        book[0]["role"] = "heading"
        self.assertEqual(g.profile_region_roles(book)[1].functional_role, "toc_index")
        book[2]["spine_index"] = 1
        self.assertEqual(g.profile_region_roles(book)[2].functional_role, "unknown")

    def test_same_source_signals_not_double_counted(self):
        book = nodes("Alpha 甲词", "Beta 乙词")
        profiles = g.profile_region_roles(book, features_by_node={"n0": {"ancestors": ["ul", "li", "table", "td"]}})
        self.assertEqual(profiles[0].signals.count("html_list_or_table"), 1)
        self.assertEqual(len(profiles[0].signals), len(set(profiles[0].signals)))


class ScriptPolicyTests(unittest.TestCase):
    def test_r02_cyrillic_contamination_not_diluted_by_han(self):
        for old, new in (("天气晴朗。", "天气晴朗，а。"),
                         ("dataKey", "dаtaKey"),
                         ("中文" * 200 + "。", "中文" * 200 + "，а。")):
            with self.subTest(length=len(old)):
                result = g.check_incremental_scripts(old, new)
                self.assertFalse(result.allowed)
                self.assertIn(0x0430, result.offending_codepoints)
                self.assertIn(g.UNSUPPORTED_SCRIPT, result.reason_codes)

    def test_f07_whole_chinese_replaced_by_english(self):
        old, new = "他推开门，随后走到了院子里。", "He opened the door and entered the yard."
        result = g.check_incremental_scripts(old, new, allowed_terms=(new,))
        self.assertFalse(result.allowed)
        self.assertIn(g.FOREIGN_REWRITE, result.reason_codes)

    def test_r05_short_name_and_original_english_key_microfix(self):
        for old, new in (("张小明", "张晓明"), ("cacheTiemout", "cacheTimeout"),
                         ("configuraionKey", "configurationKey"),
                         ("现有 cacheTiemout 键。", "现有 cacheTimeout 键。")):
            with self.subTest(old=old):
                self.assertTrue(g.check_incremental_scripts(old, new).allowed)

    def test_foreign_terms_retained_and_only_bound_term_can_authorize(self):
        self.assertTrue(g.check_incremental_scripts("旧词 Москва，天汽晴朗。", "旧词 Москва，天气晴朗。").allowed)
        self.assertTrue(g.check_incremental_scripts("Москва", "Москаа").allowed)
        result = g.check_incremental_scripts("旧词 Москва，天气晴朗。", "旧词 Москва，天气晴朗，а。")
        self.assertFalse(result.allowed)
        self.assertFalse(g.check_incremental_scripts("longEnglishKey 中文", "longEnglishKey English").allowed)

    def test_explicit_allowed_terms_are_literal_and_not_script_wide(self):
        self.assertTrue(g.check_incremental_scripts("名称：", "名称：Alpha", allowed_terms=("Alpha",)).allowed)
        self.assertFalse(g.check_incremental_scripts("名称：", "名称：AlphaBeta", allowed_terms=("Alpha",)).allowed)
        self.assertFalse(g.check_incremental_scripts("名称：", "名称：Alpha а", allowed_terms=("Alpha",)).allowed)
        self.assertTrue(g.check_incremental_scripts("名称：", "名称：Москва", allowed_terms=("Москва",)).allowed)

    def test_common_punctuation_digits_vs_controls_invisibles_replacement(self):
        self.assertTrue(g.check_incremental_scripts("编号", "编号：123，完毕！").allowed)
        for ch in ("\x00", "\t", "\n", "\u200b", "\u202e", "\u034f", "\ufe0f", "\ufffd", "\ud800"):
            with self.subTest(cp=f"U+{ord(ch):04X}"):
                result = g.check_incremental_scripts("文字", "文" + ch + "字")
                self.assertFalse(result.allowed)
                self.assertIn(g.UNSAFE_CHARACTER, result.reason_codes)

    def test_middle_dot_only_chinese_name_context(self):
        self.assertTrue(g.check_incremental_scripts("阿明", "阿·明").allowed)
        for new in ("·阿明", "阿明·", "阿·а", "阿·ー"):
            with self.subTest(new=new):
                self.assertFalse(g.check_incremental_scripts("阿明", new).allowed)

    def test_kana_and_prolonged_mark_not_generic_chinese_punctuation(self):
        self.assertFalse(g.check_incremental_scripts("中文", "中文ー").allowed)
        self.assertFalse(g.check_incremental_scripts("中文", "中文カ").allowed)
        self.assertTrue(g.check_incremental_scripts("カ", "カー").allowed)
        self.assertTrue(g.check_incremental_scripts("名称：", "名称：カー", allowed_terms=("カー",)).allowed)
        self.assertTrue(g.check_incremental_scripts("かな", "かなー", baseline_scripts=("Hani", "Hira", "Kana")).allowed)

    def test_inherited_marks_follow_base_and_explicit_scx(self):
        self.assertTrue(g.check_incremental_scripts("cafe", "cafe\u0301").allowed)
        self.assertFalse(g.check_incremental_scripts("汉", "汉\u0301").allowed)
        self.assertFalse(g.check_incremental_scripts("", "\u0301").allowed)
        # U+0342 explicitly belongs only to Greek: Latin base must not grant it.
        self.assertFalse(g.check_incremental_scripts("a", "a\u0342").allowed)
        self.assertTrue(g.check_incremental_scripts("α", "α\u0342").allowed)

    def test_unchanged_legacy_characters_not_retroactively_cleaned(self):
        self.assertTrue(g.check_incremental_scripts("旧\u200b词与 а 字，天汽晴朗。", "旧\u200b词与 а 字，天气晴朗。").allowed)
        self.assertTrue(g.check_incremental_scripts("а", "а").allowed)

    def test_bad_evidence_and_baseline_codes_rejected(self):
        for baseline in (("Zyyy",), ("Han",), ()):
            with self.subTest(baseline=baseline), self.assertRaises((KeyError, ValueError)):
                g.check_incremental_scripts("甲", "乙", baseline_scripts=baseline)
        with self.assertRaises(ValueError):
            g.check_incremental_scripts("甲", "乙", allowed_terms=("",))


class DependencyTests(unittest.TestCase):
    def test_only_stdlib_and_unicode_scripts_imports(self):
        tree = ast.parse((ROOT / "src/verist/guards.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self.assertIn((node.level, node.module), {
                    (0, "dataclasses"), (0, "difflib"), (0, "collections.abc"),
                    (1, "unicode_scripts")})
            elif isinstance(node, ast.Import):
                self.assertTrue(all(alias.name in {"re", "unicodedata"} for alias in node.names))


if __name__ == "__main__":
    unittest.main()
