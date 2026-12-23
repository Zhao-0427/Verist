"""Read-only EPUB extraction and conservative, raw-entry-preserving export."""

from collections import Counter, defaultdict
from copy import copy
from html.entities import html5
import hashlib
import os
from pathlib import Path
import posixpath
import re
import tempfile
from urllib.parse import unquote, urlsplit
import uuid
import zipfile

from lxml import etree

from .security import SecurityError, create_safe_xml_parser, ensure_within_root, validate_zip_member_path


BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "li", "figcaption"}
HANT = set("這個們來時會說對為與國學體書無萬過還從實點開關見聽頭裡裏後發長東車門風雲龍馬鳥愛聲讓種經變動應當處總樣邊幾麼進遠連選識親難斷歸讀寫話問間" )
HANS = set("这个们来时会说对为与国学体书无万过还从实点开关见听头发长东车门风龙马鸟爱声让种经变动应当处总样边进远连选识亲难断归读写话问间")
# Shared forms cannot distinguish a script.
HANT, HANS = HANT - HANS, HANS - HANT


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def detect_script(text):
    traditional = sum(c in HANT for c in text)
    simplified = sum(c in HANS for c in text)
    total = traditional + simplified
    if total == 0:
        return "unknown"
    if traditional / total >= 0.95:
        return "zh-Hant"
    if simplified / total >= 0.95:
        return "zh-Hans"
    return "mixed"


def detect_quote_style(text):
    cleaned = re.sub(r"(?<=[A-Za-z])[‘’](?=[A-Za-z])", "", text)
    corner = sum(c in "「」『』" for c in cleaned)
    curly = sum(c in "“”‘’" for c in cleaned)
    total = corner + curly
    if total == 0:
        return "none"
    if corner / total >= 0.95:
        return "corner_brackets"
    if curly / total >= 0.95:
        return "curly_quotes"
    return "mixed"


def _local(element):
    return etree.QName(element).localname.lower() if isinstance(element.tag, str) else ""


def _prepare_xml(data):
    # Decode before scanning: declarations must also be rejected in UTF-16/32.
    if data.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        encoding = "utf-32"
    elif data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding = "utf-16"
    elif data.startswith(b"\x00\x00\x00<"):
        encoding = "utf-32-be"
    elif data.startswith(b"<\x00\x00\x00"):
        encoding = "utf-32-le"
    elif data.startswith(b"\x00<\x00?"):
        encoding = "utf-16-be"
    elif data.startswith(b"<\x00?\x00"):
        encoding = "utf-16-le"
    else:
        declaration = re.match(rb"\s*<\?xml\b[^?]*encoding\s*=\s*['\"]([^'\"]+)['\"]", data)
        encoding = declaration[1].decode("ascii") if declaration else "utf-8-sig"
    text = data.decode(encoding)
    if re.search(r"<!ENTITY\b|<!DOCTYPE[^>]*\[", text, re.I):
        raise ValueError("ERR_UNSAFE_OR_INVALID_XML")

    def expand(match):
        name = match[1]
        if name in {"amp;", "lt;", "gt;", "quot;", "apos;"}:
            return match[0]
        if name not in html5:
            raise ValueError("ERR_UNSAFE_OR_INVALID_XML")
        return "".join(f"&#x{ord(char):x};" for char in html5[name])

    # CDATA is literal text, including any entity-like strings it contains.
    parts = re.split(r"(<!\[CDATA\[.*?\]\]>)", text, flags=re.S)
    for index in range(0, len(parts), 2):
        parts[index] = re.sub(r"&([^\s<&;#]+;)", expand, parts[index])
    text = "".join(parts)
    text = re.sub(r"^(\ufeff?\s*<\?xml\b[^?]*encoding\s*=\s*)['\"][^'\"]+['\"]",
                  r'\1"utf-8"', text)
    return text.encode("utf-8")


def _xml(data, *, tolerant=False):
    try:
        data = _prepare_xml(data)
        try:
            tree = etree.fromstring(data, create_safe_xml_parser())
        except etree.LxmlError:
            if not tolerant:
                raise
            tree = etree.fromstring(data, etree.HTMLParser(
                encoding="utf-8", no_network=True, recover=True, huge_tree=False))
            if tree is None:
                raise ValueError("ERR_UNSAFE_OR_INVALID_XML")
        dtd = tree.getroottree().docinfo.internalDTD
        if ((dtd is not None and any(dtd.iterentities()))
                or any(isinstance(node, etree._Entity) for node in tree.iter())):
            raise SecurityError("ERR_UNSAFE_OR_INVALID_XML")
        return tree
    except (etree.LxmlError, ValueError, LookupError):
        # Never surface parser messages containing source lines or chapter paths.
        raise ValueError("ERR_UNSAFE_OR_INVALID_XML") from None


def _archive_index(archive):
    result = {}
    for info in archive.infolist():
        # On Windows ZipInfo normalizes backslashes (and truncates at NUL).
        # Validate the original central-directory name before that normalization.
        validate_zip_member_path(info.orig_filename)
        validate_zip_member_path(info.filename)
        if info.filename in result or info.flag_bits & 1:
            raise ValueError("ERR_UNSUPPORTED_ZIP_ENTRY")
        result[info.filename] = info
    if "mimetype" not in result or archive.read("mimetype") != b"application/epub+zip":
        raise ValueError("ERR_EPUB_MIMETYPE")
    return result


def _reference(base, href):
    url = urlsplit(href)
    if url.scheme or url.netloc or url.query:
        raise ValueError("ERR_EPUB_REFERENCE")
    decoded = unquote(url.path)
    if not decoded or "\\" in decoded or decoded.startswith("/") or ":" in decoded:
        raise ValueError("ERR_EPUB_REFERENCE")
    # Relative ../ references inside the container are legitimate; normalize first.
    path = posixpath.normpath(posixpath.join(posixpath.dirname(base), decoded))
    return validate_zip_member_path(path)


def _package(archive):
    container = _xml(archive.read("META-INF/container.xml"))
    rootfiles = container.xpath("//*[local-name()='rootfile']/@full-path")
    if not rootfiles:
        raise ValueError("ERR_EPUB_CONTAINER")
    opf_path = validate_zip_member_path(rootfiles[0])
    opf = _xml(archive.read(opf_path))
    manifest = {}
    for item in opf.xpath("//*[local-name()='manifest']/*[local-name()='item']"):
        item_id = item.get("id")
        if not item_id or item_id in manifest:
            raise ValueError("ERR_EPUB_MANIFEST")
        manifest[item_id] = (_reference(opf_path, item.get("href", "")), item.get("media-type"))
    return opf_path, opf, manifest


def _spine(archive):
    _, opf, manifest = _package(archive)
    spine = []
    for ref in opf.xpath("//*[local-name()='spine']/*[local-name()='itemref']"):
        item = manifest.get(ref.get("idref"))
        if not item or item[1] != "application/xhtml+xml":
            raise ValueError("ERR_UNSUPPORTED_SPINE_ITEM")
        spine.append(item[0])
    if not spine:
        raise ValueError("ERR_EPUB_SPINE")
    return spine, manifest


def _role(element):
    tag = _local(element)
    contexts = [element, *element.iterancestors()]
    for context in contexts:
        hints = " ".join(context.attrib.values()).lower()
        if any(word in hints for word in ("footnote", "endnote", "doc-footnote")):
            return "footnote"
        if "epigraph" in hints:
            return "epigraph"
        if _local(context) == "blockquote":
            return "epigraph"
    if tag.startswith("h") and tag[1:] in "123456":
        return "heading"
    if tag == "figcaption":
        return "caption"
    if tag == "blockquote":
        return "epigraph"
    return "body"


def _leaf_blocks(tree):
    """The shared ingestion/feature traversal, including image-only fallback."""
    bodies = tree.xpath("//*[local-name()='body']")
    if len(bodies) != 1:
        raise ValueError("ERR_EPUB_BODY")
    candidates = [e for e in bodies[0].iter() if _local(e) in BLOCK_TAGS]
    leaves = [e for e in candidates if not any(_local(d) in BLOCK_TAGS for d in e.iterdescendants())]
    return leaves or [bodies[0]]


def _node_id(spine_index, path, block_seq):
    return f"{spine_index:04d}:{text_hash(path)[:8]}:{block_seq:05d}"


def _extract(archive, source_path, digest, *, tolerant=False):
    _archive_index(archive)
    spine, manifest = _spine(archive)
    nodes, structure, all_text = [], [], []
    vertical = False
    for index, path in enumerate(spine):
        data = archive.read(path)
        tree = _xml(data, tolerant=tolerant)
        vertical |= bool(re.search(rb"writing-mode\s*:\s*(?:vertical-|tb-)", data, re.I))
        leaves = _leaf_blocks(tree)
        page_text = "".join(tree.xpath("//*[local-name()='body']//text()[not(ancestor::*[local-name()='script' or local-name()='style'])]"))
        image_only = not page_text.strip()
        page_nodes = []
        for seq, element in enumerate(leaves):
            raw_text = "".join(element.itertext())
            n = {
                "node_id": _node_id(index, path, seq),
                "spine_index": index, "xhtml_path": path,
                "dom_xpath": tree.getroottree().getpath(element), "block_seq": seq,
                "role": _role(element), "edit_safety": "plain" if len(element) == 0 else "complex_markup",
                "image_only": image_only or not raw_text.strip(),
                "raw_text": raw_text, "text_sha256": text_hash(raw_text), "char_count": len(raw_text),
            }
            page_nodes.append(n)
        nodes.extend(page_nodes)
        all_text.append(page_text)
        structure.append({"spine_index": index, "anonymous_id": f"spine_{index:04d}",
                          "node_count": len(page_nodes),
                          "char_count": sum(n["char_count"] for n in page_nodes),
                          "image_only": image_only,
                          "edit_safety": dict(Counter(n["edit_safety"] for n in page_nodes))})
    for path, media_type in manifest.values():
        if media_type == "text/css":
            vertical |= bool(re.search(rb"writing-mode\s*:\s*(?:vertical-|tb-)", archive.read(path), re.I))
    combined = "".join(all_text)
    return {"source_path": str(source_path), "book_sha256": digest, "nodes": nodes,
            "structure": structure, "style_baseline": {
                "script": detect_script(combined), "quote_style": detect_quote_style(combined),
                "has_vertical_writing": vertical}}


def extract_epub(path, *, tolerant=False):
    """Return the private ingestion payload (contains text; never print/log it)."""
    source = Path(path).absolute()
    try:
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            with zipfile.ZipFile(stream) as archive:
                result = _extract(archive, source, digest, tolerant=tolerant)
            stream.seek(0)
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("ERR_BOOK_HASH_MISMATCH")
            return result
    except (zipfile.BadZipFile, KeyError, NotImplementedError):
        raise ValueError("ERR_INVALID_EPUB") from None


def extract_node_features(path, expected_book_sha256) -> dict[str, dict]:
    """Read private derived metadata from the exact immutable ingestion source.

    Uses the same spine and leaf order as _extract. No text or chapter titles
    are returned, though class/id-derived metadata remains internal. Links mean
    a[href]; anchor IDs may belong to the block or any descendant. Hashes are
    checked before parsing and again on the same open handle after extraction.
    """
    result = {}
    try:
        with Path(path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_book_sha256:
                raise ValueError("ERR_BOOK_HASH_MISMATCH")
            stream.seek(0)
            with zipfile.ZipFile(stream) as archive:
                _archive_index(archive)
                spine, _ = _spine(archive)
                for index, xhtml_path in enumerate(spine):
                    tree = _xml(archive.read(xhtml_path))
                    for seq, element in enumerate(_leaf_blocks(tree)):
                        contexts = [element, *element.iterancestors()]
                        tags = {_local(e) for e in contexts}
                        links = [e for e in element.iter() if _local(e) == "a" and e.get("href") is not None]
                        # Count linked characters once even for malformed nested anchors.
                        linked_chars = sum(len(str(t)) for t in element.xpath(
                            ".//text()[ancestor::*[local-name()='a' and @href]]"))
                        length = len("".join(element.itertext()))
                        result[_node_id(index, xhtml_path, seq)] = {
                            "tag": _local(element),
                            "class_tokens": tuple(dict.fromkeys(element.get("class", "").split())),
                            "link_count": len(links),
                            "link_char_ratio": min(1.0, linked_chars / length) if length else 0.0,
                            "in_list": bool(tags & {"ul", "ol", "dl", "li"}),
                            "in_table": "table" in tags,
                            "in_nav": "nav" in tags or any("toc" in e.get(
                                "{http://www.idpf.org/2007/ops}type", "").split() for e in contexts),
                            "has_anchor_id": any(e.get("id") is not None or e.get(
                                "{http://www.w3.org/XML/1998/namespace}id") is not None or
                                (_local(e) == "a" and e.get("name") is not None) for e in element.iter()),
                            "ancestors": tuple(_local(e) for e in element.iterancestors()),
                        }
            stream.seek(0)
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_book_sha256:
                raise ValueError("ERR_BOOK_HASH_MISMATCH")
    except (zipfile.BadZipFile, KeyError, NotImplementedError):
        raise ValueError("ERR_INVALID_EPUB") from None
    return result


def profile_run_regions(store, run_id, *, feature_version="v1.1"):
    """Cache private derived profiles; return only an anonymous count summary.

    This management helper does not grant scope or expose cached content. Cache
    hits do not require reopening a subsequently moved source book.
    """
    from .guards import profile_region_roles

    run = store.get_run(run_id)
    nodes = store._internal_list_zh_nodes(run_id)
    cached = store.get_node_features_internal(run_id, feature_version=feature_version)
    if {r["node_id"] for r in cached} != {n["node_id"] for n in nodes}:
        features = extract_node_features(run["zh_source_path"], run["zh_sha256"])
        if set(features) != {n["node_id"] for n in nodes}:
            raise ValueError("ERR_NODE_FEATURE_MISMATCH")
        profiles = profile_region_roles(nodes, features_by_node=features)
        store.save_node_features(run_id, [{
            "node_id": p.node_id, "features": features[p.node_id],
            "region_role": p.functional_role, "narrative_positive": int(p.narrative_positive_evidence),
            "signals": p.signals} for p in profiles], feature_version=feature_version)
        cached = store.get_node_features_internal(run_id, feature_version=feature_version)
    return {"run_id": run_id, "feature_version": feature_version, "node_count": len(cached),
            "by_role": dict(Counter(r["region_role"] for r in cached))}


def init_run_from_epub(store, config, zh_path, en_path=None, *, label=None):
    """Persist extraction; the optional English source is only read and hashed."""
    extraction = extract_epub(zh_path)
    english = Path(en_path).absolute() if en_path is not None else None
    if english is not None and english.suffix.lower() in {".azw3", ".mobi", ".kf8"}:
        from .source_select import convert_to_epub

        english = Path(convert_to_epub(english, store.root, config.data)["epub_path"])
    return store.create_run(extraction, config, en_source_path=english,
                            en_sha256=file_sha256(english) if english is not None else None,
                            label=label)


def _locate(tree, xpath):
    # getpath emits document prefixes; use the original document's namespace map.
    namespaces = {k: v for e in tree.iter() for k, v in e.nsmap.items() if k}
    found = tree.getroottree().xpath(xpath, namespaces=namespaces)
    if len(found) != 1 or not isinstance(found[0], etree._Element):
        raise ValueError("ERR_NODE_NOT_FOUND")
    return found[0]


def _rewrite(archive, store, run_id, patches, mode, css):
    from .patch import compose_replacements

    grouped = defaultdict(list)
    for p in patches:
        if p["op"] == "replace_text":
            grouped[p["node_id"]].append(p)
    merged = []
    for nid, group in grouped.items():
        try:
            text, _ = compose_replacements(store.read_text(run_id, nid), group)
        except (ValueError, TypeError, KeyError):
            raise ValueError("ERR_CONFLICTING_PATCHES") from None
        representative = dict(group[0], new_text=text)
        if any(p["category"] == "omission_restore" for p in group):
            representative["category"] = "omission_restore"
        merged.append(representative)
    patches = [*merged, *sorted((p for p in patches if p["op"] == "insert_after"),
                              key=lambda p: (p.get("insert_order", 0), p["patch_id"]))]
    by_path = defaultdict(list)
    for patch in patches:
        store.require_scope(run_id, patch["node_id"])
        node = store.get_node(run_id, patch["node_id"])
        by_path[node["xhtml_path"]].append((patch, node))
    changed = {}
    for path, items in by_path.items():
        tree = _xml(archive.read(path))
        located = []
        replaced = set()
        # Resolve and verify every coordinate before any mutation changes XPath indices.
        for patch, node in items:
            element = _locate(tree, node["dom_xpath"])
            if text_hash("".join(element.itertext())) != patch["old_text_sha256"]:
                raise ValueError("ERR_OLD_TEXT_HASH_MISMATCH")
            if patch["op"] == "replace_text":
                if node["edit_safety"] != "plain" or len(element):
                    raise ValueError("ERR_COMPLEX_MARKUP_PROTECTED")
                if node["node_id"] in replaced:
                    raise ValueError("ERR_CONFLICTING_PATCHES")
                replaced.add(node["node_id"])
            elif patch["op"] != "insert_after":
                raise ValueError("ERR_PATCH_OP")
            located.append((patch, element))
        last_inserted = {}
        inserted = False
        for patch, element in located:
            if patch["op"] == "replace_text":
                element.text = patch["new_text"]
                if (mode == "marked" and patch["category"] == "omission_restore"
                        and _local(element) == "p"):
                    classes = [c for c in element.get("class", "").split()
                               if c != "verist-restored"]
                    classes.append("verist-restored")
                    element.set("class", " ".join(classes))
                    inserted = True
            else:
                if element.getparent() is None:
                    raise ValueError("ERR_INSERT_ANCHOR")
                namespace = etree.QName(element).namespace
                paragraph = etree.Element(f"{{{namespace}}}p" if namespace else "p")
                paragraph.text = patch["new_text"]
                classes = ([c for c in element.get("class", "").split()
                            if c != "verist-restored"] if _local(element) == "p" else [])
                if mode == "marked":
                    classes.append("verist-restored")
                if classes:
                    paragraph.set("class", " ".join(classes))
                anchor = last_inserted.get(element, element)
                # Preserve the anchor's text, children and tail without mutation.
                paragraph.tail = element.tail
                anchor.addnext(paragraph)
                last_inserted[element] = paragraph
                inserted = True
        if inserted and mode == "marked":
            heads = tree.xpath("//*[local-name()='head']")
            if len(heads) != 1:
                raise ValueError("ERR_EPUB_HEAD")
            head = heads[0]
            namespace = etree.QName(head).namespace
            style = etree.SubElement(head, f"{{{namespace}}}style" if namespace else "style")
            style.set("type", "text/css")
            style.set("title", "verist-restored")
            style.text = "p.verist-restored { " + css + " }"
        changed[path] = etree.tostring(tree.getroottree(), encoding="utf-8", xml_declaration=True)
        _xml(changed[path])
    return changed


def _copy_raw_entry(source, output, info, end):
    """Copy the local header, compressed payload and optional data descriptor."""
    cloned = copy(info)
    cloned.header_offset = output.fp.tell()
    source.fp.seek(info.header_offset)
    remaining = end - info.header_offset
    if remaining <= 0:
        raise ValueError("ERR_ZIP_LAYOUT")
    while remaining:
        chunk = source.fp.read(min(1024 * 1024, remaining))
        if not chunk:
            raise ValueError("ERR_ZIP_LAYOUT")
        output.fp.write(chunk)
        remaining -= len(chunk)
    output.filelist.append(cloned)
    output.NameToInfo[cloned.filename] = cloned
    output.start_dir = output.fp.tell()
    output._didModify = True


def _tag_metadata(archive, run_id, mode, run):
    opf_path, opf, manifest = _package(archive)
    dc = {"dc": "http://purl.org/dc/elements/1.1/"}
    titles = opf.xpath("./*[local-name()='metadata']/dc:title", namespaces=dc)
    identifiers = opf.xpath("./*[local-name()='metadata']/dc:identifier", namespaces=dc)
    if not titles or not identifiers:
        raise ValueError("ERR_EPUB_METADATA")
    title = titles[0]
    suffix = f" [{mode}]"
    if not (title.text or "").endswith(suffix):
        title.text = (title.text or "") + suffix
    primary_id = opf.get("unique-identifier")
    ident = next((item for item in identifiers if primary_id and item.get("id") == primary_id),
                 identifiers[0])
    old_uid = (ident.text or "").strip()
    seed = f"verist:{run_id}:{mode}:{run['zh_sha256']}"
    new_uid = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, seed)}"
    ident.text = new_uid
    changed = {opf_path: etree.tostring(opf.getroottree(), encoding="utf-8", xml_declaration=True)}
    _xml(changed[opf_path])
    for path, media_type in manifest.values():
        if media_type != "application/x-dtbncx+xml" or path not in archive.namelist():
            continue
        ncx = _xml(archive.read(path))
        matches = [meta for meta in ncx.xpath("./*[local-name()='head']/*[local-name()='meta']")
                   if meta.get("name") == "dtb:uid" and old_uid
                   and (meta.get("content") or "").strip() == old_uid]
        if matches:
            for meta in matches:
                meta.set("content", new_uid)
            changed[path] = etree.tostring(ncx.getroottree(), encoding="utf-8", xml_declaration=True)
            _xml(changed[path])
    return changed


def export_epub(store, run_id, mode, out, *, tag_metadata=None):
    """Atomically publish inside the workspace; never overwrite either input."""
    if mode not in ("marked", "clean"):
        raise ValueError("ERR_EXPORT_MODE")
    run = store.get_run(run_id)
    tag = (bool(store.get_config(run_id)["export"].get("tag_metadata", False))
           if tag_metadata is None else bool(tag_metadata))
    if run["pause_state"]:
        raise ValueError("ERR_RUN_PAUSED")
    target = ensure_within_root(store.root, out)
    for source in (run["zh_source_path"], run["en_source_path"]):
        if source and target.resolve() == Path(source).resolve():
            raise ValueError("ERR_SOURCE_READ_ONLY")
    protected = {"verist.sqlite", "verist.sqlite-wal", "verist.sqlite-shm", "verist.sqlite-journal"}
    if target.parent == store.root and target.name in protected:
        raise ValueError("ERR_RESERVED_OUTPUT")
    patches = sorted(store.approved_patches(run_id), key=lambda p: p["patch_id"])
    for patch in patches:
        if patch["run_id"] != run_id or patch["book_sha256"] != run["zh_sha256"]:
            raise ValueError("ERR_BOOK_HASH_MISMATCH")
    target.parent.mkdir(parents=True, exist_ok=True)
    ensure_within_root(store.root, target)
    temporary = None
    try:
        with open(run["zh_source_path"], "rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != run["zh_sha256"]:
                raise ValueError("ERR_BOOK_HASH_MISMATCH")
            stream.seek(0)
            with zipfile.ZipFile(stream) as archive:
                index = _archive_index(archive)
                changed = _rewrite(archive, store, run_id, patches, mode,
                                   store.get_config(run_id)["export"]["marked_border_css"])
                if tag:
                    changed.update(_tag_metadata(archive, run_id, mode, run))
                fd, temporary = tempfile.mkstemp(prefix=".verist-", suffix=".epub", dir=target.parent)
                os.close(fd)
                with zipfile.ZipFile(temporary, "w", allowZip64=True) as output:
                    ordered = sorted(archive.infolist(), key=lambda i: i.header_offset)
                    ends = {info.filename: (ordered[i + 1].header_offset if i + 1 < len(ordered)
                                            else archive.start_dir) for i, info in enumerate(ordered)}
                    for info in [index["mimetype"], *(i for i in ordered if i.filename != "mimetype")]:
                        if info.filename == "mimetype" and info.compress_type != zipfile.ZIP_STORED:
                            cloned = copy(info)
                            cloned.compress_type = zipfile.ZIP_STORED
                            output.writestr(cloned, b"application/epub+zip")
                        elif info.filename in changed:
                            cloned = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                            cloned.compress_type = info.compress_type
                            output.writestr(cloned, changed[info.filename])
                        else:
                            _copy_raw_entry(archive, output, info, ends[info.filename])
                    output.comment = archive.comment
            stream.seek(0)
            if hashlib.file_digest(stream, "sha256").hexdigest() != run["zh_sha256"]:
                raise ValueError("ERR_BOOK_HASH_MISMATCH")
        with zipfile.ZipFile(temporary) as check:
            first = check.infolist()[0]
            if first.filename != "mimetype" or first.compress_type != zipfile.ZIP_STORED or check.testzip():
                raise ValueError("ERR_EXPORT_SELF_CHECK")
            for path in changed:
                _xml(check.read(path))
        # Windows _commit/fsync requires a descriptor opened for writing.
        with open(temporary, "r+b") as stream:
            os.fsync(stream.fileno())
        ensure_within_root(store.root, target)
        os.replace(temporary, target)
        temporary = None
        out_sha256 = file_sha256(target)
        restore_count = sum(p["op"] == "insert_after" or p["category"] == "omission_restore" for p in patches)
        normal_count = len(patches) - restore_count
        state = store.get_coverage_and_outcomes(run_id)
        export_id = "export_" + uuid.uuid4().hex
        store.save_export_receipt(run_id, dict(
            export_id=export_id, mode=mode, out_sha256=out_sha256,
            applied_patch_ids=[p["patch_id"] for p in patches],
            normal_edit_count=normal_count, restore_edit_count=restore_count,
            authorized_nodes=state["coverage"]["authorized_nodes"], total_nodes=state["coverage"]["total_nodes"],
            pending_human_review_count=state["outcomes"]["needs_human_review"],
            uncheckable_count=state["outcomes"]["uncheckable"], unprocessed_count=state["outcomes"]["unprocessed"],
            layout_skipped_count=state["outcomes"]["skipped_layout_protected"]))
        store.mark_exported(run_id)
        return {"run_id": run_id, "mode": mode, "output_path": str(target),
                "export_id": export_id, "out_sha256": out_sha256,
                "normal_edit_count": normal_count, "restore_edit_count": restore_count,
                "coverage": store.get_coverage_and_outcomes(run_id)["coverage"],
                "tag_metadata": tag,
                "applied_patch_count": len(patches), "modified_entry_count": len(changed)}
    except (zipfile.BadZipFile, KeyError):
        raise ValueError("ERR_INVALID_EPUB") from None
    finally:
        if temporary is not None:
            os.unlink(temporary)
