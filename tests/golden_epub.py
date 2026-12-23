"""Deterministic, original public-domain test prose; no real books or downloads."""

import struct
import zlib
import zipfile


SECRET = "SECRET_SPOILER_TOKEN_999"
SECRET_TITLE = "SPOILER_TITLE_999"
PLAIN = "「這個小鎮的燈光很明亮，」她說，『我們會在書店門前相遇。』"
CORRECTED = PLAIN.replace("明亮", "明朗")
RESTORED = "他們穿過長廊，看見牆上的風車，這是失落的一段記錄。"
SHARED_PATH = "OEBPS/shared.xhtml"
IMAGE_PATH = "OEBPS/illustration.xhtml"
SECRET_PATH = "OEBPS/secret.xhtml"
NS = {"x": "http://www.w3.org/1999/xhtml"}


def xhtml(body, title="合成試閱", *, legacy=False):
    doctype = ('<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" '
               '"http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">' if legacy
               else '<!DOCTYPE html>')
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'{doctype}\n'
            f'<html xmlns="{NS["x"]}" xmlns:epub="http://www.idpf.org/2007/ops" '
            f'xml:lang="zh-Hant"><head><title>{title}</title>'
            '<link rel="stylesheet" type="text/css" href="style.css"/>'
            f'</head><body>{body}</body></html>').encode("utf-8")


def _png():
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\x80\x80\x80")) + chunk(b"IEND", b""))


def build_epub(path, *, overrides=None, extra_entries=None):
    """Generate one miniature anthology; overrides also support hostile fixtures."""
    container = b'''<?xml version="1.0"?>
<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">
<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
</rootfiles></container>'''
    opf = '''<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="book">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:identifier id="book">urn:verist:golden:1</dc:identifier>
<dc:title>無版權合成合集</dc:title><dc:language>zh-Hant</dc:language>
<meta property="dcterms:modified">2026-01-01T00:00:00Z</meta></metadata>
<manifest>
<item id="shared" href="shared.xhtml" media-type="application/xhtml+xml"/>
<item id="image" href="illustration.xhtml" media-type="application/xhtml+xml"/>
<item id="secret" href="secret.xhtml" media-type="application/xhtml+xml"/>
<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
<item id="css" href="style.css" media-type="text/css"/>
<item id="png" href="dot.png" media-type="image/png"/>
</manifest><spine><itemref idref="shared"/><itemref idref="image"/>
<itemref idref="secret"/></spine></package>'''.encode("utf-8")
    shared = xhtml(
        '<section id="part-a"><h1 id="a-title">試閱篇目甲</h1>'
        '<blockquote epub:type="epigraph"><p id="a-epigraph">風會記得遠方的聲音。</p></blockquote>'
        f'<p id="a-plain">{PLAIN}</p>'
        '<p id="a-complex">她讀著<em>古老的書</em>，聽見風聲'
        '<sup><a href="#fn1">1</a></sup>。</p>'
        '<aside epub:type="footnote" id="fn1"><p id="a-footnote">這是虛構的註釋。</p></aside>'
        '</section>'
        f'<section id="part-b"><h1 id="b-title">{SECRET_TITLE}</h1>'
        f'<p id="b-shared">{SECRET}：這個故事的結局未獲授權。</p></section>')
    entries = {
        "mimetype": b"application/epub+zip", "META-INF/container.xml": container,
        "OEBPS/content.opf": opf,
        "OEBPS/style.css": b"body { writing-mode: vertical-rl; } em { font-style: italic; }\n",
        "OEBPS/dot.png": _png(), SHARED_PATH: shared,
        IMAGE_PATH: xhtml('<div id="a-image"><img src="dot.png" alt=""/></div>'),
        SECRET_PATH: xhtml(f'<h1>{SECRET_TITLE}</h1><p>{SECRET}：遠方的雲。</p>', SECRET_TITLE, legacy=True),
        "OEBPS/nav.xhtml": xhtml(
            '<nav epub:type="toc"><ol><li><a href="shared.xhtml#part-a">試閱篇目甲</a></li>'
            f'<li><a href="secret.xhtml">{SECRET_TITLE}</a></li></ol></nav>'),
    }
    entries.update(overrides or {})
    entries.update(extra_entries or {})
    with zipfile.ZipFile(path, "w") as archive:
        archive.comment = b"verist deterministic golden fixture"
        for name, data in entries.items():
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            # ZipInfo normalizes backslashes on Windows; preserve hostile input
            # literally so the ZIP Slip regression exercises the real archive.
            info.filename = name
            info.compress_type = zipfile.ZIP_STORED if name == "mimetype" else zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            if name != "mimetype":
                info.comment = b"preserve-entry-metadata"
                info.extra = b"\xfe\xca\x02\x00OK"
            archive.writestr(info, data)
    return path
