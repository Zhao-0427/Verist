"""Fail-closed filesystem, archive and XML boundaries."""

import os
from pathlib import Path, PureWindowsPath
import stat

from lxml import etree


class SecurityError(ValueError):
    pass


def ensure_within_root(root, target):
    """Return an absolute path; reject links even when they resolve inside root.

    Relative targets are interpreted relative to root. Existing ancestors of root
    are checked too. Call again immediately before writes; this is not a defence
    against a privileged process concurrently replacing directory components.
    """
    root, target = Path(root).expanduser(), Path(target).expanduser()
    if ".." in root.parts or ".." in target.parts:
        raise SecurityError("ERR_PATH_TRAVERSAL")
    root = Path(os.path.abspath(root))
    target = Path(os.path.abspath(target if target.is_absolute() else root / target))
    try:
        target.relative_to(root)
    except ValueError:
        raise SecurityError("ERR_PATH_OUTSIDE_WORKSPACE") from None
    for part in reversed((target, *target.parents)):
        try:
            info = os.lstat(part)
        except FileNotFoundError:
            continue
        if (os.path.islink(part) or stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & 0x400):
            raise SecurityError("ERR_REPARSE_POINT")
        if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
            raise SecurityError("ERR_HARDLINK")
    return target


def validate_zip_member_path(name):
    if (not isinstance(name, str) or not name or "\x00" in name
            or "\\" in name or name.startswith("/")
            or PureWindowsPath(name).drive or ":" in name
            or any(part in ("..", ".") for part in name.split("/"))
            or "//" in name):
        raise SecurityError("ERR_ZIP_MEMBER_PATH")
    return name


def create_safe_xml_parser():
    # Keep unresolved entities visible so ingestion can reject them explicitly.
    return etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False,
                           dtd_validation=False, recover=False, huge_tree=False,
                           remove_blank_text=False)
