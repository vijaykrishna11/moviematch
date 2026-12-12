"""Download and verify the MovieLens zip, then extract it outside the repository.

The MovieLens terms do not allow redistribution, so this script is the only supported way to get
the data. It verifies the zip against the published MD5 file and each CSV against the MD5s listed
in the README (also shipped as ``checksums.txt`` inside the zip), and keeps the README next to the
data so the license text travels with it.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()  # noqa: S324 - integrity check against a published MD5, not security
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _fetch(url: str, dest: Path) -> None:
    log.info("Downloading %s -> %s", url, dest)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:  # noqa: S310
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)


def parse_md5_listing(text: str) -> dict[str, str]:
    """Parse ``md5sum``-style lines (``<hash>  <name>``) into {name: hash}."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and len(parts[0]) == 32:
            out[Path(parts[-1].lstrip("*")).name] = parts[0].lower()
    return out


def safe_extract(zf: zipfile.ZipFile, target: Path) -> list[Path]:
    """Extract members, refusing absolute paths and ``..`` traversal."""
    target = target.resolve()
    written: list[Path] = []
    for member in zf.infolist():
        dest = (target / member.filename).resolve()
        if not dest.is_relative_to(target):
            raise ValueError(f"Refusing to extract {member.filename!r} outside {target}")
        if member.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(member) as src, dest.open("wb") as out:
            shutil.copyfileobj(src, out)
        written.append(dest)
    return written


def verify_files(folder: Path, expected: dict[str, str]) -> dict[str, dict[str, Any]]:
    report: dict[str, dict[str, Any]] = {}
    for name, want in expected.items():
        path = folder / name
        got = md5_of(path) if path.exists() else None
        report[name] = {"expected": want, "actual": got, "ok": got == want}
    return report


def download(data_cfg: dict[str, Any], raw_root: Path, force: bool = False) -> dict[str, Any]:
    """Download, verify and extract. Returns a verification report; raises on mismatch."""
    dataset = str(data_cfg.get("dataset", "ml-32m"))
    zip_url = str(data_cfg["zip_url"])
    md5_url = data_cfg.get("zip_md5_url")
    raw_root.mkdir(parents=True, exist_ok=True)
    zip_path = raw_root.parent / f"{dataset}.zip"

    if force or not zip_path.exists():
        _fetch(zip_url, zip_path)

    report: dict[str, Any] = {"zip": str(zip_path), "zip_url": zip_url}
    if md5_url:
        md5_path = zip_path.with_suffix(".zip.md5")
        if force or not md5_path.exists():
            _fetch(str(md5_url), md5_path)
        listing = parse_md5_listing(md5_path.read_text(encoding="utf-8"))
        want = listing.get(zip_path.name) or next(iter(listing.values()), None)
        got = md5_of(zip_path)
        report["zip_md5"] = {"expected": want, "actual": got, "ok": want == got}
        if want != got:
            raise RuntimeError(f"Zip MD5 mismatch: expected {want}, got {got}")

    with zipfile.ZipFile(zip_path) as zf:
        safe_extract(zf, raw_root.parent)

    expected = {k: str(v).lower() for k, v in (data_cfg.get("file_md5") or {}).items()}
    shipped = raw_root / "checksums.txt"
    if shipped.exists():
        listed = parse_md5_listing(shipped.read_text(encoding="utf-8"))
        for name, value in listed.items():
            if name in expected and expected[name] != value:
                raise RuntimeError(f"checksums.txt disagrees with configured MD5 for {name}")
            expected.setdefault(name, value)
    report["files"] = verify_files(raw_root, expected)
    bad = [n for n, r in report["files"].items() if not r["ok"]]
    if bad:
        raise RuntimeError(f"MD5 mismatch for {bad}")
    return report
