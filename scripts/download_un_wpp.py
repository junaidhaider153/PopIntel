"""Resumable downloader for the UN WPP 2024 files in configs/sources.yaml (stdlib + PyYAML).

Examples:
    python scripts/download_un_wpp.py --check      # HEAD every URL first (before the big download)
    python scripts/download_un_wpp.py --dry-run    # print what would be downloaded
    python scripts/download_un_wpp.py              # core files + extract the Togo update CSVs
    python scripts/download_un_wpp.py --variants   # also fetch the official UN reference variants
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1 << 20


def load_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or ROOT / "configs" / "sources.yaml"
    loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return dict(loaded["un_wpp_2024"]) | {
        "reference_variants": loaded.get("un_reference_variants", {}).get("files", {})
    }


def build_urls(cfg: dict[str, Any], variants: bool = False) -> list[tuple[str, str]]:
    """Return (url, filename) pairs for the core gzipped files (+ optional reference variants)."""
    base = cfg["download"]["base_url"]
    names = [spec["filename"] for spec in cfg["files"].values()]
    if variants:
        names += list(cfg["reference_variants"].values())
    return [(base + quote(n), n) for n in names]


def update_csv_names(cfg: dict[str, Any]) -> list[str]:
    return [s["update_filename"] for s in cfg["files"].values() if "update_filename" in s]


def head(url: str, timeout: int = 30) -> tuple[int, int | None]:
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            length = resp.headers.get("Content-Length")
            return resp.status, int(length) if length else None
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"  network error: {exc}", file=sys.stderr)
        return 0, None


def download(url: str, dest: Path, retries: int = 5) -> None:
    """Download with HTTP Range resume; keeps a .part file until complete."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                mode = "ab" if resp.status == 206 else "wb"
                with part.open(mode) as out:
                    while chunk := resp.read(CHUNK):
                        out.write(chunk)
            part.replace(dest)
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and part.exists():  # already complete
                part.replace(dest)
                return
            if exc.code in (403, 404):
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(2**attempt)
    raise RuntimeError(f"giving up on {url} after {retries} attempts")


def verify_gzip(path: Path) -> bool:
    with path.open("rb") as fh:
        return fh.read(2) == b"\x1f\x8b"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--check", action="store_true", help="HEAD every URL and report")
    ap.add_argument("--dry-run", action="store_true", help="print URLs only")
    ap.add_argument("--variants", action="store_true", help="include UN reference variants")
    ap.add_argument("--no-update", action="store_true", help="skip the Togo update zip")
    ap.add_argument("--only", help="substring filter on filenames")
    args = ap.parse_args(argv)

    cfg = load_config()
    dest_dir = ROOT / cfg["download"]["dest_dir"]
    items = [(u, n) for u, n in build_urls(cfg, args.variants) if not args.only or args.only in n]
    zip_url = cfg["download"]["update_zip_url"]

    if args.dry_run:
        for url, _ in items:
            print(url)
        if not args.no_update:
            print(zip_url)
        return 0

    if args.check:
        bad = 0
        for url, name in [*items, (zip_url, "WPP2024_CSV_files_update.zip")]:
            status, size = head(url)
            mb = f"{size / 1e6:.1f} MB" if size else "size unknown"
            print(
                f"{status}  {mb:>14}  {name}" + ("  (0 = could not connect)" if status == 0 else "")
            )
            bad += status != 200
        print(
            "URL pattern OK: set download.url_status in configs/sources.yaml"
            if not bad
            else f"{bad} URL(s) failed: fix configs/sources.yaml download block, not the code"
        )
        return 1 if bad else 0

    for url, name in items:
        target = dest_dir / name
        if target.exists() and verify_gzip(target):
            print(f"skip   {name}")
            continue
        print(f"get    {name}")
        download(url, target)
        if name.endswith(".gz") and not verify_gzip(target):
            print(f"ERROR  {name} is not gzip (HTML error page?)", file=sys.stderr)
            return 1
    if not args.no_update:
        zpath = dest_dir / "WPP2024_CSV_files_update.zip"
        if not zpath.exists():
            print("get    WPP2024_CSV_files_update.zip")
            download(zip_url, zpath)
        wanted = set(update_csv_names(cfg))
        with zipfile.ZipFile(zpath) as zf:
            for member in zf.namelist():
                if Path(member).name in wanted:
                    zf.extract(member, dest_dir / "update")
                    print(f"extract {Path(member).name}")
    print("done. Next: popintel ingest --full")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
