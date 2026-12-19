"""Download the 20 public-domain manuals listed in data/manuals.tsv into data/pdfs/.

  python scripts/download_manuals.py            # skips files already downloaded
  python scripts/download_manuals.py --min 15   # exit with an error if fewer than 15 PDFs end up present
"""
import argparse
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "pdfs"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def fetch(url: str, attempts: int = 3) -> bytes:
    for i in range(attempts):
        try:
            r = requests.get(url, headers=HEADERS, timeout=180)
            r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                raise ValueError("response is not a PDF")
            return r.content
        except Exception:
            if i == attempts - 1:
                raise
            time.sleep(3 * (i + 1))
    raise RuntimeError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=int, default=0, help="fail if fewer PDFs than this are present at the end")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lines = (ROOT / "data" / "manuals.tsv").read_text(encoding="utf-8").splitlines()
    for line in filter(None, lines):
        name, url = line.split("\t")
        dest = OUT / name
        if dest.exists():
            print(f"  skip  {name} (already downloaded)")
            continue
        try:
            data = fetch(url)
            dest.write_bytes(data)
            print(f"  ok    {name} ({len(data) / 1e6:.1f} MB)")
        except Exception as e:
            print(f"  FAIL  {name}: {e}")

    present = len(list(OUT.glob("*.pdf")))
    print(f"{present} PDFs in {OUT}")
    if present < args.min:
        sys.exit(f"Only {present} PDFs available (need at least {args.min})")


if __name__ == "__main__":
    main()
