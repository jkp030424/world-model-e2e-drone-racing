"""Step 1: copy the source videos out of ~/Downloads into data/raw/ with
pipeline names. Originals are never touched -- this is a copy, not a move.

    python tools/labeling/ingest.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--downloads", default="~/Downloads")
    ap.add_argument("--force", action="store_true",
                    help="re-copy even if the destination already exists")
    args = ap.parse_args()

    sources = C.discover_sources(args.downloads)
    os.makedirs(C.RAW_DIR, exist_ok=True)

    print(f"{'clip':6s} {'source':34s} {'res':11s} {'fps':>6s} "
          f"{'frames':>7s} {'sec':>7s} {'MB':>6s}")
    for clip in C.CLIP_SPEC:
        src = sources[clip]
        dst = os.path.join(C.RAW_DIR, f"{clip}.mp4")
        if args.force or not os.path.exists(dst):
            shutil.copy2(src, dst)
        info = C.probe(dst)
        mb = os.path.getsize(dst) / 1e6
        name = unicodedata.normalize("NFC", os.path.basename(src))
        print(f"{clip:6s} {name:34s} "
              f"{info['width']}x{info['height']:<5d} {info['fps']:6.2f} "
              f"{info['frames']:7d} {info['seconds']:7.1f} {mb:6.0f}")

    print(f"\ncopied into {C.RAW_DIR}; originals in {args.downloads} untouched")


if __name__ == "__main__":
    main()
