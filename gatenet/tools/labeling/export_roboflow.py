"""Step 5: build data/roboflow_upload/{train,valid}/ for upload.

    python tools/labeling/export_roboflow.py

Each split folder holds the images plus one `_annotations.coco.json`, which is
the layout Roboflow expects for a COCO-segmentation drop.

Two things that are easy to get wrong and are deliberate here:
  * NULL images (the bg clip, and any gate frame where nothing red survived)
    still get an `images` entry with zero annotations. Dropping them would
    throw away exactly the negatives that stop the model firing on red signage.
  * segmentation is POLYGON ([[x1,y1,x2,y2,...]]), not RLE. Roboflow's editor
    can only hand-correct polygons.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C
from prelabel import LABELS_JSON


def bbox_and_area(pts: np.ndarray) -> tuple[list[float], float]:
    x, y = pts[:, 0], pts[:, 1]
    x0, y0, x1, y1 = float(x.min()), float(y.min()), float(x.max()), float(y.max())
    # shoelace, so the reported area matches the polygon actually uploaded
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return [x0, y0, x1 - x0, y1 - y0], area


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=LABELS_JSON)
    ap.add_argument("--out", default=C.UPLOAD_DIR,
                    help="upload folder; point at roboflow_upload_v2 for the "
                         "sign-filtered run so the first export stays intact")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    with open(args.labels) as f:
        data = json.load(f)

    if args.clean and os.path.isdir(args.out):
        shutil.rmtree(args.out)

    splits = {"train": {"images": [], "annotations": []},
              "valid": {"images": [], "annotations": []}}
    img_id = {"train": 0, "valid": 0}
    ann_id = {"train": 0, "valid": 0}
    nulls = {"train": 0, "valid": 0}

    for rec in data["frames"]:
        sp = rec["split"]
        d = os.path.join(args.out, sp)
        os.makedirs(d, exist_ok=True)
        shutil.copy2(C.frame_path(rec["clip"], rec["filename"]),
                     os.path.join(d, rec["filename"]))

        img_id[sp] += 1
        iid = img_id[sp]
        splits[sp]["images"].append({
            "id": iid,
            "file_name": rec["filename"],
            "width": rec["width"],
            "height": rec["height"],
            "date_captured": "",
            "license": 1,
            "extra": {"clip": rec["clip"], "frame_index": rec["frame_index"]},
        })
        if not rec["shapes"]:
            nulls[sp] += 1
        for s in rec["shapes"]:
            pts = np.asarray(s["points"], dtype=np.float64)
            bbox, area = bbox_and_area(pts)
            ann_id[sp] += 1
            splits[sp]["annotations"].append({
                "id": ann_id[sp],
                "image_id": iid,
                "category_id": C.CLASSES.index(s["cls"]) + 1,
                "segmentation": [pts.reshape(-1).round(2).tolist()],
                "bbox": [round(v, 2) for v in bbox],
                "area": round(area, 2),
                "iscrowd": 0,
            })

    categories = [{"id": i + 1, "name": n, "supercategory": "gate"}
                  for i, n in enumerate(C.CLASSES)]
    for sp, payload in splits.items():
        doc = {
            "info": {"description": "GateNet red-gate auto pre-labels "
                                    "(needs manual correction)",
                     "version": "1.0"},
            "licenses": [{"id": 1, "name": "internal", "url": ""}],
            "categories": categories,
            "images": payload["images"],
            "annotations": payload["annotations"],
        }
        p = os.path.join(args.out, sp, "_annotations.coco.json")
        with open(p, "w") as f:
            json.dump(doc, f)
        print(f"{sp:5s} images={len(payload['images']):4d} "
              f"(null {nulls[sp]:3d})  annotations={len(payload['annotations']):4d} "
              f"-> {p}")


if __name__ == "__main__":
    main()
