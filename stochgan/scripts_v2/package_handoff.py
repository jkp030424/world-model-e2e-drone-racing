"""Assemble handoff_v2/ and verify it standing on its own.

The bundle has to be usable by someone who cannot run anything in this repo, so
after copying, the verification is run from inside handoff_v2/ with only numpy
importable from that directory -- if it passes there, it passes on their
machine. A bundle that only verifies against this repo's torch install has not
been tested at all.

Contents:
  G_flax.npz            generator weights, Flax HWIO, provenance in _meta
  reference_forward.py  numpy-only forward + binarise + de-speckle
  test_vectors.npz      16 inputs, fixed noise, expected outputs
  configs/              camera_v1.yaml and the t30 sim_tilt.yaml
  README.md             Korean: formats, threshold, post-process, where it goes
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--readme", required=True)
    ap.add_argument("--camera", default="configs/camera_v1.yaml")
    ap.add_argument("--tilt", default="configs_v2/sim_tilt.yaml")
    ap.add_argument("--reference", default="scripts_v2/reference_forward.py")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--out", default="handoff_v2")
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "configs"), exist_ok=True)
    pairs = [(a.weights, "G_flax.npz"),
             (a.vectors, "test_vectors.npz"),
             (a.reference, "reference_forward.py"),
             (a.readme, "README.md"),
             (a.camera, "configs/camera_v1.yaml"),
             (a.tilt, "configs/sim_tilt.yaml")]
    for src, dst in pairs:
        if not os.path.exists(src):
            raise SystemExit(f"missing {src}")
        shutil.copy2(src, os.path.join(a.out, dst))
        print(f"  {src}  ->  {a.out}/{dst}")

    # verify from inside the bundle: cwd is handoff_v2 and nothing from this
    # repo is on the path, so this is the reader's situation, not ours
    env = dict(os.environ)
    env["PYTHONPATH"] = ""
    env["PYTHONNOUSERSITE"] = "1"
    print(f"\nverifying {a.out}/ on its own "
          f"(cwd={a.out}, no repo on PYTHONPATH)")
    r = subprocess.run([a.python, "-I", "reference_forward.py",
                        "--weights", "G_flax.npz",
                        "--vectors", "test_vectors.npz"],
                       cwd=a.out, env=env, capture_output=True, text=True)
    print(r.stdout.strip())
    if r.stderr.strip():
        print(r.stderr.strip())
    if r.returncode != 0:
        raise SystemExit(f"bundle verification FAILED (exit {r.returncode})")

    meta = json.loads(str(__import__("numpy").load(
        os.path.join(a.out, "G_flax.npz"), allow_pickle=False)["_meta"]))
    print(f"\nbundle OK: epoch {meta['epoch']}, tilt "
          f"{meta['trained_on'].get('tilt_preset')}, postprocess "
          f"{'on' if meta.get('postprocess') else 'off'}")
    total = sum(os.path.getsize(os.path.join(dp, f))
                for dp, _, fs in os.walk(a.out) for f in fs)
    print(f"{a.out}/: {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
