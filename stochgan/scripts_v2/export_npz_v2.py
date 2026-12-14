"""Export G to the Flax npz, with everything needed to use it correctly.

Same tensor conversion as scripts/export_npz.py (PyTorch OIHW -> Flax HWIO,
InstanceNorm affine -> GroupNorm(num_groups=C)), and the same round-trip check.

What v2 adds to `_meta` is provenance that cannot be recovered from the weights
and that silently invalidates the generator if it is wrong:

  camera / tilt   the generator is only valid for the camera it was trained on
                  and the mounting angle it saw. v2 is t30 (pitch 25-35 deg).
                  Re-mount the camera and this file has to be retrained, which
                  is impossible to notice by looking at tensors.
  postprocess     whether the shipped pipeline is G alone or G + one de-speckle
                  pass. The numbers quoted in the README are for exactly one of
                  those, and the reader has no way to tell which from the npz.
  real pipeline   which 64x64 the real masks came down -- v2 is the flight fast
                  path, v1 was the research reprojection
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stochgan import models                                 # noqa: E402


def convert(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        a = v.detach().cpu().numpy()
        if k.endswith(".weight") and a.ndim == 4:      # conv kernel: OIHW -> HWIO
            a = a.transpose(2, 3, 1, 0)
        out[k] = a
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-f", action="store_true")
    ap.add_argument("--despeckle", action="store_true",
                    help="the shipped pipeline applies one de-speckle pass")
    ap.add_argument("--min-neighbours", type=int, default=2)
    ap.add_argument("--tilt-config", default="configs_v2/sim_tilt.yaml")
    ap.add_argument("--real-meta", default="out/v2/real/real_masks_meta.json")
    ap.add_argument("--eval", default=None,
                    help="eval.json whose headline numbers to record")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ar = ck.get("args", {})
    blob = {f"G/{k}": v for k, v in convert(ck["G"]).items()}
    if a.include_f:
        blob.update({f"F/{k}": v for k, v in convert(ck["F"]).items()})

    train = {}
    sim_path = ar.get("sim")
    if sim_path:
        sm = os.path.splitext(sim_path)[0] + "_meta.json"
        if os.path.exists(sm):
            s = json.load(open(sm))
            train = {k: s.get(k) for k in
                     ("camera_config", "focal_ratio", "fx", "fov_deg",
                      "blank_rows", "tilt_preset", "tilt_ranges_deg",
                      "pitch_deg_actual", "resample_camera", "pipeline")}
            train["sim_masks"] = sim_path
        else:
            train = {"sim_masks": sim_path, "note": f"{sm} not found"}
    train["tilt_config"] = a.tilt_config
    train["real_masks"] = ar.get("real")
    if os.path.exists(a.real_meta):
        rm = json.load(open(a.real_meta))
        train["real_pipeline"] = rm.get("pipeline")
        train["real_remap"] = rm.get("remap")
        train["real_gatenet_ckpt"] = rm.get("gatenet_ckpt")
    train["objective"] = {
        "lambda_cyc": ar.get("lambda_cyc"), "lambda_id": ar.get("lambda_id"),
        "lambda_tv": ar.get("lambda_tv"), "d_every": ar.get("d_every"),
        "d_lr": ar.get("d_lr"), "label_smooth": ar.get("label_smooth"),
        "d_noise": ar.get("d_noise"), "lr": ar.get("lr"),
        "epochs_this_run": ar.get("epochs"), "decay_from": ar.get("decay_from"),
        "resumed_from": ar.get("resume")}

    post = ({"op": "despeckle", "min_neighbours": a.min_neighbours,
             "kernel": "ones((3,3)) with centre 0 -- counts white 8-neighbours",
             "passes": 1,
             "applies_to": "the {0,1} mask AFTER the 0.5 binarisation",
             "note": "drop every white pixel with fewer than min_neighbours "
                     "white 8-neighbours. Not a morphological opening: a pixel "
                     "with 2+ neighbours is never touched."}
            if a.despeckle else None)

    meta = {"source": os.path.abspath(a.ckpt),
            "version": "v2",
            "epoch": int(ck.get("epoch", -1)),
            "trained_on": train,
            "postprocess": post,
            "conv_layout": "HWIO (kh, kw, in_ch, out_ch)",
            "norm": "InstanceNorm(affine) == flax.linen.GroupNorm(num_groups=C), "
                    "biased variance, eps=1e-5",
            "upsample": "nearest x2 then 3x3 stride-1 conv (no ConvTranspose)",
            "padding": "reflect, k//2 on every conv",
            "input": "concat([mask_in_[-1,1], noise_U(-1,1)], axis=channel) -> 2 ch",
            "output": "tanh in [-1,1]; binarise at (y+1)/2 > 0.5",
            "insertion_point": "render(no erosion) -> rolling shutter -> "
                               "8 blank rows -> THIS -> policy",
            "noise": "fresh U[-1,1] draw per pixel, every policy step",
            "ngf": ar.get("ngf", 32), "n_blocks": ar.get("blocks", 6)}
    if a.eval and os.path.exists(a.eval):
        ev = json.load(open(a.eval))
        var = "despeckled" if a.despeckle else "raw"
        v = ev["variants"][var]
        meta["measured"] = {
            "variant": var, "eval_set": ev["sim"],
            "fake_blobs_per_frame": v["fake_blobs"]["per_frame_mean"],
            "next_gate_deleted_ge8px": v["next_deleted_ge8"],
            "next_gate_deleted_4_7px": v["next_deleted_4_7"],
            "geometry_iou_strict": v["geometry_iou"]["mean"],
            "geometry_iou_1px": v["geometry_tol1"]["iou_dilated"],
            "one_blob_frac": v["shape_gen"]["one_blob_frac"],
            "pixel_ratio": v["shape_gen"]["pixel_ratio"],
            "thickness_vs_real": v["thickness_vs_real"],
            "last_loss": ev.get("last_loss")}
    blob["_meta"] = np.array(json.dumps(meta, ensure_ascii=False))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out, **blob)

    # round-trip: transposing back must reproduce the torch state dict exactly
    z = np.load(a.out, allow_pickle=False)
    G = models.NoisyGenerator(ngf=meta["ngf"], n_blocks=meta["n_blocks"])
    G.load_state_dict(ck["G"])
    bad = []
    for k, v in G.state_dict().items():
        a_ = z[f"G/{k}"]
        if a_.ndim == 4:
            a_ = a_.transpose(3, 2, 0, 1)
        if not np.array_equal(a_, v.numpy()):
            bad.append(k)
    print(f"{a.out}: {len(z.files) - 1} arrays, "
          f"{sum(z[k].size for k in z.files if k != '_meta')} params, "
          f"round-trip {'OK' if not bad else 'MISMATCH ' + str(bad)}")
    if bad:
        raise SystemExit(1)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
