#!/usr/bin/env python
"""v4 evaluation (copy of scripts_v3/eval_v3.py + empty-frame metric + grid).

Step 6 evaluation: is G closer to the GateNet baseline than no GAN at all?

    python scripts_v3/eval_v3.py --ckpt runs_v3/main/last.pt --out out/v3/eval

The baseline (out/v3/baseline/baseline.json) says what GateNet does to a true
mask on the real side: strict IoU vs GT, fake blobs per frame, thickness ratio
(labelled valid frames). A sim->real translator should do the SAME amount of
damage to a rendered mask. "No GAN" passes the render through untouched
(IoU 1, 0 fake blobs, ratio 1).

For G, each metric compares G(sim) with the sim input (input = "GT"), on the
non-empty frames of the matched sim set, averaged over --draws noise draws.

DECISION RULE (fixed before looking at results): with d = |metric - baseline|,
G is adopted only if d_G < d_noGAN for ALL THREE metrics.
Extra, not in the rule: false blobs on EMPTY sim frames vs GateNet's on null
valid frames, and G(sim) domain stats vs the real set.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts_v2"))
sys.path.insert(0, os.path.join(ROOT, "scripts_v3"))

import metrics_v2 as MV                          # noqa: E402
from baseline_gatenet import paired_blob_rows    # noqa: E402
from dist_v3 import stats as dstats              # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "v4"))
import models_v4 as M                            # noqa: E402
import cv2                                       # noqa: E402


@torch.no_grad()
def run_g(G, x, draws, dev, seed=0):
    outs = []
    for d in range(draws):
        gen = torch.Generator(device="cpu").manual_seed(seed + d)
        o = []
        for i in range(0, len(x), 256):
            xb = torch.from_numpy(x[i:i + 256]).float()[:, None]
            z = torch.rand(xb.shape, generator=gen) * 2 - 1
            y = G(M.to_pm1(xb).to(dev), z.to(dev))
            o.append(M.binarize(y).cpu().numpy()[:, 0].astype(np.uint8))
        outs.append(np.concatenate(o))
    return np.stack(outs)            # (draws, N, 64, 64)


def metrics(inp, out):
    """inp (N,64,64), out (D,N,64,64) -> the three rule metrics."""
    ious = np.stack([MV.iou(inp, o) for o in out]).mean(0)
    fake = MV.fake_blobs(inp, out, 64, 0)
    rows = paired_blob_rows(inp, out[0], 64, 0)
    for r in rows:      # all draws for the thickness pairing
        r["thick_out_draws"] = [r["thick_out_draws"][0]]
    if len(out) > 1:
        extra = [paired_blob_rows(inp, o, 64, 0) for o in out[1:]]
        for j, r in enumerate(rows):
            for e in extra:
                r["thick_out_draws"].append(e[j]["thick_out_draws"][0])
    th = MV.pooled_thickness_change(rows)
    return {"iou": float(ious.mean()), "fake_per_frame": fake["per_frame_mean"],
            "thick_ratio": th["mean_of_ratios"], "thick_ratio_of_means": th["ratio_of_means"],
            "blob_survival": float(np.mean([r["substantial"] for r in rows])) if rows else None,
            "fake_detail": fake}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sim", default="v4/data_matched/sim_masks.npz")
    ap.add_argument("--real", default="v4/data_matched/real_masks.npz")
    ap.add_argument("--baseline", default="out/v3/baseline/baseline.json")
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    G = M.NoisyGenerator().to(a.device).eval()
    G.load_state_dict(ck["G"])
    S = (np.load(a.sim)["masks"] > 0).astype(np.uint8)
    R = (np.load(a.real)["masks"] > 0).astype(np.uint8)
    ne = S.reshape(len(S), -1).any(1)
    out = run_g(G, S, a.draws, a.device)

    b = json.load(open(a.baseline))
    base = {"iou": b["iou_labelled"], "fake_per_frame": b["fake_blobs_per_frame_labelled"],
            "thick_ratio": b["thickness_change"]["mean_of_ratios"]}
    g = metrics(S[ne], out[:, ne])
    nogan = {"iou": 1.0, "fake_per_frame": 0.0, "thick_ratio": 1.0}
    dist = {k: {"G": abs(g[k] - base[k]), "noGAN": abs(nogan[k] - base[k])} for k in base}
    adopt = all(dist[k]["G"] < dist[k]["noGAN"] for k in base)

    empty_fp_g = float(np.mean([o.reshape(o.shape[0], -1).any(1).mean() for o in out[:, ~ne]])) if (~ne).any() else None
    vb = np.load(os.path.join(os.path.dirname(a.baseline), "valid64.npz"))
    null = ~vb["gt"].reshape(len(vb["gt"]), -1).any(1)
    empty_fp_base = float(vb["pred"][null].reshape(null.sum(), -1).any(1).mean()) if null.any() else None

    res = {"ckpt": a.ckpt, "epoch": ck.get("epoch"), "draws": a.draws,
           "n_sim": int(len(S)), "n_sim_nonempty": int(ne.sum()),
           "baseline": base, "G": g, "noGAN": nogan, "distance": dist, "adopt_G": adopt,
           "empty_frame_fp": {"G_on_empty_sim": empty_fp_g, "GateNet_on_empty_valid64": empty_fp_base,
                              "noGAN": 0.0},
           "domain": {"sim": dstats(S), "G(sim) draw0": dstats(out[0]), "real": dstats(R)}}
    # 4th metric: empty-frame ratio (output) and change vs input
    gt_e = vb["gt"].reshape(len(vb["gt"]), -1).any(1) == 0
    pr_e = vb["pred"].reshape(len(vb["pred"]), -1).any(1) == 0
    out_e = np.stack([o.reshape(len(o), -1).any(1) == 0 for o in out]).mean(0)   # per frame, over draws
    in_e = ~ne
    res["empty_ratio"] = {
        "baseline": {"input": float(gt_e.mean()), "output": float(pr_e.mean()),
                     "delta": float(pr_e.mean() - gt_e.mean()),
                     "gate_deleted": float(pr_e[~gt_e].mean()), "n": int(len(gt_e))},
        "noGAN": {"input": float(in_e.mean()), "output": float(in_e.mean()), "delta": 0.0, "gate_deleted": 0.0},
        "G": {"input": float(in_e.mean()), "output": float(out_e.mean()),
              "delta": float(out_e.mean() - in_e.mean()), "gate_deleted": float(out_e[ne].mean())}}
    er = res["empty_ratio"]
    res["distance"]["empty_delta"] = {"G": abs(er["G"]["delta"] - er["baseline"]["delta"]),
                                      "noGAN": abs(0.0 - er["baseline"]["delta"])}
    res["adopt_G_4metrics"] = adopt and res["distance"]["empty_delta"]["G"] < res["distance"]["empty_delta"]["noGAN"]
    # grid: 12 sim | G draw0 | 12 real
    rng = np.random.default_rng(0)
    si = rng.choice(np.where(ne)[0], 12, replace=False)
    ri = rng.choice(np.where(R.reshape(len(R), -1).any(1))[0], 12, replace=False)
    up = lambda m: cv2.resize((m * 255).astype(np.uint8), (128, 128), interpolation=cv2.INTER_NEAREST)
    line = lambda ms: np.concatenate([np.pad(up(m), 2, constant_values=90) for m in ms], 1)
    cv2.imwrite(os.path.join(a.out, "grid_sim_G_real.png"),
                np.concatenate([line(S[si]), line(out[0][si]), line(R[ri])], 0))
    json.dump(res, open(os.path.join(a.out, "eval.json"), "w"), indent=1, default=float)
    np.savez_compressed(os.path.join(a.out, "gen_draw0.npz"), masks=out[0])
    print(f"{'metric':16s} {'baseline':>9s} {'noGAN':>9s} {'G':>9s}  dist noGAN / G")
    for k in base:
        print(f"{k:16s} {base[k]:9.4f} {nogan[k]:9.4f} {g[k]:9.4f}  "
              f"{dist[k]['noGAN']:.4f} / {dist[k]['G']:.4f}")
    print("empty-frame FP:", res["empty_frame_fp"])
    print("empty ratio:", json.dumps(res["empty_ratio"]), "dist", res["distance"]["empty_delta"])
    print("ADOPT G" if adopt else "GAN 없음 권장 (G not closer on all three)")


if __name__ == "__main__":
    main()
