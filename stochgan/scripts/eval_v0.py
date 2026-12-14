"""Stage 2 evaluation of G: sim -> real.

Four things the generator has to get right, plus the blob-survival check:

  1. geometry        IoU(sim input, binarised G output). A GAN that redraws the
                     gate somewhere else would still fool the discriminator, so
                     this is the guard that the mask still means what it meant.
  2. diversity       8 noise draws on one input. If the outputs are identical
                     the noise channel is dead and StochGAN is just CycleGAN.
  3. domain stats    stage-1 metrics on G output vs real. The point of training.
  4. survival        which sim blobs vanish in G output, bucketed by area --
                     small distant gates are exactly what the real set lacks,
                     so G is under pressure to delete them, and deleting them
                     would be a silent geometry failure the IoU barely notices.

Also writes the sim | G | real grid.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stochgan import maskstats, models           # noqa: E402

AREA_EDGES = [1, 5, 10, 20, 50, 100, 200, 10 ** 9]


def load_G(ckpt: str, device: str):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ar = ck.get("args", {})
    G = models.NoisyGenerator(ngf=ar.get("ngf", 32), n_blocks=ar.get("blocks", 6))
    G.load_state_dict(ck["G"])
    G.eval().to(device)
    print(f"{ckpt}: epoch {ck.get('epoch')}")
    return G


@torch.no_grad()
def translate(G, sim: np.ndarray, device: str, batch: int = 256,
              seed: int = 0) -> np.ndarray:
    g = torch.Generator(device=device).manual_seed(seed)
    out = []
    for s in range(0, len(sim), batch):
        x = torch.from_numpy(sim[s:s + batch].astype(np.float32))
        x = models.to_pm1(x.unsqueeze(1).to(device))
        y = G(x, G.sample_noise(x, generator=g))
        out.append(models.binarize(y)[:, 0].cpu().numpy().astype(np.uint8))
    return np.concatenate(out)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.reshape(len(a), -1) > 0
    b = b.reshape(len(b), -1) > 0
    inter = (a & b).sum(1)
    union = (a | b).sum(1)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


def tolerant(a: np.ndarray, b: np.ndarray, r: int = 1) -> dict:
    """IoU and precision/recall with an r-pixel slack.

    Strict IoU is brutal here and not in a way that reflects what the policy
    cares about: the sim bands are 2 px wide at the median, so a band drawn one
    pixel off scores ~0.33 even though the gate is in exactly the right place.
    Dilating both sides separates "the gate moved or vanished" (what matters)
    from "the edge shifted by a pixel" (what does not).
    """
    k = np.ones((2 * r + 1,) * 2, np.uint8)
    ad = np.stack([cv2.dilate(x, k) for x in a]) > 0
    bd = np.stack([cv2.dilate(x, k) for x in b]) > 0
    af, bf = a.reshape(len(a), -1) > 0, b.reshape(len(b), -1) > 0
    prec = (bf & ad.reshape(len(a), -1)).sum(1) / np.maximum(bf.sum(1), 1)
    rec = (af & bd.reshape(len(b), -1)).sum(1) / np.maximum(af.sum(1), 1)
    return {"radius": r,
            "iou_dilated": float(iou(ad.astype(np.uint8), bd.astype(np.uint8)).mean()),
            "precision": float(prec.mean()), "recall": float(rec.mean())}


@torch.no_grad()
def diversity(G, sim: np.ndarray, device: str, k: int = 8, n: int = 512,
              seed: int = 1) -> dict:
    """k noise draws per input -> how much the binarised outputs disagree."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(sim), min(n, len(sim)), replace=False)
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.from_numpy(sim[pick].astype(np.float32)).unsqueeze(1).to(device)
    x = models.to_pm1(x)
    draws = np.stack([models.binarize(G(x, G.sample_noise(x, generator=g)))[:, 0]
                      .cpu().numpy() for _ in range(k)])          # (k, N, H, W)

    # mean pairwise Hamming distance over the whole frame and over the union of
    # foreground, since a frame that is 95% background scores low either way.
    pair, pair_fg = [], []
    for i in range(k):
        for j in range(i + 1, k):
            d = draws[i] != draws[j]
            pair.append(d.reshape(len(pick), -1).mean(1))
            un = (draws[i] | draws[j]).reshape(len(pick), -1).sum(1)
            pair_fg.append(d.reshape(len(pick), -1).sum(1) / np.maximum(un, 1))
    flip = draws.mean(0)                     # per-pixel fraction of draws on
    unstable = ((flip > 0) & (flip < 1)).reshape(len(pick), -1).sum(1)
    always = (flip == 1).reshape(len(pick), -1).sum(1)
    return {"n": int(len(pick)), "draws": k,
            "pixel_disagree": float(np.mean(pair)),
            "fg_disagree": float(np.mean(pair_fg)),
            "unstable_px_per_frame": float(unstable.mean()),
            "stable_fg_px_per_frame": float(always.mean()),
            "unstable_frac_of_fg": float(unstable.sum() /
                                         max(1, unstable.sum() + always.sum()))}


def survival(sim: np.ndarray, gen: np.ndarray, cover: float = 0.5) -> dict:
    """Per sim blob: does it still exist in G output? Bucketed by blob area.

    'kept' = at least `cover` of the blob's pixels are foreground in the output.
    'touched' = at least one pixel is, i.e. the blob was not wiped out entirely.
    """
    rows = []
    for s, g in zip(sim, gen):
        n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(
            (s > 0).astype(np.uint8), connectivity=8)
        gb = g > 0
        for i in range(1, n_lab):
            comp = lab == i
            area = int(stats[i, 4])
            inter = int((comp & gb).sum())
            rows.append((area, inter / area))
    rows = np.array(rows, dtype=float) if rows else np.zeros((0, 2))
    out = {"n_blobs": int(len(rows)), "cover_threshold": cover, "buckets": []}
    for lo, hi in zip(AREA_EDGES[:-1], AREA_EDGES[1:]):
        m = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
        n = int(m.sum())
        out["buckets"].append({
            "area": f"{lo}-{hi - 1}" if hi < 10 ** 9 else f"{lo}+",
            "n": n,
            "kept": float((rows[m, 1] >= cover).mean()) if n else float("nan"),
            "touched": float((rows[m, 1] > 0).mean()) if n else float("nan"),
            "mean_cover": float(rows[m, 1].mean()) if n else float("nan")})
    out["kept_overall"] = float((rows[:, 1] >= cover).mean()) if len(rows) else float("nan")
    out["touched_overall"] = float((rows[:, 1] > 0).mean()) if len(rows) else float("nan")
    return out


def panel(masks: np.ndarray, idx, cols: int, scale: int, label: str) -> np.ndarray:
    tiles = [np.pad(masks[i] * 255, 1, constant_values=90) for i in idx]
    rows = [np.concatenate(tiles[r:r + cols], 1) for r in range(0, len(tiles), cols)]
    g = np.concatenate(rows, 0)
    g = cv2.resize(g, (g.shape[1] * scale, g.shape[0] * scale),
                   interpolation=cv2.INTER_NEAREST)
    g = cv2.copyMakeBorder(g, 26, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
    cv2.putText(g, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1, cv2.LINE_AA)
    return g


def triptych(sim, gen, real, out_path, k=32, cols=8, scale=3, seed=0):
    """Same sim frames on the left and middle so the pair can be read across."""
    rng = np.random.default_rng(seed)
    si = rng.choice(len(sim), k, replace=False)
    ri = rng.choice(len(real), k, replace=False)
    sheet = np.concatenate([panel(sim, si, cols, scale, "sim (G input)"),
                            panel(gen, si, cols, scale, "G output"),
                            panel(real, ri, cols, scale, "real")], 1)
    cv2.imwrite(out_path, sheet)
    print(f"grid -> {out_path}")


def fmt(d):
    return (f"{d['mean']:.4f} ± {d['std']:.4f}   "
            f"p5 {d['p5']:.3f} | p50 {d['p50']:.3f} | p95 {d['p95']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v0/last.pt")
    ap.add_argument("--sim", default="out/sim/sim_masks.npz")
    ap.add_argument("--real", default="out/real/real_masks.npz")
    ap.add_argument("--out", default="out/eval_v0")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sim = np.load(a.sim)["masks"]
    real = np.load(a.real)["masks"]
    G = load_G(a.ckpt, a.device)
    gen = translate(G, sim, a.device)
    np.savez_compressed(os.path.join(a.out, "gen_masks.npz"), masks=gen)

    res = {}
    j = iou(sim, gen)
    res["geometry_iou"] = {"mean": float(j.mean()), "std": float(j.std()),
                           "p5": float(np.percentile(j, 5)),
                           "p50": float(np.median(j)),
                           "p95": float(np.percentile(j, 95)),
                           "frac_below_0.5": float((j < 0.5).mean())}
    res["geometry_tol1"] = tolerant(sim, gen, 1)
    t = res["geometry_tol1"]
    print(f"\n1) geometry IoU (sim vs G, thr 0.5): mean {j.mean():.4f}  "
          f"p5 {np.percentile(j, 5):.3f}  p50 {np.median(j):.3f}  "
          f"<0.5 in {(j < 0.5).mean():.1%} of frames")
    print(f"   with 1px slack: IoU {t['iou_dilated']:.4f}  "
          f"precision {t['precision']:.4f} (G px near a sim px)  "
          f"recall {t['recall']:.4f} (sim px near a G px)")

    res["diversity"] = diversity(G, sim, a.device)
    d = res["diversity"]
    print(f"\n2) noise diversity ({d['draws']} draws, n={d['n']}): "
          f"pixel disagree {d['pixel_disagree']:.5f}, "
          f"within-foreground {d['fg_disagree']:.4f}, "
          f"{d['unstable_px_per_frame']:.1f} unstable px/frame "
          f"({d['unstable_frac_of_fg']:.1%} of fg)")

    res["stats"] = {"sim": maskstats.summarize(sim),
                    "gen": maskstats.summarize(gen),
                    "real": maskstats.summarize(real)}
    print(f"\n3) {'metric':24s} {'sim':30s} {'G output':30s} real")
    for key in ("pixel_ratio", "thickness", "thickness_ratio"):
        print(f"   {key:22s} " + " ".join(
            f"{res['stats'][k][key]['mean']:.4f}±{res['stats'][k][key]['std']:.4f} "
            f"(p50 {res['stats'][k][key]['p50']:.2f}){'':3s}"
            for k in ("sim", "gen", "real")))
    for k in ("sim", "gen", "real"):
        h = res["stats"][k]["n_blobs"]["hist"]
        tot = sum(h.values())
        print(f"   n_blobs {k:6s} " + "  ".join(
            f"{a_}:{b * 100 // tot}%" for a_, b in sorted(h.items())[:6]))

    res["survival"] = survival(sim, gen)
    s = res["survival"]
    print(f"\n4) sim blob survival in G output ({s['n_blobs']} blobs, "
          f"kept = >={s['cover_threshold']:.0%} covered)")
    print(f"   {'area(px)':10s} {'n':>7s} {'kept':>8s} {'touched':>9s} {'mean cover':>11s}")
    for b in s["buckets"]:
        if b["n"]:
            print(f"   {b['area']:10s} {b['n']:7d} {b['kept']:7.1%} "
                  f"{b['touched']:8.1%} {b['mean_cover']:10.3f}")
    print(f"   overall    {s['n_blobs']:7d} {s['kept_overall']:7.1%} "
          f"{s['touched_overall']:8.1%}")

    triptych(sim, gen, real, os.path.join(a.out, "grid_sim_gen_real.png"))
    with open(os.path.join(a.out, "eval.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nwrote {a.out}/eval.json")


if __name__ == "__main__":
    main()
