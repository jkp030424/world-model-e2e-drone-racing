"""Score one v2 pipeline on the held-out t30 sim set, raw and de-speckled.

`--source` picks what is being scored, so the comparison arms go through the
same metric code as the generators rather than through a second script:

  ckpt       a trained generator (--ckpt)
  identity   NO GAN. The sim render passed straight through. This is the arm
             that says whether the GAN earns its place at all: if the input
             already meets the criteria, a generator that merely does less harm
             than itself is not an improvement.
  jitter     SIMPLE NOISE. 1px random boundary jitter plus injected dots at
             GateNet's own false-positive rate. A crude non-learned stand-in
             for "add sensor-like noise", to show which of the generator's
             numbers need a GAN and which need only a random number.

The six things that decide whether a run is usable:

  1 fake blobs        output components overlapping nothing in the input. v1's
                      measured failure: 5.25/frame against GateNet's 0.06
  2 next-gate loss    full deletion of the gate the drone is flying at, 8px+
                      and 4-7px kept apart -- 8px+ is the one that must stay 0%
  3 thickness CHANGE  per blob, input -> output, by category and size bucket,
                      against GateNet's own ground-truth -> output change.
                      NOT absolute thickness against the real set: the sim's
                      small blobs are mostly clipped fragments of near gates
                      and the real set's are mostly small gates, so the two
                      differ at a given apparent size by composition. What both
                      pipelines can be held to is leaving the band alone.
  4 geometry IoU      strict and with 1px slack, input vs output. The sim
                      render plays ground truth and the output plays GateNet's
                      output, so this compares against the baseline's own IoU.
  5 domain shape      1-blob frames, pixel ratio, noise diversity
  6 training loss     last epoch's d/g, to see whether D collapsed again

Everything is reported twice: on the raw 0.5 binarisation, and after one
de-speckle pass (metrics_v2.despeckle). The post-processed column is legitimate
to judge on because the same single convolution can run in the flight loop.

The blob table (which gate each input blob came from, which gate is next) is
read from the cache built by blob_table_v2.py, so every arm is scored against
a bit-identical table.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts_v2"))

import metrics_v2 as M                                      # noqa: E402
from stochgan import models                                 # noqa: E402

MIN_REF_N = 5          # below this the baseline cell is too thin to be a reference
THICK_TOL = 0.10


# ------------------------------------------------------------------- sources

@torch.no_grad()
def g_outputs(ckpt: str, masks: np.ndarray, device: str, draws: int,
              seed: int = 0, batch: int = 256):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ar = ck.get("args", {})
    G = models.NoisyGenerator(ngf=ar.get("ngf", 32), n_blocks=ar.get("blocks", 6))
    G.load_state_dict(ck["G"])
    G.eval().to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    outs = []
    for _ in range(draws):
        acc = []
        for s in range(0, len(masks), batch):
            x = torch.from_numpy(masks[s:s + batch].astype(np.float32))
            x = models.to_pm1(x.unsqueeze(1).to(device))
            y = G(x, G.sample_noise(x, generator=gen))
            acc.append(models.binarize(y)[:, 0].cpu().numpy())
        outs.append(np.concatenate(acc))
    print(f"{ckpt}: epoch {ck.get('epoch')}, {draws} noise draws")
    return np.stack(outs).astype(np.uint8), ck


def identity_outputs(masks: np.ndarray, draws: int):
    """NO GAN: the render itself. Deterministic, so every draw is the same."""
    print(f"source=identity: the sim render passed through unchanged "
          f"({draws} identical draws)")
    return np.repeat((masks > 0).astype(np.uint8)[None], draws, axis=0), {}


def jitter_outputs(masks: np.ndarray, draws: int, size: int, blank: int,
                   seed: int = 0, q: float = 0.5, fp_rate: float = 0.06,
                   clearance: int = 2):
    """SIMPLE NOISE: 1px boundary jitter + dots at GateNet's own FP rate.

    Boundary jitter: every pixel in the 1px ring just outside the mask is
    turned on with probability q, and every pixel in the 1px ring just inside
    is turned off with probability q. So each boundary pixel independently
    moves in or out by one -- the crudest thing that could be called "edge
    noise", with no spatial correlation at all.

    Dots: with probability `fp_rate` per frame, one single-pixel blob is placed
    uniformly in the live area at least `clearance` px from any existing ink,
    which reproduces GateNet's measured 0.06 false positives per frame. The
    dots are 1 px where GateNet's are 5 px at the median, so this arm matches
    the baseline's fake-blob COUNT, not its sizes.

    The letterbox rows are never written: real masks have no ink there, and
    neither does the sim.
    """
    print(f"source=jitter: boundary jitter q={q}, injected dots "
          f"{fp_rate}/frame (1px, >={clearance}px clear), {draws} draws")
    k3 = np.ones((3, 3), np.uint8)
    rng = np.random.default_rng(seed)
    live = np.zeros((size, size), bool)
    live[blank:size - blank, :] = True
    outs = []
    for _ in range(draws):
        acc = np.empty_like(masks, dtype=np.uint8)
        for i, m in enumerate(masks):
            b = (m > 0).astype(np.uint8)
            dil = cv2.dilate(b, k3)
            ero = cv2.erode(b, k3)
            outer = (dil > 0) & (b == 0) & live
            inner = (b > 0) & (ero == 0)
            o = b.astype(bool).copy()
            o[outer & (rng.random((size, size)) < q)] = True
            o[inner & (rng.random((size, size)) < q)] = False
            if rng.random() < fp_rate:
                far = live & ~(cv2.dilate(o.astype(np.uint8),
                                          np.ones((2 * clearance + 1,) * 2,
                                                  np.uint8)) > 0)
                idx = np.flatnonzero(far)
                if len(idx):
                    yy, xx = np.unravel_index(rng.choice(idx), (size, size))
                    o[yy, xx] = True
            acc[i] = o
        outs.append(acc)
    return np.stack(outs), {}


# ------------------------------------------------------------------- scoring

def score_blobs(rows, masks, gen) -> list[dict]:
    """Per (input blob, noise draw): survived? substantially? how thick now?"""
    ker5 = np.ones((5, 5), np.uint8)
    lab_cache: dict[int, np.ndarray] = {}
    out = []
    for r in rows:
        i = r["frame"]
        if i not in lab_cache:
            lab_cache[i] = cv2.connectedComponentsWithStats(
                (masks[i] > 0).astype(np.uint8), 8)[1]
        comp = lab_cache[i] == r["label"]
        n_px = int(comp.sum())
        near = cv2.dilate(comp.astype(np.uint8), ker5) > 0
        surv, subs, th = [], [], []
        for d in range(len(gen)):
            o = gen[d, i] > 0
            inter = int((comp & o).sum())
            surv.append(inter > 0)
            subs.append(inter >= 0.5 * n_px)
            # thickness of whatever was drawn *there*, not of the whole frame
            th.append(M.thickness(o & near))
        q = dict(r)
        q.update({"n_px": n_px, "survive": float(np.mean(surv)),
                  "substantial": float(np.mean(subs)),
                  "thick_out_draws": th, "thick_out": float(np.mean(th))})
        out.append(q)
    return out


def deletion_table(scored, key=None) -> dict:
    """size bucket -> n, survival, substantial, full-deletion, thickness in/out."""
    out = {}
    for bi, bn in enumerate(M.SIZE_NAMES):
        sel = [r for r in scored if r["bucket"] == bi
               and (key is None or r[key])]
        if not sel:
            out[bn] = {"n": 0}
            continue
        sv = np.array([r["survive"] for r in sel])
        out[bn] = {"n": len(sel), "survive": float(sv.mean()),
                   "substantial": float(np.mean([r["substantial"] for r in sel])),
                   "deleted": float(1 - sv.mean()),
                   "thick_in": float(np.mean([r["thick_in"] for r in sel])),
                   "thick_out": float(np.mean([r["thick_out"] for r in sel]))}
    return out


def ge8_deleted(table: dict) -> float:
    """Full-deletion rate pooled by blob count over every bucket from 8px up."""
    num = den = 0.0
    for bn in ("8-11", "12-15", "16-23", "24+"):
        d = table.get(bn, {"n": 0})
        if d["n"]:
            num += d["deleted"] * d["n"]
            den += d["n"]
    return float(num / den) if den else float("nan")


def compare_thickness(gen_tbl: dict, base: dict | None) -> dict:
    """G's thickness-change ratio against GateNet's, cell by cell.

    The baseline has no side-on category (no view angle on a photograph), so
    C_sideon is compared against the baseline's A_far -- both are blobs clear
    of the frame edge, which v1's baseline did too. A baseline cell with fewer
    than MIN_REF_N blobs is not a usable reference, so those fall back to the
    baseline's pooled ratio, and the fallback is recorded per cell.
    """
    if not base:
        return {}
    bt = base.get("thickness_change", {})
    pooled = (base.get("thickness_change_pooled") or {}).get("mean_of_ratios")
    out = {}
    for cat in M.CATS:
        ref_cat = "A_far" if cat == "C_sideon" else cat
        out[cat] = {}
        for bn in M.SIZE_NAMES:
            g = gen_tbl.get(cat, {}).get(bn, {"n": 0})
            if not g["n"] or g["mean_of_ratios"] is None:
                continue
            b = bt.get(ref_cat, {}).get(bn, {"n": 0})
            if b.get("n", 0) >= MIN_REF_N and b.get("mean_of_ratios"):
                ref, src = b["mean_of_ratios"], f"{ref_cat}/{bn}"
            elif pooled:
                ref, src = pooled, "pooled"
            else:
                continue
            rel = g["mean_of_ratios"] / ref - 1.0
            out[cat][bn] = {"n": g["n"], "gen_ratio": g["mean_of_ratios"],
                            "ref_ratio": ref, "ref_source": src,
                            "rel_err": float(rel),
                            "within_10pct": bool(abs(rel) <= THICK_TOL)}
    return out


def diversity(gen: np.ndarray) -> dict:
    """Pairwise disagreement over the noise draws, as eval_v0.diversity."""
    k, n = gen.shape[0], gen.shape[1]
    flat = (gen.reshape(k, n, -1) > 0)
    pair, pair_fg = [], []
    for i in range(k):
        for j in range(i + 1, k):
            d = flat[i] != flat[j]
            pair.append(d.mean(1))
            un = (flat[i] | flat[j]).sum(1)
            pair_fg.append(d.sum(1) / np.maximum(un, 1))
    frac_on = flat.mean(0)
    unstable = ((frac_on > 0) & (frac_on < 1)).sum(1)
    always = (frac_on == 1).sum(1)
    return {"draws": k, "n": int(n),
            "pixel_disagree": float(np.mean(pair)) if pair else 0.0,
            "fg_disagree": float(np.mean(pair_fg)) if pair_fg else 0.0,
            "unstable_px_per_frame": float(unstable.mean()),
            "unstable_frac_of_fg": float(unstable.sum() /
                                         max(1, unstable.sum() + always.sum()))}


def variant_metrics(name, sim, gen, real_shape, size, blank, rows, base):
    res = {"variant": name}
    res["fake_blobs"] = M.fake_blobs(sim, gen, size, blank)

    scored = score_blobs(rows, sim, gen)
    res["deletion_all"] = deletion_table(scored)
    res["deletion_next"] = deletion_table(scored, key="is_next")
    res["next_deleted_ge8"] = ge8_deleted(res["deletion_next"])
    res["next_deleted_4_7"] = res["deletion_next"].get("4-7", {}).get(
        "deleted", float("nan"))

    res["thickness_change"] = M.thickness_change_table(scored)
    res["thickness_change_next"] = M.thickness_change_table(
        [r for r in scored if r["is_next"]])
    res["thickness_change_pooled"] = M.pooled_thickness_change(scored)
    res["thickness_vs_baseline"] = compare_thickness(res["thickness_change"], base)

    js, tol = [], []
    for d in range(len(gen)):
        js.append(M.iou(sim, gen[d]))
        tol.append(M.tolerant(sim, gen[d], 1))
    j = np.concatenate(js)
    res["geometry_iou"] = {"mean": float(j.mean()), "std": float(j.std()),
                           "p5": float(np.percentile(j, 5)),
                           "p50": float(np.median(j)),
                           "frac_below_0.5": float((j < 0.5).mean())}
    res["geometry_tol1"] = {k: float(np.mean([t[k] for t in tol]))
                            for k in ("iou_dilated", "precision", "recall")}

    sh = [M.frame_shape_stats(gen[d]) for d in range(len(gen))]
    res["shape_gen"] = {
        "pixel_ratio": float(np.mean([s["pixel_ratio"] for s in sh])),
        "blobs_per_frame": float(np.mean([s["blobs_per_frame"] for s in sh])),
        "one_blob_frac": float(np.mean([s["one_blob_frac"] for s in sh]))}
    res["shape_real"] = real_shape
    res["diversity"] = diversity(gen)
    return res


def print_variant(r: dict, base: dict | None) -> None:
    f = r["fake_blobs"]
    print(f"\n--- {r['variant']} ---")
    print(f"1) fake blobs      {f['per_frame_mean']:.3f}/frame   "
          f"(median {f['per_frame_median']:.0f}, p95 {f['per_frame_p95']:.0f}, "
          f"{f['frac_frames_clean']:.0%} of frames clean, "
          f"<=3px {(f['frac_le_3px'] or 0):.0%})")
    if base:
        b = base["fake_blobs"]["per_frame_mean"]
        print(f"   {'':15s} GateNet baseline {b:.3f}/frame  -> "
              f"{f['per_frame_mean'] / max(b, 1e-9):.1f}x")
    print(f"2) next gate       full deletion  8px+ {r['next_deleted_ge8']:.1%}   "
          f"4-7px {r['next_deleted_4_7']:.1%}")
    print(f"   {'size':8s} {'n':>5s} {'survive':>8s} {'subst':>7s} "
          f"{'deleted':>8s} {'thick in>out':>14s}")
    for bn in M.SIZE_NAMES:
        d = r["deletion_next"][bn]
        if d["n"]:
            print(f"   {bn:8s} {d['n']:5d} {d['survive']:7.1%} "
                  f"{d['substantial']:6.1%} {d['deleted']:7.1%} "
                  f"{d['thick_in']:6.2f} > {d['thick_out']:5.2f}")
    print(f"3) thickness change (survivors), vs GateNet's GT->output ratio")
    print(f"   {'cat':11s} {'size':7s} {'n':>5s} {'ratio':>7s} {'GateNet':>8s} "
          f"{'rel err':>9s} {'+-10%':>6s}  ref")
    for cat in M.CATS:
        for bn in M.SIZE_NAMES:
            c = r["thickness_vs_baseline"].get(cat, {}).get(bn)
            if not c:
                continue
            print(f"   {cat:11s} {bn:7s} {c['n']:5d} {c['gen_ratio']:7.3f} "
                  f"{c['ref_ratio']:8.3f} {c['rel_err']:+8.1%} "
                  f"{'OK' if c['within_10pct'] else 'no':>6s}  {c['ref_source']}")
    p = r["thickness_change_pooled"]
    pn = r["thickness_change_next"]
    bp = (base or {}).get("thickness_change_pooled", {}).get("mean_of_ratios")
    print(f"   pooled      all     {p['n']:5d} "
          f"{(p['mean_of_ratios'] or float('nan')):7.3f} "
          f"{(bp or float('nan')):8.3f}  "
          f"(ratio of means {p['ratio_of_means']:.3f}, "
          f"in {p['thick_in']:.2f} -> out {p['thick_out']:.2f})")
    g, t = r["geometry_iou"], r["geometry_tol1"]
    print(f"4) geometry IoU    strict {g['mean']:.4f} (p50 {g['p50']:.3f}, "
          f"<0.5 {g['frac_below_0.5']:.1%})   "
          f"1px slack {t['iou_dilated']:.4f} "
          f"(prec {t['precision']:.3f} rec {t['recall']:.3f})")
    if base:
        bg = base["geometry_iou"]["mean"]
        bt_ = base["geometry_tol1"]["iou_dilated"]
        print(f"   {'':15s} GateNet baseline strict {bg:.4f}  1px {bt_:.4f}  "
              f"-> delta {g['mean'] - bg:+.4f} / {t['iou_dilated'] - bt_:+.4f}")
    s, sr, d = r["shape_gen"], r["shape_real"], r["diversity"]
    print(f"5) domain shape    1-blob {s['one_blob_frac']:.1%} "
          f"(real {sr['one_blob_frac']:.1%})   "
          f"pixel ratio {s['pixel_ratio']:.4f} (real {sr['pixel_ratio']:.4f})   "
          f"blobs/frame {s['blobs_per_frame']:.2f} (real {sr['blobs_per_frame']:.2f})")
    print(f"   noise diversity  fg disagree {d['fg_disagree']:.4f}, "
          f"{d['unstable_px_per_frame']:.1f} unstable px/frame "
          f"({d['unstable_frac_of_fg']:.1%} of fg)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="ckpt",
                    choices=["ckpt", "identity", "jitter"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--sim", default="out/v2/sim_t30_eval/sim_masks.npz")
    ap.add_argument("--real", default="out/v2/real/real_masks.npz")
    ap.add_argument("--table", default="out/v2/sim_t30_eval/blob_table.json")
    ap.add_argument("--baseline", default="out/v2/baseline/baseline.json")
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--min-neighbours", type=int, default=2)
    ap.add_argument("--jitter-q", type=float, default=0.5)
    ap.add_argument("--jitter-fp-rate", type=float, default=0.06)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.source == "ckpt" and not a.ckpt:
        raise SystemExit("--source ckpt needs --ckpt")

    sim = np.load(a.sim)["masks"]
    real = np.load(a.real)["masks"]
    tbl = json.load(open(a.table))
    rows = tbl["rows"]
    size, blank = int(tbl["size"]), int(tbl["blank_rows"])
    base = json.load(open(a.baseline)) if os.path.exists(a.baseline) else None
    if tbl["sim"] != a.sim:
        raise SystemExit(f"blob table was built for {tbl['sim']}, not {a.sim}")
    print(f"sim {sim.shape} (held out)  real {real.shape}  "
          f"{len(rows)} input blobs")

    if a.source == "ckpt":
        gen, ck = g_outputs(a.ckpt, sim, a.device, a.draws)
    elif a.source == "identity":
        # one draw is enough for a deterministic arm, but keep the shape so the
        # metric code and the draw-averaging are identical across arms
        gen, ck = identity_outputs(sim, a.draws)
    else:
        gen, ck = jitter_outputs(sim, a.draws, size, blank,
                                 q=a.jitter_q, fp_rate=a.jitter_fp_rate)

    gen_ds = M.despeckle(gen.reshape(-1, size, size),
                         a.min_neighbours).reshape(gen.shape)
    white = int((gen > 0).sum())
    removed = white - int((gen_ds > 0).sum())
    print(f"de-speckle (<{a.min_neighbours} white 8-neighbours): "
          f"{removed} of {white} white pixels removed "
          f"({removed / max(1, white):.2%})")

    real_shape = M.frame_shape_stats(real)
    res = {"tag": a.tag or a.source, "source": a.source, "ckpt": a.ckpt,
           "epoch": int(ck.get("epoch", -1)) if ck else -1,
           "train_args": ck.get("args", {}) if ck else {},
           "sim": a.sim, "real": a.real, "draws": a.draws,
           "despeckle_min_neighbours": a.min_neighbours,
           "despeckle_px_removed_frac": removed / max(1, white),
           "jitter": ({"q": a.jitter_q, "fp_rate": a.jitter_fp_rate}
                      if a.source == "jitter" else None),
           "variants": {}}

    for name, g in (("raw", gen), ("despeckled", gen_ds)):
        v = variant_metrics(name, sim, g, real_shape, size, blank, rows, base)
        res["variants"][name] = v
        print_variant(v, base)

    hp = os.path.join(os.path.dirname(a.ckpt), "history.json") if a.ckpt else ""
    if hp and os.path.exists(hp):
        h = json.load(open(hp))
        last = h[-1]
        res["last_loss"] = last
        res["d_collapsed"] = bool(min(last["d_a"], last["d_b"]) < 0.01)
        print(f"\n6) last epoch {last['epoch']}: g_adv {last['g_adv']:.3f}  "
              f"cycle {last['cycle']:.4f}  d_a {last['d_a']:.4f}  "
              f"d_b {last['d_b']:.4f}"
              + (f"  id {last['identity']:.4f}" if last.get("identity") else "")
              + (f"  tv {last['tv']:.4f}" if last.get("tv") else "")
              + ("   D COLLAPSED (<0.01)" if res["d_collapsed"] else "   D alive"))
    else:
        res["last_loss"] = None
        res["d_collapsed"] = False          # no discriminator to collapse
        print(f"\n6) no training history ({a.source} has no discriminator)")

    np.savez_compressed(os.path.join(a.out, "gen_masks.npz"),
                        raw=gen[0], despeckled=gen_ds[0])
    with open(os.path.join(a.out, "eval.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nwrote {a.out}/eval.json")


if __name__ == "__main__":
    main()
