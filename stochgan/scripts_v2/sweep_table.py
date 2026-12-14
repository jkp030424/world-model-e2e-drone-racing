"""Put the sweep runs, v1 and the GateNet baseline in one table, and rank them.

The five criteria, in the priority order they were set in:

  1 fake blobs per frame <= 0.5          (post-processing allowed)
  2 next gate, 8px+, full deletion 0%
  3 per-blob thickness CHANGE within +-10% of GateNet's own ground-truth ->
    output change, by category and size bucket
  4 geometry IoU within +-0.05 of the GateNet baseline
  5 the discriminator loss does not pin to 0

Criterion 1 is also the gate on continuing at all: if no run meets it even with
post-processing, the long run does not start.

Ranking is lexicographic in that order, so a run that fixes the speckle beats
one with prettier thickness. Ties go to the variant that needs no
post-processing, since that is one less thing to port.

Two arms are in the table that are not generators: `identity` (NO GAN -- the
render passed through) and `jitter` (SIMPLE NOISE -- 1px boundary jitter plus
dots at GateNet's false-positive rate). They are the controls. If identity
already passes everything, the GAN has nothing to add and the table says so in
as many words.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts_v2"))

import metrics_v2 as M                                      # noqa: E402

FAKE_MAX = 0.5
IOU_BAND = 0.05
THICK_TOL = 0.10


MIN_CELL_N = 20        # cells thinner than this are reported but do not decide


def cells(v: dict) -> list[tuple[str, str, dict]]:
    out = []
    for cat in M.CATS:
        for bn in M.SIZE_NAMES:
            c = v["thickness_vs_baseline"].get(cat, {}).get(bn)
            if c:
                out.append((cat, bn, c))
    return out


def judge(v: dict, base_iou: float, d_collapsed: bool) -> dict:
    cs = cells(v)
    big = [c for _, _, c in cs if c["n"] >= MIN_CELL_N]
    ok = [c for c in big if c["within_10pct"]]
    return {
        "c1_fake": v["fake_blobs"]["per_frame_mean"] <= FAKE_MAX,
        "c2_next8": v["next_deleted_ge8"] == 0.0,
        "c3_all_cells": bool(big) and len(ok) == len(big),
        "c3_n_ok": len(ok),
        "c3_n_cells": len(big),
        "c3_n_ok_any": sum(1 for _, _, c in cs if c["within_10pct"]),
        "c3_n_any": len(cs),
        "c4_iou": abs(v["geometry_iou"]["mean"] - base_iou) <= IOU_BAND,
        "c5_d_alive": not d_collapsed,
    }


def rank_key(j: dict, v: dict):
    return (j["c1_fake"], j["c2_next8"], j["c3_all_cells"], j["c3_n_ok"],
            j["c4_iou"], j["c5_d_alive"], -v["fake_blobs"]["per_frame_mean"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", nargs="+", required=True,
                    help="eval.json paths, in the order to display")
    ap.add_argument("--baseline", default="out/v2/baseline/baseline.json")
    ap.add_argument("--out", default="out/v2/sweep_table.json")
    a = ap.parse_args()

    base = json.load(open(a.baseline))
    base_iou = base["geometry_iou"]["mean"]
    base_fake = base["fake_blobs"]["per_frame_mean"]

    runs = []
    for p in a.evals:
        if not os.path.exists(p):
            print(f"skipping {p}: not found")
            continue
        e = json.load(open(p))
        for var in ("raw", "despeckled"):
            v = e["variants"][var]
            j = judge(v, base_iou, e.get("d_collapsed", False))
            runs.append({"tag": e["tag"], "variant": var, "eval": p,
                         "epoch": e["epoch"], "v": v, "j": j,
                         "last_loss": e.get("last_loss"),
                         "d_collapsed": e.get("d_collapsed")})

    print(f"GateNet baseline: fake {base_fake:.3f}/frame, "
          f"strict IoU {base_iou:.4f}, 1px IoU "
          f"{base['geometry_tol1']['iou_dilated']:.4f}")
    print(f"criteria: fake <= {FAKE_MAX}  |  next-8px deletion == 0%  |  "
          f"thickness +-{THICK_TOL:.0%}  |  IoU within +-{IOU_BAND} of baseline"
          f"  |  d loss > 0.01\n")

    w = 22
    print(f"{'run / variant':{w}s} {'fake/fr':>8s} {'next8':>7s} {'next4-7':>8s} "
          f"{'IoU':>7s} {'IoU1px':>7s} {'thick':>7s} {'1blob':>7s} "
          f"{'pxratio':>8s} {'div':>7s} {'d_a':>7s} {'g_adv':>7s}")
    for r in runs:
        v = r["v"]
        ll = r["last_loss"] or {}
        pooled = v["thickness_change_pooled"].get("mean_of_ratios")
        print(f"{r['tag'] + ' / ' + r['variant']:{w}s} "
              f"{v['fake_blobs']['per_frame_mean']:8.3f} "
              f"{v['next_deleted_ge8']:6.1%} {v['next_deleted_4_7']:7.1%} "
              f"{v['geometry_iou']['mean']:7.4f} "
              f"{v['geometry_tol1']['iou_dilated']:7.4f} "
              f"{(pooled if pooled is not None else float('nan')):7.3f} "
              f"{v['shape_gen']['one_blob_frac']:6.1%} "
              f"{v['shape_gen']['pixel_ratio']:8.4f} "
              f"{v['diversity']['fg_disagree']:7.4f} "
              f"{ll.get('d_a', float('nan')):7.4f} "
              f"{ll.get('g_adv', float('nan')):7.3f}")
    print(f"  (thick = pooled thickness-change ratio over surviving blobs; "
          f"GateNet {(base.get('thickness_change_pooled') or {}).get('mean_of_ratios', float('nan')):.3f}. "
          f"div = foreground disagreement over noise draws)")

    print(f"\n{'run / variant':{w}s} {'c1 fake':>8s} {'c2 next8':>9s} "
          f"{'c3 thick':>9s} {'c3 cells':>9s} {'c4 IoU':>7s} {'c5 D':>6s}  verdict")
    for r in runs:
        j = r["j"]
        f = lambda b: "PASS" if b else "fail"
        n_pass = sum(1 for k in ("c1_fake", "c2_next8", "c3_all_cells",
                                 "c4_iou", "c5_d_alive") if j[k])
        print(f"{r['tag'] + ' / ' + r['variant']:{w}s} {f(j['c1_fake']):>8s} "
              f"{f(j['c2_next8']):>9s} {f(j['c3_all_cells']):>9s} "
              f"{str(j['c3_n_ok']) + '/' + str(j['c3_n_cells']):>9s} "
              f"{f(j['c4_iou']):>7s} {f(j['c5_d_alive']):>6s}  {n_pass}/5")
    print(f"  (c3 cells = cells with >= {MIN_CELL_N} blobs that are within "
          f"+-{THICK_TOL:.0%} of GateNet's ratio, out of those that qualify)")

    print(f"\nthickness-change ratio per cell (survivors; GateNet's ratio in "
          f"brackets, * = outside +-{THICK_TOL:.0%})")
    hdr = [(cat, bn) for cat in M.CATS for bn in M.SIZE_NAMES]
    for r in runs:
        v = r["v"]
        print(f"  {r['tag']} / {r['variant']}")
        for cat in M.CATS:
            line = []
            for bn in M.SIZE_NAMES:
                c = v["thickness_vs_baseline"].get(cat, {}).get(bn)
                if not c:
                    line.append(f"{bn}:{'-':>13s}")
                else:
                    mark = "" if c["within_10pct"] else "*"
                    line.append(f"{bn}:{c['gen_ratio']:.2f}[{c['ref_ratio']:.2f}]"
                                f"{c['rel_err']:+.0%}{mark} n={c['n']}")
            print(f"    {cat:11s} " + "  ".join(line))

    ordered = sorted(runs, key=lambda r: rank_key(r["j"], r["v"]), reverse=True)
    # a variant that needs no post-processing wins an otherwise exact tie
    best = ordered[0]
    for r in ordered:
        if rank_key(r["j"], r["v"]) == rank_key(best["j"], best["v"]) \
                and r["variant"] == "raw":
            best = r
            break

    print(f"\nranking (priority order)")
    for i, r in enumerate(ordered, 1):
        print(f"  {i}. {r['tag']} / {r['variant']}")
    gan = [r for r in runs if r["tag"] not in ("identity", "jitter")]
    gate = any(r["j"]["c1_fake"] for r in gan) if gan else False
    print(f"\ncriterion 1 (fake blobs <= {FAKE_MAX}) met by at least one "
          f"trained run: {'YES' if gate else 'NO'}")
    best_gan = max(gan, key=lambda r: rank_key(r["j"], r["v"])) if gan else None
    if best_gan:
        print(f"best trained run: {best_gan['tag']} / {best_gan['variant']} "
              f"({best_gan['eval']}, epoch {best_gan['epoch']})")
    if not gate:
        print("-> criterion 1 is unmet by every trained run.")

    # the control question, stated plainly either way
    ident = [r for r in runs if r["tag"] == "identity"]
    if ident:
        passes = [r for r in ident
                  if all(r["j"][k] for k in ("c1_fake", "c2_next8",
                                             "c3_all_cells", "c4_iou"))]
        if passes:
            p = passes[0]
            print(f"\nNO-GAN CONTROL: identity / {p['variant']} already meets "
                  f"criteria 1-4 (c5 does not apply -- there is no "
                  f"discriminator).")
            print(f"  The sim render on its own satisfies the acceptance bar, "
                  f"so on these criteria the GAN is not required; any trained "
                  f"run has to be judged on what it adds beyond this, not on "
                  f"passing.")
        else:
            miss = [k for k in ("c1_fake", "c2_next8", "c3_all_cells", "c4_iou")
                    if not ident[0]["j"][k]]
            print(f"\nNO-GAN CONTROL: identity does NOT meet the criteria "
                  f"(fails {', '.join(miss)}), so the bar is not trivially "
                  f"satisfied by the input.")

    with open(a.out, "w") as f:
        json.dump({"baseline": {"fake_per_frame": base_fake,
                                "geometry_iou": base_iou},
                   "criteria": {"fake_max": FAKE_MAX, "iou_band": IOU_BAND,
                                "thickness_tol": THICK_TOL},
                   "runs": [{k: r[k] for k in
                             ("tag", "variant", "eval", "epoch", "j",
                              "last_loss", "d_collapsed")} for r in runs],
                   "ranking": [f"{r['tag']}/{r['variant']}" for r in ordered],
                   "gate_criterion_1_met_by_trained_run": gate,
                   "best_overall": f"{best['tag']}/{best['variant']}",
                   "best_trained": (f"{best_gan['tag']}/{best_gan['variant']}"
                                    if best_gan else None),
                   "best_trained_eval": best_gan["eval"] if best_gan else None,
                   "min_cell_n": MIN_CELL_N}, f, indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
