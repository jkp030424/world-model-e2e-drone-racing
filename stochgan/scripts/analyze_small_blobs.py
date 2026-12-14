"""What does the v1 generator do to small blobs, and is that harmful?

"Small blobs disappear" was v0's headline failure, but it lumps together three
very different things, and only one of them matters to the policy:

  A  far gate       whole gate, seen head-on, just distant. Losing one costs
                    the policy its forward plan.
  B  clipped piece  a near gate running off the frame. The gate is still there
                    in the middle of the image; the fragment is redundant.
  C  side-on gate   a gate seen nearly edge-on. Usually one the drone has
                    already passed or is not heading for.

So every blob is traced back to the gate that produced it, labelled, and then
followed into the generator's output. The flight order is reconstructed from
the trajectory so "the gate we are actually flying at next" can be separated
out -- that subset is the one that decides whether this generator is safe.

GateNet on the real side is the control: it is the loss the system already
lives with, so a generator that deletes no more than GateNet does is not
introducing a new problem.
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
sys.path.insert(0, os.path.join(ROOT, "render_v1"))
sys.path.insert(0, ROOT)

import jax                                                    # noqa: E402
import jax.numpy as jnp                                       # noqa: E402
import camera_cfg                                             # noqa: E402
from render_api import track_team44up, camera_position        # noqa: E402
from skydreamer_render import augment                         # noqa: E402
from skydreamer_render.render import (fov_valid, render_mask,  # noqa: E402
                                      gate_rotation)
from stochgan import models                                   # noqa: E402

SIZE_EDGES = [4, 8, 12, 16, 24, 10 ** 9]
SIZE_NAMES = ["4-7", "8-11", "12-15", "16-23", "24+"]
CATS = ["A_far", "B_clipped", "C_sideon"]
GATENET = "/Users/jeongangpyo/Workspace/ai-project/capstone/gatenet"
REMAP = os.path.join(GATENET, "handoff_boseong/configs/remap_384x288_to_64.npz")


# ---------------------------------------------------------------- geometry

def size_bucket(ext: float) -> int | None:
    for i, (lo, hi) in enumerate(zip(SIZE_EDGES[:-1], SIZE_EDGES[1:])):
        if lo <= ext < hi:
            return i
    return None


def thickness(mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    m = mask.astype(np.uint8)
    dt = cv2.distanceTransform(cv2.copyMakeBorder(m, 1, 1, 1, 1,
                                                  cv2.BORDER_CONSTANT, value=0),
                               cv2.DIST_L2, 5)
    return 2.0 * float(dt.max())


def touches_edge(x, y, w, h, size, blank) -> bool:
    """Left/right image border, or the live-area boundary at the letterbox."""
    return bool(x == 0 or x + w == size or y <= blank or y + h - 1 >= size - blank - 1)


def gate_pass_order(p_ep: np.ndarray, track) -> list[tuple[int, int]]:
    """[(step, gate)] where the trajectory crosses a gate plane going forward.

    A sign change of the along-normal distance is not enough on its own: the
    drone flies past the *outside* of gates all the time. The crossing point
    has to land inside the opening, and it has to go in the +normal direction,
    which is the intended direction of travel.
    """
    pos = np.asarray(track.pos)
    yaw = np.asarray(track.yaw)
    inner = np.asarray(track.inner)
    R = np.asarray(gate_rotation(jnp.asarray(yaw)))
    n = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], -1)

    events = []
    for g in range(len(pos)):
        s = (p_ep - pos[g]) @ n[g]
        hit = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0))
        for t in hit:
            denom = s[t + 1] - s[t]
            al = 0.0 if abs(denom) < 1e-9 else -s[t] / denom
            pc = p_ep[t] + al * (p_ep[t + 1] - p_ep[t])
            loc = R[g] @ (pc - pos[g])
            if max(abs(loc[1]), abs(loc[2])) <= inner[g] / 2:
                events.append((int(t), g))
    return sorted(events)


# ---------------------------------------------------------------- sim side

def build_blob_table(args, masks, idx, c_e, rs, states):
    """One row per sim blob, with the gate it came from and its category."""
    track = track_team44up()
    size, fov = camera_cfg.IMAGE_SIZE, camera_cfg.FOV_DEG
    blank = camera_cfg.BLANK_ROWS
    fv = np.asarray(fov_valid(size, size, fov))
    p, q, w = states["p"][idx], states["q"][idx], states["omega_b"][idx]
    p_cam = np.asarray(jax.vmap(camera_position)(jnp.asarray(p), jnp.asarray(q)))

    # per-gate masks through the identical pipeline, for exact assignment
    def one_gate(pc, qq, ww, ce, s, tr):
        m = render_mask(pc, qq, ce, tr, size, size, 0.0)
        return augment.apply(m, ww, ce, s, jnp.array(False))
    batched = jax.jit(jax.vmap(one_gate, in_axes=(0, 0, 0, 0, 0, None)))

    G = track.pos.shape[0]
    per_gate = np.zeros((G, len(masks), size, size), np.uint8)
    for g in range(G):
        vis = np.zeros(G, bool)
        vis[g] = True
        tr = track._replace(visible=jnp.asarray(vis))
        out = []
        for s0 in range(0, len(masks), 512):
            sl = slice(s0, s0 + 512)
            out.append(np.asarray(batched(
                jnp.asarray(p_cam[sl]), jnp.asarray(q[sl]), jnp.asarray(w[sl]),
                jnp.asarray(c_e[sl]), jnp.asarray(rs[sl]), tr)))
        per_gate[g] = ((np.concatenate(out) * fv) > 0.5).astype(np.uint8)

    # view angle and range from the camera to each gate centre
    gpos = np.asarray(track.pos)
    gyaw = np.asarray(track.yaw)
    nrm = np.stack([np.cos(gyaw), np.sin(gyaw), np.zeros_like(gyaw)], -1)
    d = gpos[None] - p_cam[:, None]
    rng_m = np.linalg.norm(d, axis=-1)
    unit = d / np.maximum(rng_m[..., None], 1e-9)
    ang = np.degrees(np.arccos(np.clip(np.abs(np.einsum("fgi,gi->fg", unit, nrm)),
                                       0, 1)))

    # next gate along the flight, from plane crossings in the full trajectory
    ep_all, p_all = states["episode"], states["p"]
    ep_of = ep_all[idx]
    next_gate = np.full(len(idx), -1, np.int32)
    for ep in np.unique(ep_of):
        where = np.flatnonzero(ep_all == ep)
        events = gate_pass_order(p_all[where], track)
        base = where[0]
        for j in np.flatnonzero(ep_of == ep):
            local = idx[j] - base
            nxt = next((g for t, g in events if t >= local), None)
            if nxt is not None:
                next_gate[j] = nxt

    rows = []
    for i, m in enumerate(masks):
        b = (m > 0).astype(np.uint8)
        n_lab, lab, stt, _ = cv2.connectedComponentsWithStats(b, 8)
        for k in range(1, n_lab):
            x, y, bw, bh, area = stt[k]
            ext = max(bw, bh)
            bucket = size_bucket(ext)
            if bucket is None:
                continue
            comp = lab == k
            ov = [int((comp & (per_gate[g][i] > 0)).sum()) for g in range(G)]
            gi = int(np.argmax(ov))
            if ov[gi] == 0:
                continue
            edge = touches_edge(x, y, bw, bh, size, blank)
            a_deg = float(ang[i, gi])
            cat = ("B_clipped" if edge else
                   ("C_sideon" if a_deg >= args.side_deg else "A_far"))
            rows.append({"frame": i, "label": int(k), "gate": gi,
                         "extent": int(ext), "area": int(area),
                         "range_m": float(rng_m[i, gi]), "angle_deg": a_deg,
                         "edge": bool(edge), "bucket": bucket, "cat": cat,
                         "is_next": bool(next_gate[i] == gi),
                         "thick_in": thickness(comp)})
    have_next = int((next_gate >= 0).sum())
    print(f"{len(rows)} sim blobs in {len(masks)} frames; "
          f"next gate resolved for {have_next}/{len(idx)} frames "
          f"({have_next / len(idx):.0%})")
    return rows, per_gate, next_gate


# ---------------------------------------------------------------- generator

@torch.no_grad()
def g_outputs(ckpt, masks, device, draws, seed=0):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ar = ck.get("args", {})
    G = models.NoisyGenerator(ngf=ar.get("ngf", 32), n_blocks=ar.get("blocks", 6))
    G.load_state_dict(ck["G"])
    G.eval().to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    outs = []
    for d in range(draws):
        acc = []
        for s in range(0, len(masks), 256):
            x = torch.from_numpy(masks[s:s + 256].astype(np.float32))
            x = models.to_pm1(x.unsqueeze(1).to(device))
            y = G(x, G.sample_noise(x, generator=gen))
            acc.append(models.binarize(y)[:, 0].cpu().numpy())
        outs.append(np.concatenate(acc))
    print(f"{ckpt}: epoch {ck.get('epoch')}, {draws} noise draws")
    return np.stack(outs), G          # (draws, N, 64, 64) bool


def score_rows(rows, masks, gen, k_dilate=2):
    """For every (blob, noise draw): overlap, coverage, output thickness."""
    ker = np.ones((2 * k_dilate + 1,) * 2, np.uint8)
    lab_cache = {}
    for r in rows:
        i = r["frame"]
        if i not in lab_cache:
            lab_cache[i] = cv2.connectedComponentsWithStats(
                (masks[i] > 0).astype(np.uint8), 8)[1]
        comp = lab_cache[i] == r["label"]
        n_px = int(comp.sum())
        near = cv2.dilate(comp.astype(np.uint8), ker) > 0
        surv, subs, th = [], [], []
        for dcount in range(gen.shape[0]):
            o = gen[dcount, i]
            inter = int((comp & o).sum())
            surv.append(inter > 0)
            subs.append(inter >= 0.5 * n_px)
            # thickness of whatever the generator drew *there*, not of the
            # whole frame: a blob can survive as a thinner version of itself
            th.append(thickness(o & near))
        r["n_px"] = n_px
        r["survive"] = float(np.mean(surv))
        r["substantial"] = float(np.mean(subs))
        r["thick_out"] = float(np.mean(th))
    return rows


def aggregate(rows, key=None) -> dict:
    """cat x size bucket -> survival / substantial / deletion / thickness."""
    out = {}
    for cat in CATS:
        out[cat] = {}
        for bi, bn in enumerate(SIZE_NAMES):
            sel = [r for r in rows if r["cat"] == cat and r["bucket"] == bi
                   and (key is None or r[key])]
            if not sel:
                out[cat][bn] = {"n": 0}
                continue
            sv = np.array([r["survive"] for r in sel])
            sb = np.array([r["substantial"] for r in sel])
            ti = np.array([r["thick_in"] for r in sel])
            to = np.array([r["thick_out"] for r in sel])
            out[cat][bn] = {"n": len(sel), "survive": float(sv.mean()),
                            "substantial": float(sb.mean()),
                            "deleted": float(1 - sv.mean()),
                            "thick_in": float(ti.mean()),
                            "thick_out": float(to.mean())}
    return out


def print_table(agg, title, baseline=None):
    print(f"\n{title}")
    head = f"{'cat':11s} {'size':7s} {'n':>6s} {'survive':>9s} {'substant':>9s} " \
           f"{'deleted':>8s} {'thick in>out':>14s}"
    if baseline:
        head += f"  | {'GateNet surv':>12s} {'subst':>7s} {'n':>5s}"
    print(head)
    for cat in CATS:
        for bn in SIZE_NAMES:
            d = agg[cat][bn]
            if not d["n"]:
                continue
            line = (f"{cat:11s} {bn:7s} {d['n']:6d} {d['survive']:8.1%} "
                    f"{d['substantial']:8.1%} {d['deleted']:7.1%} "
                    f"{d['thick_in']:6.2f} > {d['thick_out']:5.2f}")
            if baseline:
                bcat = "B_clipped" if cat == "B_clipped" else "A_far"
                b = baseline.get(bcat, {}).get(bn, {"n": 0})
                line += (f"  | {b['survive']:11.1%} {b['substantial']:6.1%} "
                         f"{b['n']:5d}" if b["n"] else
                         f"  | {'-':>12s} {'-':>7s} {'-':>5s}")
            print(line)


# ---------------------------------------------------------------- fake blobs

def fake_blobs(masks, gen, size, blank, k_dilate=1):
    ker = np.ones((2 * k_dilate + 1,) * 2, np.uint8)
    per_frame, sizes, edge_frac = [], [], []
    for i in range(len(masks)):
        src = cv2.dilate((masks[i] > 0).astype(np.uint8), ker) > 0
        for d in range(gen.shape[0]):
            o = gen[d, i]
            n_lab, lab, stt, _ = cv2.connectedComponentsWithStats(
                o.astype(np.uint8), 8)
            cnt = 0
            for k in range(1, n_lab):
                comp = lab == k
                if (comp & src).any():
                    continue
                x, y, bw, bh, area = stt[k]
                cnt += 1
                sizes.append(max(bw, bh))
                edge_frac.append(touches_edge(x, y, bw, bh, size, blank))
            per_frame.append(cnt)
    s = np.array(sizes) if sizes else np.zeros(0)
    return {"per_frame_mean": float(np.mean(per_frame)),
            "per_frame_median": float(np.median(per_frame)),
            "total": int(len(s)),
            "extent_p50": float(np.median(s)) if len(s) else None,
            "extent_p95": float(np.percentile(s, 95)) if len(s) else None,
            "frac_le_3px": float((s <= 3).mean()) if len(s) else None,
            "frac_ge_8px": float((s >= 8).mean()) if len(s) else None,
            "frac_touching_edge": float(np.mean(edge_frac)) if edge_frac else None}


# ---------------------------------------------------------------- GateNet

def gatenet_baseline(args, size, blank):
    """Same metrics on the real side: GT blob -> GateNet blob, via the fast path."""
    sys.path.insert(0, GATENET)
    from models.gatenet import build_model                     # noqa: E402

    z = np.load(REMAP, allow_pickle=False)
    mx, my = z["map_x"], z["map_y"]

    def to64(m255):
        r = cv2.remap(m255, mx, my, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return r >= 128

    recs = [r for r in json.load(open(os.path.join(
        GATENET, "data/labels_v6.json")))["frames"] if r["split"] == "valid"]
    ck = torch.load(os.path.join(GATENET, "runs/real_v1/best.pt"),
                    map_location="cpu", weights_only=False)
    net = build_model(width_factor=ck.get("width_factor", 4.0))
    net.load_state_dict(ck["model"])
    net.eval().to(args.device)

    rows, fake_cnt, fake_sz, fake_edge = [], [], [], []
    used = 0
    for rec in recs:
        path = os.path.join(GATENET, "data/frames", rec["clip"], rec["filename"])
        img = cv2.imread(path)
        if img is None:
            continue
        H, W = int(rec["height"]), int(rec["width"])
        shapes = rec.get("shapes") or []
        gt = np.zeros((H, W), np.uint8)
        for j, sh in enumerate(shapes):
            if sh.get("cls") != "gate_outer":
                continue
            cv2.fillPoly(gt, [np.asarray(sh["points"], np.int32)], 255)
            for ch in shapes:
                if ch.get("cls") == "gate_inner" and ch.get("parent") == j:
                    cv2.fillPoly(gt, [np.asarray(ch["points"], np.int32)], 0)
        if not gt.any():
            continue
        used += 1

        small = cv2.resize(img, (384, 288), interpolation=cv2.INTER_AREA)
        x = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]
        with torch.no_grad():
            pr = net.predict(t.to(args.device))[0, 0].float().cpu().numpy()
        pred64 = to64(((pr > 0.5).astype(np.uint8)) * 255)

        gt_small = cv2.resize(gt, (384, 288), interpolation=cv2.INTER_AREA)
        gt64 = to64(((gt_small >= 128).astype(np.uint8)) * 255)

        n_lab, lab, stt, _ = cv2.connectedComponentsWithStats(
            gt64.astype(np.uint8), 8)
        for k in range(1, n_lab):
            bx, by, bw, bh, area = stt[k]
            bucket = size_bucket(max(bw, bh))
            if bucket is None:
                continue
            comp = lab == k
            near = cv2.dilate(comp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            inter = int((comp & pred64).sum())
            edge = touches_edge(bx, by, bw, bh, size, blank)
            rows.append({"cat": "B_clipped" if edge else "A_far",
                         "bucket": bucket, "survive": float(inter > 0),
                         "substantial": float(inter >= 0.5 * comp.sum()),
                         "thick_in": thickness(comp),
                         "thick_out": thickness(pred64 & near)})
        # false positives: predicted components touching no GT
        gtd = cv2.dilate(gt64.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        n_lab, lab, stt, _ = cv2.connectedComponentsWithStats(
            pred64.astype(np.uint8), 8)
        c = 0
        for k in range(1, n_lab):
            if ((lab == k) & gtd).any():
                continue
            bx, by, bw, bh, area = stt[k]
            c += 1
            fake_sz.append(max(bw, bh))
            fake_edge.append(touches_edge(bx, by, bw, bh, size, blank))
        fake_cnt.append(c)

    s = np.array(fake_sz) if fake_sz else np.zeros(0)
    fake = {"per_frame_mean": float(np.mean(fake_cnt)) if fake_cnt else 0.0,
            "per_frame_median": float(np.median(fake_cnt)) if fake_cnt else 0.0,
            "total": int(len(s)),
            "extent_p50": float(np.median(s)) if len(s) else None,
            "extent_p95": float(np.percentile(s, 95)) if len(s) else None,
            "frac_le_3px": float((s <= 3).mean()) if len(s) else None,
            "frac_ge_8px": float((s >= 8).mean()) if len(s) else None,
            "frac_touching_edge": float(np.mean(fake_edge)) if fake_edge else None}
    print(f"\nGateNet baseline: {used} valid frames with labelled gates, "
          f"{len(rows)} ground-truth blobs")
    return aggregate(rows), fake, len(rows)


# ---------------------------------------------------------------- examples

def examples(rows, masks, gen, out_dir, per_cat=8, scale=3, seed=1):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    for cat in CATS:
        sel = [r for r in rows if r["cat"] == cat]
        if not sel:
            continue
        # smallest first: these are the ones the analysis is about. A_far has
        # no blobs under 16 px at all, so a hard size filter would empty it.
        rng.shuffle(sel)
        sel.sort(key=lambda r: r["extent"])
        seen, pick = set(), []
        for r in sel:
            if r["frame"] in seen:
                continue
            seen.add(r["frame"])
            pick.append(r)
            if len(pick) >= per_cat:
                break
        tiles = []
        for r in pick:
            i = r["frame"]
            lab = cv2.connectedComponentsWithStats(
                (masks[i] > 0).astype(np.uint8), 8)[1]
            comp = lab == r["label"]
            inp = cv2.cvtColor((masks[i] > 0).astype(np.uint8) * 150,
                               cv2.COLOR_GRAY2BGR)
            inp[comp] = (90, 255, 90)           # the blob under study
            row = [inp] + [cv2.cvtColor(gen[d, i].astype(np.uint8) * 255,
                                        cv2.COLOR_GRAY2BGR)
                           for d in range(gen.shape[0])]
            row = [cv2.resize(t, (t.shape[1] * scale, t.shape[0] * scale),
                              interpolation=cv2.INTER_NEAREST) for t in row]
            cv2.putText(row[0], f"{r['extent']}px {r['range_m']:.0f}m "
                        f"{r['angle_deg']:.0f}deg" + (" NEXT" if r["is_next"] else ""),
                        (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 220, 220),
                        1, cv2.LINE_AA)
            for d in range(gen.shape[0]):
                cv2.putText(row[d + 1], f"z{d + 1}", (3, 13),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 220, 220), 1,
                            cv2.LINE_AA)
            tiles.append(cv2.copyMakeBorder(np.concatenate(row, 1), 2, 2, 2, 2,
                                            cv2.BORDER_CONSTANT, value=(70, 70, 70)))
        path = os.path.join(out_dir, f"examples_{cat}.png")
        cv2.imwrite(path, np.concatenate(tiles, 0))
        print(f"  {path} ({len(pick)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="out/eval_small/sim_holdout.npz")
    ap.add_argument("--ckpt", default="runs/v1/last.pt")
    ap.add_argument("--states", default=os.path.join(
        ROOT, "handoff/data/flight_states_7k2.78M_team44up.npz"))
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--side-deg", type=float, default=60.0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="out/eval_small")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    z = np.load(a.sim)
    masks, idx, c_e, rs = z["masks"], z["state_index"], z["c_e"], z["rs_s"]
    states = np.load(a.states)
    size, blank = camera_cfg.IMAGE_SIZE, camera_cfg.BLANK_ROWS
    print(f"{len(masks)} held-out sim frames from {a.sim}")

    rows, per_gate, next_gate = build_blob_table(a, masks, idx, c_e, rs, states)
    gen, _ = g_outputs(a.ckpt, masks, a.device, a.draws)
    rows = score_rows(rows, masks, gen)

    n_cat = {c: sum(1 for r in rows if r["cat"] == c) for c in CATS}
    print(f"categories: " + "  ".join(f"{k} {v}" for k, v in n_cat.items()))

    base_agg, base_fake, n_base = gatenet_baseline(a, size, blank)
    agg_all = aggregate(rows)
    agg_next = aggregate(rows, key="is_next")

    print_table(agg_all, "ALL BLOBS   (G, held-out sim)  vs GateNet baseline "
                "(real, valid labels)", baseline=base_agg)
    print_table(agg_next, "NEXT GATE ONLY   (the gate the drone is flying at)")

    fake = fake_blobs(masks, gen, size, blank)
    print(f"\nfake blobs (no overlap with any input blob)")
    print(f"{'':14s} {'per frame':>10s} {'total':>7s} {'p50 px':>7s} "
          f"{'p95 px':>7s} {'<=3px':>7s} {'>=8px':>7s} {'at edge':>8s}")
    for nm, d in (("G output", fake), ("GateNet FP", base_fake)):
        print(f"{nm:14s} {d['per_frame_mean']:10.2f} {d['total']:7d} "
              f"{d['extent_p50'] or 0:7.1f} {d['extent_p95'] or 0:7.1f} "
              f"{(d['frac_le_3px'] or 0):7.1%} {(d['frac_ge_8px'] or 0):7.1%} "
              f"{(d['frac_touching_edge'] or 0):8.1%}")

    print("\nexamples:")
    examples(rows, masks, gen, a.out)

    res = {"n_frames": int(len(masks)), "draws": a.draws, "ckpt": a.ckpt,
           "side_deg": a.side_deg, "n_blobs": len(rows), "by_category": n_cat,
           "all": agg_all, "next_gate": agg_next,
           "gatenet_baseline": base_agg, "gatenet_n_blobs": n_base,
           "fake_blobs": {"generator": fake, "gatenet_false_positive": base_fake}}
    with open(os.path.join(a.out, "small_blobs.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nwrote {a.out}/small_blobs.json")


if __name__ == "__main__":
    main()
