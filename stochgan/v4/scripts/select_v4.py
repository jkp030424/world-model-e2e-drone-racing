#!/usr/bin/env python
"""v4 data (restart, 2026-11-25): sim = v3 matching criterion, all frames it gives
(dist_v3.strata 'full', n(s) = min(sim(s), real(s)) per stratum, seeded pick inside
the stratum, no empty cap) = 2798 of the 5000 boseong renders; real = v3 real domain
unchanged (all 4478).  The first run (seeded random 3000) stays in v4/data/.
Real = out/v3/real/real_masks.npz + empty_masks.npz (current GateNet ep47, 320x240 ->
undistort -> GateNet -> 64x64), all frames.
"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts_v3"))
import dist_v3 as D

SIM = os.path.join(ROOT, "data/sim_v4/stochgan_rendered_v1/rendered")
REAL = os.path.join(ROOT, "out/v3/real")
OUT = os.path.join(ROOT, "v4/data_matched")
N, SEED = 3000, 0
S, sid = D.load_sim(SIM)
R, rid = D.load_real(REAL)
ss, rs = D.strata(S, "full"), D.strata(R, "full")
keys = sorted(set(ss) | set(rs))
cap = {k: int(min((ss == k).sum(), (rs == k).sum())) for k in keys}
rng = np.random.default_rng(SEED)
method = "v3 strata matching (full strata, n(s)=min(sim,real), no empty cap), sim side only"
pick = []
for k in keys:
    if cap[k]:
        pick += list(rng.choice(np.where(ss == k)[0], cap[k], replace=False))
pick = np.sort(np.array(pick))
N = len(pick)
os.makedirs(OUT, exist_ok=True)
np.savez_compressed(os.path.join(OUT, "sim_masks.npz"), masks=S[pick] * 255,
                    ids=np.array(sid)[pick])
np.savez_compressed(os.path.join(OUT, "real_masks.npz"), masks=R * 255, ids=np.array(rid))
open(os.path.join(OUT, "sim_files.txt"), "w").write("\n".join(np.array(sid)[pick]) + "\n")
open(os.path.join(OUT, "real_ids.txt"), "w").write("\n".join(rid) + "\n")
st = {"sim_selected": D.stats(S[pick]), "sim_all5000": D.stats(S), "real": D.stats(R)}
gap = {k: abs(st["sim_selected"][k] - st["real"][k]) for k in ("pixel_ratio", "empty_frac", "edge_frac")}
gap["size_L1"] = D.l1_hist(list(st["sim_selected"]["size_frac"].values()), list(st["real"]["size_frac"].values()))
gap["centre_y_L1"] = D.l1_hist(st["sim_selected"]["centre_y_hist"], st["real"]["centre_y_hist"])
res = {"method": method, "seed": SEED, "n_sim_total": len(S), "n_sim": int(N), "n_real": len(R),
       "n_real_gate": int(R.reshape(len(R), -1).any(1).sum()), "n_real_empty": int((~R.reshape(len(R), -1).any(1)).sum()),
       "n_sim_empty": int((~S[pick].reshape(N, -1).any(1)).sum()),
       "v3_matching_max_frames": int(sum(cap.values())), "strata": {k: {"sim": int((ss == k).sum()), "real": int((rs == k).sum()), "taken": cap[k]} for k in keys}, "stats": st, "gap_sim_vs_real": gap,
       "sim_dir": SIM, "real_dir": REAL}
json.dump(res, open(os.path.join(OUT, "selection.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "stats"}, indent=1))
