#!/usr/bin/env python
"""Print v4 layer list, output sizes on 64x64 and parameter counts -> v4/arch.json"""
import json, os, sys
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import models_v4 as M

G, D = M.NoisyGenerator(), M.PatchDiscriminator()
x = torch.zeros(1, 1, 64, 64)
rows = []
def hook(name):
    def f(m, i, o): rows.append((name, type(m).__name__, tuple(o.shape)))
    return f
for n, m in list(G.named_modules()) + [("D." + k, v) for k, v in D.named_modules()]:
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.ReflectionPad2d, nn.ZeroPad2d, nn.InstanceNorm2d, nn.Tanh)):
        m.register_forward_hook(hook(n))
with torch.no_grad():
    y = G(x); p = D(y)
dropout = any(isinstance(m, nn.Dropout) for m in G.modules())
affine = [m.affine for m in G.modules() if isinstance(m, nn.InstanceNorm2d)]
res = {"G_out": list(y.shape), "D_out_patch": list(p.shape), "G_params": M.n_params(G),
       "D_params": M.n_params(D), "G_dropout": dropout, "IN_affine_any": any(affine),
       "convtranspose": [str(m) for m in G.modules() if isinstance(m, nn.ConvTranspose2d)],
       "D_convs": [str(m) for m in D.modules() if isinstance(m, nn.Conv2d)],
       "layers": rows}
for r in rows: print(*r)
print(json.dumps({k: v for k, v in res.items() if k != "layers"}, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "arch.json"), "w"), indent=1)
