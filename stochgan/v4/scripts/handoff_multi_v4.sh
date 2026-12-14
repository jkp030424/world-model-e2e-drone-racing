#!/bin/bash
# handoff_multi_v4.sh -> handoff_v4/{ep50,ep100,ep150}/, README.md, handoff_v4.zip, TRAIN_V4.md
# eval is reused from v4/eval_matched/epXX (not re-run).
set -e
cd "$(dirname "$0")/../.."
PY=~/miniconda3/envs/stochgan/bin/python
mkdir -p handoff_v4
cp v4/scripts/reference_forward.py v4/arch.json handoff_v4/
for e in 50 100 150; do
  $PY v4/scripts/export_v4.py --ckpt v4/runs/matched/G_ep$e.pt --eval v4/eval_matched/ep$e/eval.json --out handoff_v4/ep$e
  cp v4/eval_matched/ep$e/eval.json v4/eval_matched/ep$e/grid_sim_G_real.png handoff_v4/ep$e/
  (cd handoff_v4 && $PY reference_forward.py --weights ep$e/G_flax.npz --vectors ep$e/test_vectors.npz)
done
$PY v4/scripts/report_v4.py readme_multi
rm -f handoff_v4.zip && zip -qr -X handoff_v4.zip handoff_v4
$PY v4/scripts/report_v4.py train v4/eval_matched/ep150
ls -l handoff_v4.zip
