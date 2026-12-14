#!/bin/bash
# finalize_v4.sh <ckpt> <tag>   -> v4/eval_matched/<tag>/, handoff_v4/, handoff_v4.zip
set -e
cd "$(dirname "$0")/../.."
PY=~/miniconda3/envs/stochgan/bin/python
CK=$1; TAG=$2
$PY v4/scripts/eval_v4.py --ckpt $CK --draws 8 --out v4/eval_matched/$TAG
$PY v4/scripts/export_v4.py --ckpt $CK --eval v4/eval_matched/$TAG/eval.json --out handoff_v4 || echo "export: flips recorded in check.json"
cp v4/scripts/reference_forward.py handoff_v4/
cp v4/eval_matched/$TAG/eval.json handoff_v4/eval.json
cp v4/eval_matched/$TAG/grid_sim_G_real.png handoff_v4/
cp v4/arch.json handoff_v4/
(cd handoff_v4 && $PY reference_forward.py) || true
$PY v4/scripts/report_v4.py readme v4/eval_matched/$TAG
rm -f handoff_v4.zip && zip -qr -X handoff_v4.zip handoff_v4
$PY v4/scripts/report_v4.py train v4/eval_matched/$TAG
ls -l handoff_v4.zip
