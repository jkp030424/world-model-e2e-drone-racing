#!/bin/bash
# re-run finalize every time train_v4 saves a 25-epoch checkpoint; exit after epoch 150
cd "$(dirname "$0")/../.."
done_ep=0
while true; do
  ep=$(grep -oE "^ep +[0-9]+" v4/runs/matched.log | tail -1 | awk '{print $2+1}')
  if [ -n "$ep" ] && [ $((ep % 25)) -eq 0 ] && [ "$ep" -ne "$done_ep" ] && [ -f v4/runs/matched/last.pt ]; then
    sleep 20   # let torch.save finish
    echo "finalize ep$ep $(date)"
    v4/scripts/finalize_v4.sh v4/runs/matched/last.pt ep$ep > v4/eval_matched/finalize_ep$ep.log 2>&1 && echo "ok ep$ep" || echo "FAILED ep$ep"
    done_ep=$ep
    [ "$ep" -eq 150 ] && exit 0
  fi
  grep -q "Traceback" v4/runs/matched.log && { echo "TRAIN CRASHED"; exit 1; }
  sleep 30
done
