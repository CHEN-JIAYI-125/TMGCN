#!/bin/bash
# TCMGC-Full only. One GPU. Does not overwrite SCRFexp_* or other TCMGC dirs.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== GPU =="
nvidia-smi || true
if pgrep -af 'main_graph.py' | grep -v grep; then
  echo "A main_graph.py job is already running. Stop it or pick another GPU before starting TCMGC-Full."
  exit 1
fi

echo "== smoke tests =="
python3.9 scripts/test_tcmgc.py

mkdir -p result/TCMGC_full
echo "== TCMGC-Full train (nohup) =="
nohup python3.9 main_graph.py config/tcmgc/tcmgc_full.yaml \
  > result/TCMGC_full/run.log 2>&1 &
echo "pid $!"
echo "tail -f result/TCMGC_full/run.log"
echo "After finish: ls result/TCMGC_full/*/metrics_summary.json"
