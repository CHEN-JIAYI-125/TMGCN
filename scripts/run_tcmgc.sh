#!/bin/bash
# Sequential TCMGC jobs on one GPU. Do not overwrite SCRFexp_* dirs.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== TCMGC unit checks =="
python3.9 scripts/test_tcmgc.py

mkdir -p result/TCMGCexp_smoke result/TCMGCexp_full result/TCMGCexp_edges result/TCMGCexp_hyper

echo "== smoke (debug 1 epoch) =="
python3.9 main_graph.py config/tcmgc/smoke.yaml

echo "== full TCMGC (wait for metrics summary written) =="
nohup python3.9 main_graph.py config/tcmgc/full.yaml \
  > result/TCMGCexp_full/run.log 2>&1 &
echo "full pid $!  tail -f result/TCMGCexp_full/run.log"
echo "After full finishes:"
echo "  python3.9 main_graph.py config/tcmgc/edges.yaml"
echo "  python3.9 main_graph.py config/tcmgc/hyper.yaml"
echo "Do not start a second GPU job until the previous metrics_summary.json exists."
