#!/bin/bash
# E32 runs (PROTOCOL.md 2026-12-15): all CV runs the report reads, in parallel, then SHAP and freeze.
cd /mnt5/home/hadar/kv2/kcref
P=../.venv-gpu/bin/python
run() { $P -I model.py "$@" > results/$(echo "$@" | tr ' ' '_' | tr -d '-').E32.log 2>&1; }
for a in noH H; do
  run cv $a --drop noeng &
  run cv $a --drop none &
  for b in L1 L2 L2b; do run cv $a --blocks $b & done
done
wait
$P -I explain.py shap noH > results/shap_noH.log 2>&1 &
$P -I explain.py shap H > results/shap_H.log 2>&1 &
wait
$P -I model.py freeze > results/freeze.log 2>&1
echo E32 done
