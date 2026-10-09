#!/bin/bash
trap "" INT HUP TERM
cd ~/pinn/Supercritical_stability_PINN
export CUDA_VISIBLE_DEVICES=0
export COLD_RESULTS=results_v13_continuous_my_cold_ramp
export COLD_DURATION=2098
export COLD_RESUME=1
export COLD_WINDOW=8.0
export V13_NT=256
export V13_LBFGS_CHUNK=100
export V13_LBFGS_MARGIN=0.5
echo "старт $(date) окно=$COLD_WINDOW nt=$V13_NT (сигналы игнорируются)"
../.venv/bin/python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=2000000 pinn_v13_cold_ramp.ipynb
echo "финиш $(date) код=$?"
