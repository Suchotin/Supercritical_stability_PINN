#!/bin/bash
cd ~/pinn/Supercritical_stability_PINN
i=0
for s in 1 2 3; do
  for c in ntpc0 q; do
    gpu=$((i % 4)); i=$((i+1))
    CUDA_VISIBLE_DEVICES=$gpu PB_COORD=$c PB_SEED=$s \
      nohup ~/pinn/.venv/bin/python param_branch.py full > pb_${c}_s${s}.log 2>&1 &
    sleep 3
  done
done
wait
