#!/bin/bash
cd ~/pinn/Supercritical_stability_PINN
i=0
for s in 0 1; do
  for e in corr raw; do
    CUDA_VISIBLE_DEVICES=$i PB_COORD=q PB_EOS=$e PB_SEED=$s \
      nohup ~/pinn/.venv/bin/python param_branch.py long > pb_long_${e}_s${s}.log 2>&1 &
    i=$((i+1)); sleep 3
  done
done
