#!/bin/bash
# Обновить копии данных отчёта с cvh100 (только чтение на сервере).
R=$(cd "$(dirname "$0")" && pwd)/data
P='cvh100:pinn/Supercritical_stability_PINN'   # путь от домашнего каталога на сервере
mkdir -p $R/{grid,eigs,fixed,parity,mms,pinn_fixed,pinn_ramp}
rsync -a $P/independent_integrator_v5_20261004/results_fk_grid/ $R/grid/
rsync -a $P/independent_integrator_v5_20261004/results_fk_eigs/ $R/eigs/
rsync -a $P/independent_integrator_v5_20261004/results_fk_fixed/ $R/fixed/
rsync -a $P/independent_integrator_v5_20261004/results_fk_parity/ $R/parity/
for c in K20_N0p5 K20_N1p0 K20_N1p5 K20_N2p0 K20_N2p5 K10_N1p5 K05_N1p5 K02_N1p5; do
  mkdir -p $R/mms/$c
  rsync -a --include='*.csv' --include='*.json' --exclude='*' $P/verification_mms_20261004/report_fk_$c/ $R/mms/$c/
done
for reg in 1500 1760; do
  mkdir -p $R/pinn_fixed/$reg
  rsync -a --include='state_trace.npz' --include='trace.npz' --include='state.json' --include='diagnostics.json' \
        --include='manifest.json' --exclude='*' $P/filonenko_kirillov_20261004/K20_N2p0/fixed_power_$reg/ $R/pinn_fixed/$reg/
done
for c in K20_N0p5 K20_N1p0 K20_N1p5 K20_N2p0 K20_N2p5 K10_N1p5 K05_N1p5 K02_N1p5; do
  for sub in results results_v2 results_v2_fresh results_v2_smooth results_v2_tight results_v2_tight_cold results_v3_modal_cold; do
    mkdir -p $R/pinn_ramp/$c/$sub
    rsync -a --include='trace.npz' --include='state.json' --include='diagnostics.json' --include='manifest.json' \
          --exclude='*' $P/filonenko_kirillov_20261004/$c/$sub/ $R/pinn_ramp/$c/$sub/ 2>/dev/null
  done
done
echo synced
