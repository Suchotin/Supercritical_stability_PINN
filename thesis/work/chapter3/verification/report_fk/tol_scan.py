"""Зависимость момента возникновения колебаний интегратора от допуска (K20, N_SPC = 1,5; внутренний отчёт).

Расчёты — independent_integrator_v5_20261004/launch_tol_scan.sh (cvh100, results_fk_tol): Radau, 128 КО,
ряд A — ограничение шага 0,05 с (как в основном расчёте), ряд B — без ограничения шага.
Для каждого расчёта: момент возникновения колебаний тем же критерием, что в отчёте (build_report.describe),
амплитуда колебаний расхода на границе устойчивости (onset_cause.amp), момент обращения расхода (остановка),
число шагов. Рисунок fig/H_tol_scan.png.
Копирование: rsync -a cvh100:pinn/Supercritical_stability_PINN/independent_integrator_v5_20261004/results_fk_tol/ data/tol/
Запуск: /Users/suchotin/pinn/.venv/bin/python -B tol_scan.py
"""
from __future__ import annotations

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.argv = sys.argv[:1]
import build_report as br  # noqa: E402
from onset_cause import amp, eig  # noqa: E402

CASE = "K20_N1p5"


def main():
    te, se, pe, th = eig(CASE)
    t_th, P = th["t"], th["period"]
    runs = []
    for f in sorted((br.DATA/"tol").glob("FK_K20_N1p5_n128_Radau_*.npz")):
        z = np.load(f)
        m = json.loads(str(z["meta"]))
        t = z["grid_tau"] + 2.0
        mi = z["grid_mdot_in"]
        X = br.series_from(CASE, t, mi, z["grid_mdot_out"], CASE)
        o = br.describe(CASE, X)["onset"]
        ta, aa = amp(t, mi, P, t_th - 150)
        k = (ta >= t_th - 2) & (ta <= t_th + 2)
        runs.append(dict(rtol=m["rtol"], ms=m["max_step_s"], onset=o["t"] if o else None,
                         a_th=float(np.median(aa[k])) if k.any() else float("nan"), stop=m["tau_stop"] + 2.0,
                         steps=m["stats"]["steps"], t=ta, a=aa))
    runs.sort(key=lambda r: (r["ms"] > 1, -r["rtol"]))
    print(f"граница устойчивости модели {t_th:.1f} с; конец таблицы мощности t = 1159,1 с")
    print("ряд | rtol | шагов | амплитуда на границе | возникновение колебаний, с | обращение расхода, с")
    for r in runs:
        series = "A (шаг ≤ 0,05 с)" if r["ms"] < 1 else "B (без ограничения)"
        print(f"{series} | {r['rtol']:g} | {r['steps']} | {r['a_th']:.1e} | {r['onset']} | {r['stop']:.2f}")
    fig, ax = plt.subplots(figsize=(11, 5))
    for r in runs:
        ls = "-" if r["ms"] < 1 else "--"
        ax.semilogy(r["t"], r["a"], ls, lw=1, label=f"rtol {r['rtol']:g}, " + ("шаг ≤ 0,05 с" if r["ms"] < 1 else "шаг не ограничен"))
    ax.axvline(t_th, color="#7b1fa2", lw=0.9, ls="--")
    ax.axvline(1159.1, color="0.4", lw=0.9, ls=":")
    ax.set_ylim(1e-14, 1)
    ax.set_xlabel("t, с")
    ax.set_ylabel("относительная амплитуда колебаний расхода")
    ax.set_title(f"{br.NAME[CASE]}: интегратор с разными допусками (фиолетовая — граница устойчивости, "
                 "пунктир — конец таблицы мощности)", fontsize=9)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(br.FIG/"H_tol_scan.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
