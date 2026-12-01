"""K20, N_SPC = 2,5: физические ли колебания PINN (внутренний отчёт, не текст ВКР).

1) Интегратор 128 КО при rtol 1e-6, 1e-8, 1e-10, 1e-12 (шаг ≤ 0,05 с; data/tol, data/grid): момент возникновения
   колебаний, обращение расхода, амплитуда на границе и форма колебаний от допуска не зависят — колебания
   создаёт модель.
2) Колебания PINN (единый прогон results_v2_fresh и первый прогон results) против интегратора: отклонение от
   медленной составляющей (кубическое сглаживание по двум периодам), корреляция и размах по интервалам.
Рисунок fig/H_n25_phase.png. Запуск: /Users/suchotin/pinn/.venv/bin/python -B n25_phase.py
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter

sys.argv = sys.argv[:1]
import build_report as br  # noqa: E402
from onset_cause import eig, pinn  # noqa: E402

CASE = "K20_N2p5"


def main():
    te, se, pe, th = eig(CASE)
    P = th["period"]
    ti, mi, _, _ = br.integ(CASE, 128)
    runs = [("results_v2_fresh", "PINN, единая настройка", "#2a78d6"), ("results", "PINN, первый прогон", "#d6452a")]
    data = {sub: pinn(CASE, sub)[:2] for sub, _, _ in runs}
    t_end = min(ti[-1], *(d[0][-1] for d in data.values()))
    g = np.arange(1340.0, t_end, 0.05)
    w = int(round(2*P/0.05)) | 1

    def osc(t, m):
        v = np.interp(g, t, m)
        return v/savgol_filter(v, w, 3, mode="interp") - 1
    oi = osc(ti, mi)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for ax, (lo, hi) in zip(axes, [(1340, 1405), (1395, t_end)]):
        k = (g >= lo) & (g <= hi)
        ax.plot(g[k], oi[k], color="k", lw=1.2, label="интегратор 128 КО")
        for sub, label, color in runs:
            ax.plot(g[k], osc(*data[sub])[k], color=color, lw=1, label=label)
        ax.axvline(th["t"], color="#7b1fa2", lw=0.9, ls="--")
        ax.axvline(1428.5, color="k", lw=0.9, ls="--")
        ax.set_ylabel("отклонение расхода от медленной составляющей")
        ax.grid(alpha=0.3)
    axes[0].set_title(f"{br.NAME[CASE]}: колебания расхода на входе (фиолетовая — граница устойчивости {th['t']:.1f} с, "
                      "чёрная — возникновение колебаний у интегратора)", fontsize=9)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("t, с")
    fig.tight_layout()
    fig.savefig(br.FIG/"H_n25_phase.png", dpi=120)
    plt.close(fig)
    for sub, label, _ in runs:
        op = osc(*data[sub])
        print(label)
        for lo, hi in [(1340, 1370), (1370, 1390), (1390, 1405), (1405, 1420), (1420, t_end)]:
            k = (g >= lo) & (g < hi)
            print(f"  {lo:.0f}–{hi:.0f} с: размах PINN {np.std(op[k]):.1e}, интегратора {np.std(oi[k]):.1e}, "
                  f"корреляция {np.corrcoef(oi[k], op[k])[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
