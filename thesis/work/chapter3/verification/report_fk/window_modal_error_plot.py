"""Ошибка моды, внесённая невязкой PINN за окно, в единых прогонах восьми режимов (внутренний отчёт, не текст ВКР).

|Δe| = |I|·Δt*, I = (1/Δt*)∫ e^{λ*(t1*−s)} ŵ^H r(s) ds — на сколько окно сдвигает отклонение PINN от решения модели
вдоль моды с наибольшим инкрементом (ŵ, λ — стационарный режим при мощности середины окна). Это величина, которую
ограничивает модальная невязка v3; у самой модели (интегратор) невязка нулевая. Считает window_modal_error.py на
cvh100 по сохранённым сетям окон; данные — data/window_modal/<режим>_<прогон>.npz.
Штрихи: зелёный — переход на окна ≤ 1 с, фиолетовый — граница устойчивости модели, чёрный пунктир — начало
колебаний модели, синий — начало колебаний PINN (подтверждённое, п. 2.1.1).
Рисунок fig/I_window_modal_error.png. Запуск: /Users/suchotin/pinn/.venv/bin/python -B window_modal_error_plot.py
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

CASES = ["K20_N0p5", "K20_N1p0", "K20_N1p5", "K20_N2p0", "K20_N2p5", "K10_N1p5", "K05_N1p5", "K02_N1p5"]
SUB = {c: ("results_v2_fresh" if c in ("K20_N2p0", "K20_N2p5") else "results_v2") for c in CASES}


def pinn_onset(case):
    tr = np.load(br.DATA/"pinn_ramp"/case/SUB[case]/"trace.npz")["trace"]
    tt, ii = np.unique(np.round(tr[:, 0] + 2.0, 9), return_index=True)
    d = br.describe(case, br.series_from(case, tt, tr[ii, 1], tr[ii, 2], case))
    return d["onset"]["t"] if d["onset"] else None


def main():
    fig, axes = plt.subplots(4, 2, figsize=(15, 14))
    print("режим | окон | медиана |Δe| до перехода на окна ≤ 1 с | после | max после")
    for ax, case in zip(axes.ravel(), CASES):
        p = br.DATA/"window_modal"/f"{case}_{SUB[case]}.npz"
        if not p.exists():
            ax.set_title(f"{br.NAME[case]}: нет данных", fontsize=9)
            continue
        z = np.load(p)
        tm, de = 0.5*(z["t0"] + z["t1"]), np.abs(z["I"])*z["dt_star"]
        cap = json.load(open(br.DATA/"pinn_ramp"/case/SUB[case]/"manifest.json"))["window_policy"]["cap_start_tau_s"] + 2.0
        eig = json.load(open(br.DATA/"eigs"/f"FK_{case}.json"))
        th = (eig.get("threshold") or {}).get("t")
        on_m = (eig.get("integrator_onset") or {}).get("t")
        on_p = pinn_onset(case)
        k = tm > 20
        short = z["t1"] - z["t0"] <= 1.0 + 1e-9
        ax.semilogy(tm[k & ~short], de[k & ~short], ".", ms=2.5, color="0.55", label="окна длиннее 1 с")
        ax.semilogy(tm[k & short], de[k & short], ".", ms=2.5, color="#d6452a", label="окна ≤ 1 с")
        for x, color, ls in ((cap, "#1a7f37", "--"), (th, "#7b1fa2", "--"), (on_m, "k", ":"), (on_p, "#2a78d6", "-")):
            if x:
                ax.axvline(x, color=color, ls=ls, lw=1.0)
        ax.set_xlim(0, max(z["t1"][-1], on_m or 0) + 20)
        lo, hi = np.percentile(de[k], [0.5, 99.8])
        ax.set_ylim(lo/3, hi*3)
        ax.set_title(f"{br.NAME[case]}: окон {len(de)}", fontsize=9)
        ax.set_xlabel("t, с")
        ax.set_ylabel("|Δe| за окно")
        ax.grid(color="0.9", lw=0.5)
        b, a = de[k & (tm < cap)], de[k & (tm >= cap)]
        print(f"{br.NAME[case]} | {len(de)} | {np.median(b):.1e} | {np.median(a) if len(a) else float('nan'):.1e} | "
              f"{a.max() if len(a) else float('nan'):.1e}")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Ошибка моды, внесённая невязкой PINN за окно (единые прогоны)\nзелёный штрих — переход на окна ≤ 1 с, "
                 "фиолетовый — граница устойчивости, чёрный пунктир — начало колебаний модели, синяя линия — PINN", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(br.FIG/"I_window_modal_error.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
