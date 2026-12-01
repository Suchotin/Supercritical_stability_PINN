"""Состояние прогонов с модальной невязкой v3 (внутренний отчёт, не текст ВКР).

run_modal_v3.py, холодный старт: до σ > −0,3 1/с — единая настройка, дальше интегральная модальная невязка W = 1e5.
Для каждого режима:
  а) расход на входе на всём интервале: решение модели (интегратор, 128 КО), единый прогон PINN, прогон v3;
     штрихи — включение невязки (σ = −0,3), граница устойчивости, начало колебаний модели;
  б) ход обучения: пройденное t против суммарного времени попыток, v3 и единый прогон;
  в) |I| принятых окон (ошибка моды, внесённая невязкой за окно; до включения — только для сравнения).
Данные — data/ (sync_data.sh). Рисунок fig/I_v3_status.png. Запуск: /Users/suchotin/pinn/.venv/bin/python -B modal_v3_status.py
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

CASES = ["K10_N1p5", "K05_N1p5", "K20_N1p5", "K20_N1p0", "K20_N0p5"]
C_INT, C_UNI, C_V3 = "black", "#9db8d9", "#1a7f37"


def run(case, sub):
    d = br.DATA/"pinn_ramp"/case/sub
    if not (d/"diagnostics.json").exists():
        return None
    diag = json.load(open(d/"diagnostics.json"))
    st = json.load(open(d/"state.json"))
    tr = np.load(d/"trace.npz")["trace"]
    t, i = np.unique(np.round(tr[:, 0] + 2.0, 9), return_index=True)
    cum, prog, acc = 0.0, [(0.0, 2.0)], []
    for x in diag:
        cum += float(x.get("seconds") or 0.0)
        if x.get("accepted"):
            prog.append((cum/3600, float(x["t1"]) + 2.0))
            acc.append(x)
    return dict(t=t, m=tr[i, 1], prog=np.array(prog), acc=acc, st=st, rejected=len(diag) - len(acc))


def main():
    fig, axes = plt.subplots(len(CASES), 3, figsize=(16, 3.3*len(CASES)), gridspec_kw=dict(width_ratios=[2.2, 1, 1]))
    for row, case in zip(axes, CASES):
        eig = json.load(open(br.DATA/"eigs"/f"FK_{case}.json"))
        sc = eig["scan"]
        ts, sg = np.array([s["t"] for s in sc]), np.array([s["sigma"] for s in sc])
        j = np.flatnonzero(sg > -0.3)[0]
        t_switch = float(np.interp(-0.3, sg[j - 1:j + 1], ts[j - 1:j + 1]))
        t_th, t_on = eig["threshold"]["t"], eig["integrator_onset"]["t"]
        ti, mi, _, _ = br.integ(case, 128)
        uni, v3 = run(case, "results_v2"), run(case, "results_v3_modal_cold")
        ax = row[0]
        ax.plot(ti, mi, color=C_INT, lw=0.8, label="модель (интегратор 128 КО)")
        ax.plot(uni["t"], uni["m"], color=C_UNI, lw=0.9, label="PINN, единый прогон")
        if v3:
            ax.plot(v3["t"], v3["m"], color=C_V3, lw=1.2, label="PINN, модальная невязка v3")
        t_end = max(ti[-1], uni["t"][-1])
        ax.set_xlim(0, t_end)
        lo, hi = np.percentile(mi, [0.5, 99.5])
        ax.set_ylim(lo - 0.15*(hi - lo), hi + 0.15*(hi - lo))
        status = (f"v3: t = {v3['st']['accepted_tau_s'] + 2:.0f} с, окон {len(v3['acc'])}, отказов {v3['rejected']}, "
                  f"{v3['st']['status']}") if v3 else "v3: нет данных"
        ax.set_title(f"{br.NAME[case]}: расход на входе ({status})", fontsize=9)
        ax.set_ylabel("ṁ_in, кг/с")
        prog_u = uni["prog"]
        row[1].plot(prog_u[:, 0], prog_u[:, 1], color=C_UNI, lw=1.2, label="единый прогон")
        if v3:
            row[1].plot(v3["prog"][:, 0], v3["prog"][:, 1], color=C_V3, lw=1.6, label="v3")
            acc = v3["acc"]
            tw = np.array([x["t1"] + 2.0 for x in acc])
            ia = np.array([x.get("modal_integral_abs", np.nan) for x in acc], dtype=float)
            on = np.array([bool(x.get("modal_on")) for x in acc])
            row[2].semilogy(tw[~on], ia[~on], ".", color="0.6", ms=3, label="до включения")
            if on.any():
                row[2].semilogy(tw[on], ia[on], ".", color=C_V3, ms=3, label="невязка включена")
        row[1].set_xlabel("суммарное время попыток, ч")
        row[1].set_ylabel("t, с")
        row[1].set_title("ход обучения", fontsize=9)
        row[2].set_xlim(0, t_end)
        row[2].set_ylabel("|I| окна")
        row[2].set_title("ошибка моды, внесённая за окно", fontsize=9)
        for ax in (row[0], row[2]):
            ax.set_xlabel("t, с")
            for x, color, ls in ((t_switch, C_V3, "--"), (t_th, "#7b1fa2", "--"), (t_on, "k", ":")):
                ax.axvline(x, color=color, ls=ls, lw=0.9)
        for x, color, ls in ((t_switch, C_V3, "--"), (t_th, "#7b1fa2", "--"), (t_on, "k", ":")):
            row[1].axhline(x, color=color, ls=ls, lw=0.9)
        for ax in row:
            ax.grid(color="0.9", lw=0.5)
    axes[0, 0].legend(fontsize=7, loc="lower left")
    axes[0, 1].legend(fontsize=7, loc="lower right")
    h, l = axes[0, 2].get_legend_handles_labels()
    if h:
        axes[0, 2].legend(fontsize=7, loc="upper right")
    fig.suptitle("Модальная невязка v3 (холодный старт). Зелёный штрих — включение невязки (σ = −0,3 1/с), фиолетовый — "
                 "граница устойчивости, чёрный пунктир — начало колебаний модели", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(br.FIG/"I_v3_status.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
