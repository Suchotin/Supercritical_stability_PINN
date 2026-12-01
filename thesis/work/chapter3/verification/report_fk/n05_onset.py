"""K20, N_SPC = 0,5: начало колебаний у модели и в PINN (внутренний отчёт, не текст ВКР).

Данные — data/ (sync_data.sh): трасса единого прогона PINN results_v2, решение интегратора (128 КО), собственные
значения (граница устойчивости, частота моды по моментам рампы).
  а) расход на входе после границы устойчивости;
  б) отклонение расхода от тренда модели (скользящее среднее за период моды), стыки окон PINN — серым;
  в) амплитуда составляющей с периодом моды: МНК по отрезкам в два периода (квадратичный тренд + cos, sin).
Рисунок fig/H_n05_onset.png. Запуск: /Users/suchotin/pinn/.venv/bin/python -B n05_onset.py
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import build_report as br

CASE = "K20_N0p5"


def mode_amplitude(t, y, omega, a, b):
    """Амплитуда составляющей с частотой моды (в % от среднего) на отрезке [a, b)."""
    k = (t >= a) & (t < b)
    t, y = t[k], y[k]/y[k].mean()*100
    A = np.c_[np.ones_like(t), t - a, (t - a)**2, np.cos(omega*t), np.sin(omega*t)]
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    return np.hypot(c[3], c[4])


def main():
    d = br.DATA/"pinn_ramp"/CASE/"results_v2"
    tr = np.load(d/"trace.npz")["trace"]
    tp, ip = np.unique(np.round(tr[:, 0] + 2.0, 9), return_index=True)
    mp = tr[ip, 1]
    joints = [float(x["t0"]) + 2.0 for x in json.load(open(d/"diagnostics.json")) if x.get("accepted")]
    ti, mi, _, _ = br.integ(CASE, 128)
    eig = json.load(open(br.DATA/"eigs"/f"FK_{CASE}.json"))
    t_th, t_on = eig["threshold"]["t"], eig["integrator_onset"]["t"]
    st, so = np.array([s["t"] for s in eig["scan"]]), np.array([s["omega"] for s in eig["scan"]])
    omega = lambda x: float(np.interp(x, st, so))
    print(f"PINN до {tp[-1]:.2f} с; интегратор до {ti[-1]:.2f} с; граница {t_th:.1f} с, начало колебаний модели {t_on:.1f} с")

    # тренд модели: скользящее среднее за период моды
    P = 2*np.pi/omega(t_on)
    n = int(round(P/np.median(np.diff(ti))))
    trend = np.convolve(mi, np.ones(n)/n, mode="same")
    ok = (ti > ti[0] + P) & (ti < ti[-1] - P)

    # амплитуда составляющей моды по отрезкам в два периода
    rows = []
    a = t_th + 5.0
    while True:
        b = a + 4*np.pi/omega(a)
        if b > min(tp[-1], ti[-1]):
            break
        rows.append((0.5*(a + b), mode_amplitude(ti, mi, omega(a), a, b), mode_amplitude(tp, mp, omega(a), a, b)))
        a = b
    rows = np.array(rows)
    for c, ai, ap in rows[-8:]:
        print(f"  {c:7.1f} с: модель {ai:.4f} %, PINN {ap:.4f} %")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    k1, k2 = ti >= 2200, tp >= 2200
    ax[0].plot(ti[k1], mi[k1], "k", lw=0.9, label="интегратор 128 КО")
    ax[0].plot(tp[k2], mp[k2], color="#2a78d6", lw=0.9, label=f"PINN (принято до {tp[-1]:.0f} с)".replace(".", ","))
    ax[0].set_ylabel("ṁ_in, кг/с")
    ax[0].set_title("а) расход на входе", fontsize=9)
    ax[0].legend(fontsize=7, loc="lower left")

    x0, x1 = 2420.0, tp[-1] + 1.0
    for j in joints:
        if x0 <= j <= x1:
            ax[1].axvline(j, color="0.88", lw=0.6, zorder=0)
    kk = ok & (ti >= x0) & (ti <= x1)
    ax[1].plot(ti[kk], (mi[kk]/trend[kk] - 1)*100, "k", lw=0.9, label="интегратор")
    kp = (tp >= x0) & (tp <= x1)
    ax[1].plot(tp[kp], (mp[kp]/np.interp(tp[kp], ti[ok], trend[ok]) - 1)*100, color="#2a78d6", lw=0.9, marker=".", ms=2.5,
               label="PINN")
    ax[1].set_xlim(x0, x1)
    ax[1].set_ylabel("отклонение, %")
    ax[1].set_title("б) отклонение от тренда модели (серые линии — стыки окон PINN)", fontsize=9)
    ax[1].legend(fontsize=7, loc="upper left")

    ax[2].semilogy(rows[:, 0], rows[:, 1], "k", lw=1.1, marker="o", ms=2, label="интегратор")
    ax[2].semilogy(rows[:, 0], rows[:, 2], color="#2a78d6", lw=1.0, marker="o", ms=2, label="PINN")
    ax[2].set_ylabel("амплитуда, %")
    ax[2].set_title("в) амплитуда составляющей с периодом моды (отрезки в два периода)", fontsize=9)
    ax[2].legend(fontsize=7, loc="upper left")

    for i, axi in enumerate(ax):
        axi.set_xlabel("t, с")
        axi.grid(color="0.9", lw=0.5)
        for x, color in ((t_th, "#7b1fa2"), (t_on, "k")):
            if axi.get_xlim()[0] <= x <= axi.get_xlim()[1]:
                axi.axvline(x, color=color, ls="--", lw=0.9)
    fig.suptitle(f"K_out = 20, N_SPC = 0,5: фиолетовая — граница устойчивости {t_th:.1f} с, чёрная — начало колебаний "
                 f"модели {t_on:.1f} с; окна PINN по 1 с с 2260,4 с".replace(".", ","), fontsize=9)
    fig.tight_layout()
    fig.savefig(br.FIG/"H_n05_onset.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
