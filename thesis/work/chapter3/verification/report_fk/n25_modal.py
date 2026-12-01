"""K20, N_SPC = 2,5: какая мода раскачивается и физичны ли колебания PINN (внутренний отчёт, не текст ВКР).

Данные — ramp_modal.py (independent_integrator_v5_20261004, results_ramp_modal/N2p5_unified.npz): интегратор с плотным
выводом состояния, квазистационарные режимы через 1 с (λ, ŵ, v моды с наибольшим инкрементом и 8 собственных
значений с наибольшей Re), состояние и невязка PINN (единый прогон results_v2_fresh).
  1) спектр: ведущая колебательная ветвь и её соседи, нет ли смены ветви;
  2) модальная амплитуда интегратора a_инт = ŵ^H(u_инт − u_s): вращается ли с частотой моды и растёт ли с её σ;
  3) PINN: a_PINN, ошибка e = ŵ^H(u_PINN − u_инт), её подпитка невязкой f = ŵ^H r/K_TIME ≈ κ e.
Рисунок fig/H_n25_modal.png. Запуск: /Users/suchotin/pinn/.venv/bin/python -B n25_modal.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from build_report import DATA, FIG


def interp_c(x, xp, fp):
    return np.array([np.interp(x, xp, fp[:, j].real) + 1j*np.interp(x, xp, fp[:, j].imag) for j in range(fp.shape[1])]).T


def main():
    z = np.load(DATA/"ramp_modal"/"N2p5_unified.npz")
    t = z["tau"] + 2.0
    Ui, Up, R = z["U_int"], z["U_P"], z["R"]
    et, lam, YL, US, SPEC = z["eig_t"], z["lam"], z["YL"], z["US"], z["SPEC"]
    kt = float(z["K_TIME"])
    yl = interp_c(t, et, YL)
    us = np.array([np.interp(t, et, US[:, j]) for j in range(US.shape[1])]).T
    la = np.interp(t, et, lam.real) + 1j*np.interp(t, et, lam.imag)
    ai = np.sum(np.conj(yl)*(Ui - us), 1)
    ap = np.sum(np.conj(yl)*(Up - us), 1)
    e = ap - ai
    f = np.sum(np.conj(yl)*R, 1)/kt
    dt = t[1] - t[0]

    # 1) спектр
    print("спектр (8 значений с наибольшей Re): момент | ведущая колебательная (σ, P) | следующая колебательная | наибольшее вещественное")
    for i in range(0, len(et), 10):
        sp = SPEC[i]
        osc = sp[sp.imag > 1e-6]
        osc = osc[np.argsort(-osc.real)]
        real = sp[np.abs(sp.imag) <= 1e-6]
        s2 = f"{osc[1].real:+.3f}, {2*np.pi/osc[1].imag:5.1f} с" if len(osc) > 1 else "—"
        sr = f"{real.real.max():+.3f}" if len(real) else "нет среди 8"
        print(f"  {et[i]:6.0f} | {osc[0].real:+.3f}, {2*np.pi/osc[0].imag:5.1f} с | {s2} | {sr}")
    P_lead = 2*np.pi/lam.imag
    jumps = np.flatnonzero(np.abs(np.diff(P_lead)) > 0.15*P_lead[:-1])
    print("скачки периода ведущей ветви (>15 % за шаг):", [(float(et[j]), round(float(P_lead[j]), 1), round(float(P_lead[j + 1]), 1)) for j in jumps] or "нет")

    # 2) интегратор в моде: вращение и рост
    print("\nинтервал | σ, ω модели | |a_инт| | рост |a_инт| | частота вращения a_инт | |a_PINN| | |e| | рост |e| | κ (Re, Im) | корр. f и de/dt−λe")
    de = np.gradient(e, dt)
    g = de - la*e
    for a0, a1 in [(1300, 1330), (1330, 1360), (1360, 1380), (1380, 1395), (1395, 1405), (1405, 1415), (1415, 1425), (1425, 1435), (1435, 1446)]:
        k = (t >= a0) & (t < a1) & np.isfinite(ap)
        if k.sum() < 20:
            continue
        gi = np.polyfit(t[k], np.log(np.abs(ai[k])), 1)[0]
        wi = np.polyfit(t[k], np.unwrap(np.angle(ai[k])), 1)[0]
        ge = np.polyfit(t[k], np.log(np.abs(e[k])), 1)[0]
        kap = np.sum(f[k]*np.conj(e[k]))/np.sum(np.abs(e[k])**2)
        corr = np.abs(np.sum(f[k]*np.conj(g[k])))/np.sqrt(np.sum(np.abs(f[k])**2)*np.sum(np.abs(g[k])**2))
        print(f"  {a0}–{a1} | {np.mean(la[k].real):+.3f}, {np.mean(la[k].imag):.3f} | {np.median(np.abs(ai[k])):.1e} | {gi:+.3f} | {wi:+.3f} | "
              f"{np.median(np.abs(ap[k])):.1e} | {np.median(np.abs(e[k])):.1e} | {ge:+.3f} | {kap.real:+.3f}, {kap.imag:+.3f} | {corr:.2f}")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for j in range(SPEC.shape[1]):
        sp = SPEC[:, j]
        m = sp.imag > 1e-6
        ax[0].plot(et[m], sp.real[m], ".", ms=2, color="0.6")
    ax[0].plot(et, lam.real, "k-", lw=1.2, label="ведущая колебательная ветвь")
    ax2 = ax[0].twinx()
    ax2.plot(et, P_lead, color="#2a78d6", lw=1, label="её период, с")
    ax2.set_ylabel("период, с", color="#2a78d6")
    ax[0].axhline(0, color="0.4", lw=0.6)
    ax[0].set_ylim(-1.5, 0.5)
    ax[0].set_xlabel("t, с")
    ax[0].set_ylabel("σ, 1/с")
    ax[0].set_title("N2,5: инкременты колебательных мод (серые) и ведущая ветвь", fontsize=9)
    ax[1].semilogy(t, np.abs(ai), "k", lw=1.2, label="|a| интегратор")
    ax[1].semilogy(t, np.abs(ap), color="#2a78d6", lw=1, label="|a| PINN")
    ax[1].semilogy(t, np.abs(e), color="#d6452a", lw=1, label="|e| = |a_PINN − a_инт|")
    ax[1].axvline(1403.6, color="#7b1fa2", ls="--", lw=0.9)
    ax[1].axvline(1428.5, color="k", ls="--", lw=0.9)
    ax[1].set_xlabel("t, с")
    ax[1].legend(fontsize=7)
    ax[1].set_title("модальные амплитуды (фиолетовая — граница, чёрная — колебания у интегратора)", fontsize=8)
    ph = np.unwrap(np.angle(ap*np.conj(ai)))
    ax[2].plot(t, ph, color="#2a78d6", lw=1)
    ax[2].axvline(1403.6, color="#7b1fa2", ls="--", lw=0.9)
    ax[2].axvline(1428.5, color="k", ls="--", lw=0.9)
    ax[2].set_xlabel("t, с")
    ax[2].set_ylabel("arg(a_PINN / a_инт), рад")
    ax[2].set_title("сдвиг фазы PINN относительно интегратора в ведущей моде", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG/"H_n25_modal.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
