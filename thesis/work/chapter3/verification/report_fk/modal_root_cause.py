"""Причина раннего возникновения колебаний PINN (внутренний отчёт, не текст ВКР): модальный разбор.

(а) Постоянная мощность (K20, N_SPC = 1,5, мощность момента 960 с, σ = −0,051 1/с, P = 4,13 с): модальная
    амплитуда a = ŵ^H(u − u_s) (прил. Б, eq:ch2-modal) у интегратора (импульс 0,005, приведён к 5e-5) и у PINN:
    без возмущения; импульс 5e-5 при окнах ≤ 1; 0,5; 0,25 с (тёплый старт, как в прогонах), при нулевом старте окон
    и с модальной невязкой (modal_term.py, вес 1e5).
(б) Растущая мощность (единый прогон N_SPC = 1,5): модальная ошибка PINN e = ŵ^H(u_PINN − u_инт) и коэффициент
    κ = ⟨f ē⟩/⟨|e|²⟩ в разложении подпитки моды невязкой PINN f = ŵ^H r ≈ κ e (de/dt = (λ + κ) e):
    Re κ — добавка к инкременту, Im κ — к круговой частоте.
Данные: data/fixed (интегратор), data/pinn_fixed_960 (PINN), data/ramp_modal (ramp_modal.py).
Рисунок fig/H_root_cause.png. Запуск: /Users/suchotin/pinn/.venv/bin/python -B modal_root_cause.py
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from build_report import DATA, FIG


def main():
    z = np.load(DATA/"fixed"/"FK_K20_N1p5_960_n128.npz")
    m = json.load(open(DATA/"fixed"/"FK_K20_N1p5_960_n128.json"))
    us, yl = z["u_s"], z["yl_re"] + 1j*z["yl_im"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    ai = (z["a_re"] + 1j*z["a_im"])*(5e-5/0.005)
    ax[0].semilogy(z["tau"], np.abs(ai), "k", lw=1.2, label="интегратор, импульс 5e-5")
    for p, label, color in [("p0", "PINN, без возмущения", "#999999"), ("p5e-5", "PINN, окна ≤ 1 с (единая настройка)", "#d6452a"),
                            ("p5e-5_w0.5", "PINN, окна ≤ 0,5 с", "#e69500"), ("p5e-5_w0.25", "PINN, окна ≤ 0,25 с", "#b0558f"),
                            ("p5e-5_zero", "PINN, нулевой старт окон", "#2a78d6"),
                            ("p5e-5_modal1e5", "PINN, окна ≤ 1 с + модальная невязка", "#1a7f37")]:
        s = np.load(DATA/"pinn_fixed_960"/p/"state_trace.npz")
        t, ix = np.unique(np.round(s["t"], 9), return_index=True)
        a = (np.c_[s["h"][ix], s["G"][ix].mean(1)] - us[None, :]) @ yl.conj()
        ax[0].semilogy(t, np.abs(a) + 1e-14, color=color, lw=1, label=label)
    ax[0].set_ylim(1e-12, 1e-1)
    ax[0].set_xlabel("τ, с")
    ax[0].set_ylabel("|a|, модальная амплитуда")
    ax[0].set_title(f"постоянная мощность, N1,5 (960 с): σ = {m['sigma']:+.3f} 1/с, P = {m['period']:.2f} с", fontsize=9)
    ax[0].legend(fontsize=6.5, loc="lower right")
    d = np.load(DATA/"ramp_modal"/"N1p5_unified_derived.npz")
    t, e, f, la = d["t"], d["e"], d["f"], d["la"]
    edges = np.arange(890, 1046, 5.0)
    tc, kre, kim, ea, sg = [], [], [], [], []
    for a0, a1 in zip(edges[:-1], edges[1:]):
        k = (t >= a0) & (t < a1)
        kap = np.sum(f[k]*np.conj(e[k]))/np.sum(np.abs(e[k])**2)
        tc.append(0.5*(a0 + a1)); kre.append(kap.real); kim.append(kap.imag)
        ea.append(np.median(np.abs(e[k]))); sg.append(np.mean(la[k].real))
    tc, kre, kim, ea, sg = map(np.array, (tc, kre, kim, ea, sg))
    ax[1].semilogy(t, np.abs(e), color="#d6452a", lw=1, label="|e| — модальная ошибка PINN")
    ax[1].axvline(950.15, color="#1a7f37", ls="--", lw=0.9)
    ax[1].axvline(998.2, color="#7b1fa2", ls="--", lw=0.9)
    ax[1].set_xlabel("t, с")
    ax[1].set_title("растущая мощность, N1,5: ошибка PINN в моде (зелёная — окна по 1 с, фиолетовая — граница)", fontsize=8)
    ax[1].legend(fontsize=7)
    ax[2].plot(tc, sg, "k-", lw=1.2, label="σ модели")
    ax[2].plot(tc, sg + kre, color="#d6452a", lw=1.2, label="σ + Re κ — инкремент ошибки PINN")
    ax[2].plot(tc, kim, color="#2a78d6", lw=1, ls="--", label="Im κ — сдвиг круговой частоты, 1/с")
    ax[2].axhline(-2*np.pi/4.13, color="#2a78d6", lw=0.6, ls=":")
    ax[2].axhline(0, color="0.5", lw=0.6)
    ax[2].axvline(950.15, color="#1a7f37", ls="--", lw=0.9)
    ax[2].axvline(998.2, color="#7b1fa2", ls="--", lw=0.9)
    ax[2].set_xlabel("t, с")
    ax[2].set_ylabel("1/с")
    ax[2].set_title("de/dt = (λ + κ)e: при Im κ = −ω (пунктир) ошибка не вращается", fontsize=8)
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG/"H_root_cause.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
