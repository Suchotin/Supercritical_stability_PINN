"""K20, N_SPC = 1,5: PINN со строгим допуском окна против единого прогона (допуск 1e-7) и интегратора 128 КО
(внутренний отчёт, не текст ВКР).

Прогоны (filonenko_kirillov_20261004, 05.10.2026):
  results_v2            — единая настройка, допуск 1e-7;
  results_v2_tight      — история results_v2 до τ = 844,15 с, дальше допуск 1e-7 → 1e-8 → 1e-9 → 1e-10 (run_tight_v2.py);
  results_v2_tight_cold — холодный старт, допуск 1e-10 (run_restart_v2.py --target 1e-10).
Рисунок fig/H_tight_N1p5.png: расход на входе, относительная амплитуда колебаний (onset_cause.amp), функционал
принятых окон. Запуск: /Users/suchotin/pinn/.venv/bin/python -B compare_tight.py (данные — sync_data.sh)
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
from onset_cause import amp, eig, pinn  # noqa: E402

CASE = "K20_N1p5"
RUNS = [("results_v2", "PINN, допуск 1e-7", "#2a78d6"),
        ("results_v2_tight", "PINN, история до 846 с, затем допуск до 1e-10", "#d6452a"),
        ("results_v2_tight_cold", "PINN, холодный старт, допуск 1e-10", "#1a7f37")]


def main():
    te, se, pe, th = eig(CASE)
    t_th, P = th["t"], th["period"]
    fk = json.load(open(br.VER/"integrator"/"data"/"fk_integrator.json"))[CASE]
    t_int = fk["onset"]["t"]
    ti, mi, _, _ = br.integ(CASE, 128)
    fig, axes = plt.subplots(3, 1, figsize=(12, 11))
    t0 = 800.0
    tai, ai = amp(ti, mi, P, t0)
    axes[0].plot(ti[ti >= t0], mi[ti >= t0], color="k", lw=1, label="интегратор 128 КО")
    axes[1].semilogy(tai, ai, color="k", lw=1)
    print(f"граница устойчивости {t_th:.1f} с, возникновение колебаний у интегратора {t_int:.1f} с")
    for sub, label, color in RUNS:
        path = br.DATA/"pinn_ramp"/CASE/sub
        if not (path/"trace.npz").exists():
            continue
        tp, mp, ends, lens = pinn(CASE, sub)
        d = json.load(open(path/"diagnostics.json"))
        acc = [r for r in d if r.get("accepted")]
        k = tp >= t0
        axes[0].plot(tp[k], mp[k], color=color, lw=1, label=label)
        if tp[-1] > t0 + 3*P:
            ta, aa = amp(tp, mp, P, t0)
            axes[1].semilogy(ta, aa, color=color, lw=1)
        else:
            ta, aa = np.array([]), np.array([])
        tw = np.array([r["t1"] + 2 for r in acc])
        lw = np.array([max(r["loss"], r["fresh_audit"]["loss"]) for r in acc])
        axes[2].semilogy(tw, lw, ".", ms=3, color=color, label=label)
        X = br.series_from(CASE, tp, mp, mp, CASE)
        o = br.describe(CASE, X)["onset"]
        new = [r for r in acc if r["t0"] + 2 >= (848.0 if sub == "results_v2_tight" else 0.0)]
        secs = [r["seconds"] for r in d if r["t0"] + 2 >= (846.0 if sub == "results_v2_tight" else 0.0) and r.get("seconds")]

        def med(a, b):
            kk = (ta >= a) & (ta <= b)
            return float(np.median(aa[kk])) if kk.any() else float("nan")
        print(f"{label}: дошёл до {tp[-1]:.1f} с; окон принято {len(acc)}; функционал последних 10 окон "
              f"{np.median(lw[-10:]) if len(lw) else float('nan'):.1e}; время на попытку (медиана) "
              f"{np.median(secs) if secs else float('nan'):.0f} с; амплитуда 900–940 с {med(900, 940):.1e}, "
              f"950–990 с {med(950, 990):.1e}, на границе {med(t_th - 2, t_th + 2):.1e}; возникновение колебаний "
              f"{o['t'] if o else None}")
    for ax in axes:
        ax.axvline(t_th, color="#7b1fa2", lw=0.9, ls="--")
        ax.axvline(t_int, color="k", lw=0.9, ls="--")
        ax.grid(alpha=0.3)
    axes[0].set_xlim(t0, 1200)
    axes[1].set_xlim(t0, 1200)
    axes[1].set_ylim(1e-14, 1)
    axes[0].set_ylabel("расход на входе, кг/с")
    axes[1].set_ylabel("относительная амплитуда колебаний")
    axes[2].set_ylabel("функционал принятого окна")
    axes[2].set_xlabel("t, с")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[2].legend(fontsize=8, loc="upper left", markerscale=3)
    axes[0].set_title(f"{br.NAME[CASE]}: строгий допуск окна (фиолетовая — граница устойчивости {t_th:.1f} с, "
                      f"чёрная — возникновение колебаний у интегратора {t_int:.1f} с)", fontsize=9)
    fig.tight_layout()
    fig.savefig(br.FIG/"H_tight_N1p5.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
