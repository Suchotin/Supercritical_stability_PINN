"""K20, N_SPC = 1,5: PINN с гладкими стыками окон (run_smooth_v2.py, results_v2_smooth) против единого прогона
(results_v2) и интегратора 128 КО (внутренний отчёт, не текст ВКР).

Гладкий прогон повторяет историю единого до начала окон по 1 с (τ = 948,15 с, t = 950,15 с), дальше производная
по времени на стыках непрерывна. Рисунок fig/H_smooth_N1p5.png:
  * расход на входе;
  * относительная амплитуда колебаний расхода (onset_cause.amp);
  * скачок производной расхода на стыках окон |Δṁ′|/ṁ (onset_cause.kicks; для гладких окон остаётся только
    кривизна решения на шаге записи 0,1 с).
Запуск: /Users/suchotin/pinn/.venv/bin/python -B compare_smooth.py (данные — sync_data.sh)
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
from onset_cause import amp, eig, kicks, pinn  # noqa: E402

CASE = "K20_N1p5"


def main():
    te, se, pe, th = eig(CASE)
    t_th, P = th["t"], th["period"]
    fk = json.load(open(br.VER/"integrator"/"data"/"fk_integrator.json"))[CASE]
    t_int = fk["onset"]["t"]
    ti, mi, _, _ = br.integ(CASE, 128)
    tu, mu, eu, _ = pinn(CASE, "results_v2")
    ts, ms, es, _ = pinn(CASE, "results_v2_smooth")
    d = json.load(open(br.DATA/"pinn_ramp"/CASE/"results_v2_smooth"/"diagnostics.json"))
    smooth_rows = [r for r in d if r.get("kind") == "c1"]
    t_s0 = (min(r["t0"] for r in smooth_rows) + 2.0) if smooth_rows else ts[-1]
    t0 = t_s0 - 60.0
    t_end = max(tu[-1], ts[-1])

    def onset(t, m):
        X = br.series_from(CASE, t, m, m, CASE)
        o = br.describe(CASE, X)["onset"]
        return o["t"] if o else None
    on_u, on_s = onset(tu, mu), onset(ts, ms)
    tai, ai = amp(ti, mi, P, t0)
    tau_, au = amp(tu, mu, P, t0)
    tas, as_ = amp(ts, ms, P, t0)
    ku = kicks(tu, mu, eu[eu > t0])
    ks = kicks(ts, ms, es[es >= t_s0])
    ki = kicks(ti, mi, es[(es >= t_s0) & (es < ti[-1] - 0.2)])

    fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True)
    ax = axes[0]
    k = (ti >= t0) & (ti <= t_end + 5)
    ax.plot(ti[k], mi[k], color="k", lw=1, label="интегратор 128 КО")
    k = tu >= t0
    ax.plot(tu[k], mu[k], color="#2a78d6", lw=1, label="PINN, единая настройка")
    k = ts >= t0
    ax.plot(ts[k], ms[k], color="#d6452a", lw=1.2, label="PINN, гладкие стыки")
    ax.set_ylabel("расход на входе, кг/с")
    ax.legend(fontsize=8, loc="lower left")
    ax = axes[1]
    ax.semilogy(tai, ai, color="k", lw=1)
    ax.semilogy(tau_, au, color="#2a78d6", lw=1)
    ax.semilogy(tas, as_, color="#d6452a", lw=1.2)
    ax.set_ylim(1e-12, 1)
    ax.set_ylabel("относительная амплитуда колебаний")
    ax = axes[2]
    if len(ku):
        ax.semilogy(ku[:, 0], np.abs(ku[:, 1]) + 1e-12, ".", ms=3, color="#2a78d6", label="PINN, единая настройка")
    if len(ks):
        ax.semilogy(ks[:, 0], np.abs(ks[:, 1]) + 1e-12, ".", ms=3, color="#d6452a", label="PINN, гладкие стыки")
    if len(ki):
        ax.semilogy(ki[:, 0], np.abs(ki[:, 1]) + 1e-12, ".", ms=2, color="k", label="интегратор в те же моменты")
    ax.set_ylim(1e-10, 1e-1)
    ax.set_ylabel("|Δṁ′|/ṁ на стыке, 1/с")
    ax.set_xlabel("t, с")
    ax.legend(fontsize=8, loc="upper left", markerscale=3)
    for ax in axes:
        ax.axvline(t_s0, color="#1a7f37", lw=0.9, ls="--")
        ax.axvline(t_th, color="#7b1fa2", lw=0.9, ls="--")
        ax.axvline(t_int, color="k", lw=0.9, ls="--")
        if on_u:
            ax.axvline(on_u, color="#2a78d6", lw=0.9, ls=":")
        if on_s:
            ax.axvline(on_s, color="#d6452a", lw=0.9, ls=":")
        ax.set_xlim(t0, max(t_end + 5, t_th + 10))
        ax.grid(alpha=0.3)
    axes[0].set_title(f"{br.NAME[CASE]}: гладкие стыки окон с t = {t_s0:.2f} с (зелёная), граница устойчивости "
                      f"{t_th:.1f} с (фиолетовая), возникновение колебаний у интегратора {t_int:.1f} с (чёрная)", fontsize=9)
    fig.tight_layout()
    fig.savefig(br.FIG/"H_smooth_N1p5.png", dpi=120)
    plt.close(fig)

    def med(tt, aa, a, b):
        k = (tt >= a) & (tt <= b)
        return float(np.median(aa[k])) if k.any() else float("nan")
    secs = [r["seconds"] for r in smooth_rows if r.get("seconds")]
    acc = [r for r in smooth_rows if r.get("accepted")]
    print(f"гладкие окна: принято {len(acc)}, попыток {len(smooth_rows)}, с t = {t_s0:.2f} до {ts[-1]:.2f} с; "
          f"время на попытку: медиана {np.median(secs) if secs else float('nan'):.0f} с, всего {sum(secs)/3600:.2f} ч")
    if acc:
        print(f"  функционал принятых окон / допуск: медиана {np.median([max(r['loss'], r['fresh_audit']['loss']) for r in acc])/1e-7:.2f}")
    for a, b in [(t_s0 + 2, t_s0 + 10), (t_s0 + 10, t_s0 + 20), (t_s0 + 20, t_s0 + 40), (t_th - 2, t_th + 2)]:
        print(f"  амплитуда {a:.0f}–{b:.0f} с: интегратор {med(tai, ai, a, b):.1e}, единая {med(tau_, au, a, b):.1e}, "
              f"гладкие {med(tas, as_, a, b):.1e}")
    for name, kk in [("единая", ku[ku[:, 0] >= t_s0] if len(ku) else ku), ("гладкие", ks), ("интегратор", ki)]:
        if len(kk):
            print(f"  скачок на стыках {name}: медиана {np.median(np.abs(kk[:, 1])):.1e} (стыков {len(kk)})")
    print(f"  возникновение колебаний: единая {on_u}, гладкие {on_s}, интегратор {t_int:.1f}; граница {t_th:.1f}")


if __name__ == "__main__":
    main()
