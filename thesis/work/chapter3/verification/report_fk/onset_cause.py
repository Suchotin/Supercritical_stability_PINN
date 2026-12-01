"""Почему колебания PINN при K20, N_SPC = 1,0 и 1,5 возникают много раньше, чем в решении интегратора,
а при N_SPC = 2,5 почти одновременно (внутренний отчёт, не текст ВКР).

Сравниваются, по тем же данным, что в отчёте (data/, sync_data.sh):
  * относительная амплитуда колебаний расхода на входе a(t) у PINN (единая настройка) и у интегратора (128 КО) —
    та же процедура, что для оценки начального уровня в расчётах ТЕМПА-СК (verify_tempa.amplitude_series);
  * наибольший инкремент колебательных мод σ(t) и период P(t) квазистационарных режимов (results_fk_eigs, 128 КО);
  * скачки производной расхода на стыках окон PINN: (ṁ'(t_j+0) − ṁ'(t_j−0))/ṁ по узлам записи через 0,1 с
    (стыки совпадают с узлами); для сравнения — та же величина у интегратора в те же моменты;
  * период колебаний PINN после перехода на окна по 1 с (максимум спектра отклонения от медленной составляющей);
  * запаздывание возникновения колебаний интегратора за границей устойчивости против оценки √(2 ln(a_on/a_th)/σ′)
    (eq:ch2-delay) по его же амплитуде на границе a_th и в момент возникновения колебаний a_on.
Амплитуда — огибающая отклонения от медленной составляющей (сглаживание кубическим многочленом по
двум периодам, функция amp).
Рисунок fig/H_onset_cause.png. Запуск: /Users/suchotin/pinn/.venv/bin/python -B onset_cause.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.argv = sys.argv[:1]
import build_report as br  # noqa: E402
import verify_tempa as vt  # noqa: E402

DATA, FIG = br.DATA, br.FIG
RUNS = [("K20_N1p0", "results_v2", 1416.3), ("K20_N1p5", "results_v2", 944.8),
        ("K20_N2p5", "results_v2_fresh", 1226.5), ("K20_N2p0", "results_v2_fresh", 1597.9)]


def eig(case):
    d = json.load(open(DATA/"eigs"/f"FK_{case}.json"))
    sc = d["scan"]
    t = np.array([r["t"] for r in sc]); s = np.array([r["sigma"] for r in sc]); p = np.array([r["period"] for r in sc])
    return t, s, p, d["threshold"]


def pinn(case, sub):
    d = DATA/"pinn_ramp"/case/sub
    tr = np.load(d/"trace.npz")["trace"]
    t, i = np.unique(np.round(tr[:, 0] + 2.0, 9), return_index=True)
    diag = json.load(open(d/"diagnostics.json"))
    acc = [x for x in diag if x.get("accepted")]
    ends = np.array([x["t1"] for x in acc]) + 2.0
    lens = np.array([x["t1"] - x["t0"] for x in acc])
    return t, tr[i, 1], ends, lens


def amp(t, m, period, t0, dt=0.05):
    """Огибающая относительной амплитуды колебаний: медленная составляющая — сглаживание кубическим многочленом
    по окну в два периода (фильтр Савицкого–Голея), отклонение от неё отнесено к ней, огибающая — максимум модуля
    в скользящем окне длиной в период. Одинаково для PINN и интегратора."""
    from scipy.ndimage import maximum_filter1d
    from scipy.signal import savgol_filter
    g = np.arange(max(t[0], t0 - 2*period), t[-1], dt)
    v = np.interp(g, t, m)
    w = int(round(2*period/dt)) | 1
    trend = savgol_filter(v, w, 3, mode="interp")
    r = np.abs(v/trend - 1)
    env = maximum_filter1d(r, int(round(period/dt)) | 1, mode="nearest")
    k = (g >= t0) & (g <= t[-1] - period)
    return g[k], env[k]


def kicks(t, m, ends, h=0.1):
    out = []
    for e in ends:
        if e - h < t[0] or e + h > t[-1]:
            continue
        mL, m0, mR = np.interp([e - h, e, e + h], t, m)
        out.append((e, ((mR - m0) - (m0 - mL))/h/m0))
    return np.array(out)


def main():
    S = br.S
    fig, axes = plt.subplots(len(RUNS), 3, figsize=(15, 3.4*len(RUNS)))
    for row, (case, sub, cap) in enumerate(RUNS):
        te, se, pe, th = eig(case)
        t_cap = min(1400.0, cap) + 2.0
        t_th, P_th = th["t"], th["period"]
        ti, mi, _, _ = br.integ(case, 128)
        tp, mp, ends, lens = pinn(case, sub)
        fk = json.load(open(br.VER/"integrator"/"data"/"fk_integrator.json"))[case]
        t_int = fk["onset"]["t"]
        X = br.series_from(case, tp, mp, mp, case)
        dX = br.describe(case, X)
        t_pinn = dX["onset"]["t"] if dX["onset"] else None
        t0 = max(30.0, t_cap - 300.0)
        tai, ai = amp(ti, mi, P_th, t0)
        tap, ap = amp(tp, mp, P_th, t0)
        kp = kicks(tp, mp, ends)
        ki = kicks(ti, mi, ends[ends < ti[-1] - 0.2])
        # --- амплитуда ---
        ax = axes[row, 0]
        ax.semilogy(tai, ai, color="k", lw=1, label="интегратор 128 КО")
        ax.semilogy(tap, ap, color="#2a78d6", lw=1, label="PINN, единая настройка")
        # рост по инкременту квазистационарных режимов от уровня интегратора на границе устойчивости
        g = np.arange(t_th, min(ti[-1], t_int + 30), 0.5)
        s_g = np.interp(g, te, se)
        lnA = np.cumsum(s_g)*0.5
        a_th = np.interp(t_th, tai, ai)
        ax.semilogy(g, a_th*np.exp(lnA), color="#7b1fa2", lw=0.8, ls=":", label="рост с σ(t) от уровня интегратора")
        for x, col, ls in ((t_cap, "#1a7f37", "--"), (t_th, "#7b1fa2", "--"), (t_int, "k", "--")):
            ax.axvline(x, color=col, lw=0.9, ls=ls)
        if t_pinn:
            ax.axvline(t_pinn, color="#c62828", lw=1.1)
        ax.set_xlim(t0, max(t_int + 40, tp[-1] + 10))
        ax.set_ylim(1e-12, 1)
        ax.set_title(f"{br.NAME[case]}: относительная амплитуда колебаний расхода", fontsize=9)
        ax.set_xlabel("t, с", fontsize=8)
        if row == 0:
            ax.legend(fontsize=7, loc="upper left")
        # --- инкремент ---
        ax = axes[row, 1]
        ax.plot(te, se, color="#7b1fa2", lw=1.2)
        ax.axhline(0, color="0.3", lw=0.6)
        ax.axhspan(-0.1, 0, color="#7b1fa2", alpha=0.08)
        for x, col, ls in ((t_cap, "#1a7f37", "--"), (t_th, "#7b1fa2", "--"), (t_int, "k", "--")):
            ax.axvline(x, color=col, lw=0.9, ls=ls)
        if t_pinn:
            ax.axvline(t_pinn, color="#c62828", lw=1.1)
        ax.set_xlim(t0, max(t_int + 40, tp[-1] + 10)); ax.set_ylim(-1.2, 0.4)
        ax.set_title("наибольший инкремент колебательных мод σ, 1/с (полоса — слабое затухание, σ > −0,1)", fontsize=8)
        ax.set_xlabel("t, с", fontsize=8)
        # --- скачки на стыках ---
        ax = axes[row, 2]
        if len(kp):
            ax.semilogy(kp[:, 0], np.abs(kp[:, 1]) + 1e-12, ".", ms=2, color="#2a78d6", label="PINN: стыки окон")
        if len(ki):
            ax.semilogy(ki[:, 0], np.abs(ki[:, 1]) + 1e-12, ".", ms=2, color="k", label="интегратор в те же моменты")
        ax.axvline(t_cap, color="#1a7f37", lw=0.9, ls="--")
        ax.set_xlim(t0, max(t_int + 40, tp[-1] + 10)); ax.set_ylim(1e-9, 1e-2)
        ax.set_title("скачок производной расхода на стыке |Δṁ′|/ṁ, 1/с", fontsize=8)
        ax.set_xlabel("t, с", fontsize=8)
        if row == 0:
            ax.legend(fontsize=7, loc="upper left", markerscale=4)
        # --- числа ---
        def at(x, tt, aa):
            return float(np.interp(x, tt, aa)) if tt[0] <= x <= tt[-1] else float("nan")
        sig_cap = float(np.interp(t_cap, te, se))
        weak = (te >= t0) & (se > -0.1) & (te <= t_th)
        t_weak = float(te[weak][0]) if weak.any() else None
        kb = kp[(kp[:, 0] > t_cap - 120) & (kp[:, 0] < t_cap)] if len(kp) else np.zeros((0, 2))
        ka = kp[(kp[:, 0] > t_cap) & (kp[:, 0] < min(t_th, t_cap + 120))] if len(kp) else np.zeros((0, 2))
        def med(tt, aa, a, b):
            k = (tt >= a) & (tt <= b)
            return float(np.median(aa[k])) if k.any() else float("nan")
        # период колебаний PINN после перехода на окна по 1 с: максимум спектра отклонения от медленной составляющей
        from scipy.signal import savgol_filter
        gg = np.arange(t_cap + 5, tp[-1], 0.05); vv = np.interp(gg, tp, mp)
        rr = vv/savgol_filter(vv, int(round(2*P_th/0.05)) | 1, 3, mode="interp") - 1
        ff = np.fft.rfftfreq(len(rr), 0.05); SS = np.abs(np.fft.rfft((rr - rr.mean())*np.hanning(len(rr))))
        kk = (ff > 1/40) & (ff < 2.0)
        per_pinn = 1/ff[kk][np.argmax(SS[kk])]
        # запаздывание интегратора по eq:ch2-delay
        a_th, a_on = med(tai, ai, t_th - 2, t_th + 2), at(t_int, tai, ai)
        delay = np.sqrt(2*np.log(a_on/a_th)/th["sigma_slope_per_s"])
        print(f"\n{br.NAME[case]} ({sub}):")
        print(f"  окна ≤ 1 с с t = {t_cap:.1f} с; σ в этот момент {sig_cap:+.3f} 1/с; слабое затухание (σ > −0,1) с {t_weak} с")
        print(f"  граница устойчивости модели {t_th:.1f} с, dσ/dt = {th['sigma_slope_per_s']:.2e} 1/с², период на границе {P_th:.2f} с")
        print(f"  возникновение колебаний: PINN {t_pinn} с; интегратор {t_int:.1f} с")
        print(f"  амплитуда PINN (медиана): за 100 с до окон ≤ 1 с {med(tap, ap, t_cap - 100, t_cap - 2):.1e}, "
              f"через 10–20 с после {med(tap, ap, t_cap + 10, t_cap + 20):.1e}, на границе ±2 с {med(tap, ap, t_th - 2, t_th + 2):.1e}")
        print(f"  амплитуда интегратора (медиана): за 100 с до {med(tai, ai, t_cap - 100, t_cap - 2):.1e}, "
              f"на границе ±2 с {a_th:.1e}, при возникновении колебаний {a_on:.1e}")
        print(f"  запаздывание интегратора за границей {t_int - t_th:.0f} с; √(2 ln(a_on/a_th)/σ′) = {delay:.0f} с")
        print(f"  скачки на стыках PINN |Δṁ′|/ṁ, медиана: за 120 с до включения окон ≤ 1 с {np.median(np.abs(kb[:, 1])) if len(kb) else float('nan'):.1e}"
              f" (окон {len(kb)}), после {np.median(np.abs(ka[:, 1])) if len(ka) else float('nan'):.1e} (окон {len(ka)})")
        if len(ki):
            print(f"  та же величина у интегратора, медиана {np.median(np.abs(ki[:, 1])):.1e}")
        print(f"  период колебаний PINN после перехода на окна по 1 с {per_pinn:.2f} с; период моды на границе {P_th:.2f} с")
        lb = lens[ends < t_cap]
        print(f"  длина окон до включения ограничения: медиана {np.median(lb[-50:]):.2f} с (последние 50 окон)")
    fig.tight_layout(); fig.savefig(FIG/"H_onset_cause.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
