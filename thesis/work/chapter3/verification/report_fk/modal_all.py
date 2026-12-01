"""Модальный разбор единых прогонов во всех режимах (глава 3, редакция 8; внутренний отчёт, не текст ВКР).

Данные — data/ramp_modal_all/<режим>.npz (ramp_modal.py на cvh100: численное решение с плотным выводом состояния
u = (h*_1..h*_N, I), квазистационарные режимы через 2 с — λ, ŵ, v, u_s; состояние нейросетевого решения u_θ и его
невязка r в приведённой системе).
Для каждого режима:
  σ′ — скорость роста инкремента на границе устойчивости (из расчёта собственных значений, data/eigs);
  a(t) = ŵ^H (u − u_s) — модальная амплитуда численного решения; её колебательная часть a_k = a − ⟨a⟩_P (среднее за
      период моды убирает медленное отставание от квазистационарного режима);
  a_th — амплитуда колебательной части на границе: a_k(t_1)·exp(−∫_{t_th}^{t_1} σ dt) по моментам t_1, где |a_k| уже
      больше 1e-6 и меньше 1e-2 (медиана оценок);
  e(t) = ŵ^H (u_θ − u) — отклонение нейросетевого решения от численного вдоль моды; e_th = |e(t_th)|;
  κ = ⟨f ē⟩/⟨|e|²⟩, f = ŵ^H r / K_TIME — добавка к собственному значению от невязки нейросетевого решения на участках:
      длинные окна (60 с до перехода на окна ≤ 1 с), окна ≤ 1 с до границы, после границы до возникновения колебаний
      в нейросетевом решении;
  запаздывание по формуле t_on − t_th = sqrt(2 ln(a_on/a_th)/σ′) с a_on = |a_k(t_on)| — для численного решения.
Результат — печать и modal_all.json. Запуск: /Users/suchotin/pinn/.venv/bin/python -B modal_all.py
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.argv = sys.argv[:1]
import build_report as br  # noqa: E402

CASES = ["K20_N0p5", "K20_N1p0", "K20_N1p5", "K20_N2p0", "K20_N2p5", "K10_N1p5", "K05_N1p5"]
SUB = {c: ("results_v2_fresh" if c in ("K20_N2p0", "K20_N2p5") else "results_v2") for c in CASES}
ON_P = {"K20_N0p5": None, "K20_N1p0": 1463.1, "K20_N1p5": 972.7, "K20_N2p0": 1658.6, "K20_N2p5": 1439.7,
        "K10_N1p5": 870.9, "K05_N1p5": 1187.7}
ON_M = {"K20_N0p5": 2460.4, "K20_N1p0": 1618.3, "K20_N1p5": 1146.8, "K20_N2p0": 1799.9, "K20_N2p5": 1428.5,
        "K10_N1p5": 1051.9, "K05_N1p5": 1356.1}


def interp_c(x, xp, fp):
    return np.array([np.interp(x, xp, fp[:, j].real) + 1j*np.interp(x, xp, fp[:, j].imag) for j in range(fp.shape[1])]).T


def moving(x, n):
    k = np.ones(n)/n
    return np.convolve(x.real, k, "same") + 1j*np.convolve(x.imag, k, "same")


def kappa(f, e, k):
    if k.sum() < 20:
        return None
    return complex(np.sum(f[k]*np.conj(e[k]))/np.sum(np.abs(e[k])**2))


def main():
    out = {}
    print("режим | t_th | σ′, 1/с² | P_th | a_th численное | e_th нейросетевое | t_on−t_th факт / формула (числ.) | "
          "Re κ: длинные окна; окна ≤1 с до границы; после границы | σ на этих участках")
    for c in CASES:
        p = br.DATA/"ramp_modal_all"/f"{c}.npz"
        if not p.exists():
            print(c, "нет данных")
            continue
        z = np.load(p)
        t = z["tau"] + 2.0
        dt = t[1] - t[0]
        et, lam, YL, US = z["eig_t"], z["lam"], z["YL"], z["US"]
        kt = float(z["K_TIME"])
        eig = json.load(open(br.DATA/"eigs"/f"FK_{c}.json"))
        th, sp = eig["threshold"]["t"], eig["threshold"]["sigma_slope_per_s"]
        P_th = eig["threshold"]["period"]
        yl = interp_c(t, et, YL)
        us = np.array([np.interp(t, et, US[:, j]) for j in range(US.shape[1])]).T
        sig = np.interp(t, et, lam.real)
        a = np.sum(np.conj(yl)*(z["U_int"] - us), 1)
        n = max(3, int(round(P_th/dt)))
        ak = a - moving(a, n)
        ok = (t > t[0] + P_th) & (t < t[-1] - P_th)
        # a_th: обратный пересчёт по ∫σ dt от моментов, где колебание уже различимо
        cum = np.concatenate([[0], np.cumsum(0.5*(sig[1:] + sig[:-1])*dt)])
        I_th = np.interp(th, t, cum)
        direct = float(np.abs(np.interp(th, t[ok], ak[ok].real) + 1j*np.interp(th, t[ok], ak[ok].imag)))
        sel = ok & (t > th) & (np.abs(ak) > 1e-5) & (np.abs(ak) < 1e-3)
        if direct > 1e-5:
            a_th, a_th_spread, a_th_how = direct, 0.0, "прямо"
        elif sel.sum() > 10:
            est = np.log(np.abs(ak[sel])) - (cum[sel] - I_th)
            a_th, a_th_spread, a_th_how = float(np.exp(np.median(est))), float(np.std(est)), "пересчёт"
        else:
            a_th, a_th_spread, a_th_how = None, None, "—"
        on = ON_M[c]
        a_on = float(np.interp(on, t[ok], np.abs(ak[ok]))) if t[ok][0] <= on <= t[ok][-1] else None
        delay_formula = float(np.sqrt(2*np.log(a_on/a_th)/sp)) if a_on and a_th and a_on > a_th else None
        # нейросетевое решение
        have = np.isfinite(z["U_P"][:, 0])
        e = np.full(len(t), np.nan + 0j)
        e[have] = np.sum(np.conj(yl[have])*(z["U_P"][have] - z["U_int"][have]), 1)
        f = np.full(len(t), np.nan + 0j)
        f[have] = np.sum(np.conj(yl[have])*z["R"][have], 1)/kt
        e_th = float(np.abs(np.interp(th, t[have], e[have].real) + 1j*np.interp(th, t[have], e[have].imag))) \
            if have.any() and t[have][0] <= th <= t[have][-1] else None
        man = json.load(open(br.DATA/"pinn_ramp"/c/SUB[c]/"manifest.json"))
        t_cap = man["window_policy"]["cap_start_tau_s"] + 2
        on_p = ON_P[c]
        end_p = t[have][-1] if have.any() else None
        stop_short = on_p if on_p else min(end_p, ON_M[c])
        segs = {"long": (t_cap - 60, t_cap), "short": (t_cap, stop_short)}
        kap, sg, grow = {}, {}, {}
        for name, (a0, a1) in segs.items():
            k = have & (t >= a0) & (t < a1) & (np.abs(e) > 0)
            kk = kappa(f, e, k)
            kap[name] = None if kk is None else [kk.real, kk.imag]
            sg[name] = float(np.mean(sig[k])) if k.sum() else None
            grow[name] = float(np.polyfit(t[k], np.log(np.abs(e[k])), 1)[0]) if k.sum() > 20 else None
        out[c] = dict(t_th=th, sigma_slope=sp, P_th=P_th, t_cap=t_cap, a_th=a_th, a_th_spread=a_th_spread, a_on=a_on,
                      delay_fact=on - th, delay_formula=delay_formula, e_th=e_th, kappa=kap, sigma_seg=sg, grow=grow,
                      a_th_how=a_th_how, segments=segs, e_start_short=None,
                      e_series=dict(t=t[have][::20].round(2).tolist(), abs_e=np.abs(e[have][::20]).tolist()),
                      ak_series=dict(t=t[ok][::20].round(2).tolist(), abs_ak=np.abs(ak[ok][::20]).tolist()),
                      sigma_series=dict(t=et.tolist(), sigma=lam.real.tolist(), omega=lam.imag.tolist()))
        fmt = lambda x: "—" if x is None else (f"{x:.1e}" if isinstance(x, float) else str(x))
        kfmt = lambda x: "—" if x is None else f"{x[0]:+.3f}"
        print(f"{br.NAME[c]} | t_th {th:.1f} | σ′ {sp:.2e} | a_th {fmt(a_th)} ({a_th_how}, разброс ln {fmt(a_th_spread)}) | e_th {fmt(e_th)} | "
              f"запаздывание {on - th:.0f} / формула {fmt(delay_formula)} | окна ≤1 с с {t_cap:.1f} | "
              f"длинные окна: σ {fmt(sg['long'])}, рост |e| {fmt(grow['long'])} | окна ≤1 с до {stop_short:.0f}: σ {fmt(sg['short'])}, рост |e| {fmt(grow['short'])}")
    json.dump(out, open(br.HERE/"modal_all.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
