"""Граница устойчивости и возникновение колебаний при увеличении мощности: численное решение (основная и вдвое
меньшая скорость роста мощности), нейросетевое решение, ТЕМПА-СК (ВКР, глава 3; 07.10.2026; внутренний сценарий).

Для каждого режима:
  t_th      — σ = 0 квазистационарного режима (от скорости роста мощности не зависит);
  t_dyn     — σ_ref = 0, σ_ref = Re[λ(J(u_s + η)) − κ] (поправки первого порядка, verify_osc.Reference); то же при
              вдвое меньшей скорости (поправки вдвое меньше);
  t_c       — нуль прямой, приближающей σ̂(t) решения на участке 10⁻⁸ ≤ A ≤ 10⁻² (линейный режим);
  t_on      — первый максимум N_TPC(t) с подтверждением (правило п. 2.2.3) и моменты A = 10⁻³, 10⁻² ṁ*;
  A_th      — амплитуда колебаний расхода в момент t_dyn: у численного решения — пересчётом с первого момента,
              где A ≥ 10⁻⁸ и оценка годна, по σ_ref: A_th = A(t₁)·exp(−∫σ_ref dt) (σ_ref проверен на том же решении);
              у нейросетевого — непосредственно по скользящей оценке в момент t_dyn;
  запаздывание по формуле t_on − t_dyn из ∫_{t_dyn}^{t_on} σ_ref dt = ln(A_on/A_th).
Результат: onset.json. Запуск: /Users/suchotin/pinn/.venv/bin/python -B onset_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent/"tempa"))
import verify_osc as vo  # noqa: E402
import verify_tempa as vt  # noqa: E402

CASES = vo.CASES


def zero_cross(t, y):
    k = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    if not len(k):
        return None
    i = k[0]
    return float(t[i] - y[i]*(t[i + 1] - t[i])/(y[i + 1] - y[i]))


def first_level(t, A, level, ok):
    """Первый момент, после которого A ≥ level (линейная интерполяция ln A между соседними оценками)."""
    k = np.flatnonzero(ok & (A >= level))
    for i in k:
        if i == 0:
            continue
        if A[i - 1] < level:
            return float(t[i - 1] + (t[i] - t[i - 1])*np.log(level/A[i - 1])/np.log(A[i]/A[i - 1]))
    return float(t[k[0]]) if len(k) else None


def series(case, label, t, m_in, m_out, power_shift=None):
    S = vt.load_series()
    T = S[(case, "tempa")]
    tp = T.t_power if power_shift is None else power_shift(T.t_power)
    grid = np.round(np.arange(vt.T_SKIP, t[-1] + 1e-9, 0.01 if np.median(np.diff(t)) < 0.04 else 0.05), 10)
    return vt.Series(label, t, m_in, m_out, tp, T.power, float(t[-1]), T.h_in, grid=grid)


def onset_of(X):
    raw = X.onset_first_max()
    conf, _ = X.onset_confirmed()
    return dict(first_max=raw["t"] if raw else None, first_max_ntpc=raw["ntpc"] if raw else None,
                confirmed=conf["t"] if conf else None, confirmed_ntpc=conf["ntpc"] if conf else None)


def main():
    out = {}
    S = vt.load_series()
    for case in CASES:
        ref = vo.Reference(case)
        t = ref.t
        tt = np.arange(t[0], t[-1], 0.05)
        R = dict(t_th=ref.t_th)
        a1, a2 = ref.at(tt, 1.0), ref.at(tt, 0.5)
        R["t_dyn"] = zero_cross(tt, a1["sigma_ref"])
        R["t_dyn_slow"] = zero_cross(tt, a2["sigma_ref"])
        if ref.t_th is not None:
            i = np.searchsorted(t, ref.t_th)
            R["sigma_prime"] = float((ref.lam.real[i + 5] - ref.lam.real[i - 5])/(t[i + 5] - t[i - 5]))
            R["ntpc_th"] = float(np.interp(ref.t_th, t, ref.ntpc))
            R["ntpc_rate"] = float((ref.ntpc[i + 5] - ref.ntpc[i - 5])/(t[i + 5] - t[i - 5]))
            R["period_th"] = float(np.interp(ref.t_th, t, 2*np.pi/ref.lam.imag))
        sl = np.load(vo.DATA/"verify"/f"sliding_{case}.npz")
        g = lambda r, q: sl[f"{r}__{q}"]
        # ---------------------------------------------------------------- решения
        tn, mn = vo.numerical(case)
        zg = np.load(vo.DATA/"grid"/f"FK_{case}_n128_{vo.TAG}.npz")
        sols = dict(num=series(case, "num", tn, mn, zg["grid_mdot_out"]))
        zs = np.load(vo.DATA/"slow"/f"FK_{case}_slow2.npz")
        ts = zs["grid_tau"] + 2.0
        stretch = lambda x: np.where(x > 12., 12. + 2.*(x - 12.), x)
        sols["slow"] = series(case, "slow", ts, zs["grid_mdot_in"], zs["grid_mdot_out"], power_shift=stretch)
        zp = np.load(vo.DATA/"verify"/f"states_{case}.npz")
        kp = np.isfinite(zp["gin"])
        kf = float(zp["K_FLOW"])
        sols["pinn"] = series(case, "pinn", zp["tau"][kp] + 2.0, zp["gin"][kp]*kf, zp["gout"][kp]*kf)
        sols["tempa"] = S[(case, "tempa")]
        unslow = lambda x: None if x is None else float(12. + (x - 12.)/2.) if x > 12. else float(x)
        for name, X in sols.items():
            o = onset_of(X)
            if name == "slow":                   # моменты медленного расчёта — к моменту основной рампы с той же мощностью
                o = {k: (unslow(v) if k in ("first_max", "confirmed") else v) for k, v in o.items()}
            r = g(name, "rel_amp")
            te = g(name, "t_eq")
            okA = g(name, "snr") >= 10
            o["t_A1e-3"] = first_level(te, r, 1e-3, okA)
            o["t_A1e-2"] = first_level(te, r, 1e-2, okA)
            o["t_end"] = float(X.t_end) if name != "slow" else unslow(float(X.t_end))
            # нуль σ̂ на участке линейного роста
            v = g(name, "valid").astype(bool) & (r >= 1e-8) & (r <= 1e-2)
            if v.sum() >= 5:
                p = np.polyfit(te[v], g(name, "sigma")[v], 1)
                o["t_c"] = float(-p[1]/p[0]) if p[0] > 0 else None
                o["t_c_span"] = [float(te[v].min()), float(te[v].max())]
                o["dsigma_med"] = float(np.median((g(name, "sigma") - g(name, "sigma_ref"))[v]))
            # амплитуда в момент t_dyn
            tdyn = R["t_dyn_slow"] if name == "slow" else R["t_dyn"]
            if tdyn is not None:
                if name in ("num", "slow"):
                    vv = np.flatnonzero(g(name, "valid").astype(bool) & (r >= 1e-8) & (te > tdyn))
                    if len(vv):
                        j = vv[0]
                        rate = 0.5 if name == "slow" else 1.0
                        grid = np.linspace(tdyn, te[j], 2001)
                        integ = np.trapezoid(ref.at(grid, rate)["sigma_ref"], grid)*(1/rate if name == "slow" else 1.0)
                        o["A_th"] = float(r[j]*np.exp(-integ))
                        o["A_th_from"] = float(te[j])
                else:
                    j = int(np.argmin(np.abs(te - tdyn)))
                    o["A_th"] = float(r[j])
                    o["A_th_snr"] = float(g(name, "snr")[j])
            out.setdefault(case, R)[name] = o
        # запаздывание по формуле для численных решений (A = 10⁻²)
        for name, rate in (("num", 1.0), ("slow", 0.5)):
            o = R[name]
            tdyn = R["t_dyn"] if name == "num" else R["t_dyn_slow"]
            if o.get("A_th") and tdyn is not None:
                grid = np.arange(tdyn, t[-1], 0.05)
                cum = np.cumsum(ref.at(grid, rate)["sigma_ref"])*0.05/rate
                k = np.flatnonzero(cum >= np.log(1e-2/o["A_th"]))
                o["t_A1e-2_formula"] = float(tdyn + (grid[k[0]] - tdyn)) if len(k) else None
        print(case, json.dumps({k: (v if not isinstance(v, dict) else {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                                                         for kk, vv in v.items()})
                                for k, v in R.items()}, ensure_ascii=False))
    (HERE/"onset.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
