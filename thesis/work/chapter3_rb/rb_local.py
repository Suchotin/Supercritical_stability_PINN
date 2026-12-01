"""Местные период, инкремент и амплитуда колебаний расхода на входе при увеличении мощности (10.10.2026; рабочий
сценарий к п. 3.5.2 главы 3): численное решение (128 объёмов) и нейросетевое решение (прогон V5).

Сигнал — отклонение расхода на входе от расхода квазистационарного режима при мощности того же момента,
δṁ(t) = ṁ_in(t) − ṁ*(t) (ṁ* — data/dense/dense_FK_<режим>.npz, стационарные режимы через 1 с, как в
verify_osc.py). Оценки по циклам (как osc_lib.cycles, логарифмический декремент; экстремумы уточняются параболой): A_k — полуразмах цикла δṁ,
P_k — интервал между соседними максимумами, σ_k = ln(A_{k+1}/A_k)/P_k. Для сравнения — инкремент σ и период
2π/ω собственного значения линеаризованной системы квазистационарного режима λ = σ + iω (тот же файл).
Запуск: /Users/suchotin/pinn/.venv/bin/python -B rb_local.py  ->  rb_local.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RF = HERE.parent/"chapter3/verification/report_fk"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RF))
sys.argv = sys.argv[:1]
import build_report as br  # noqa: E402
import osc_lib as ol  # noqa: E402
import rb_analysis as ra  # noqa: E402

T = json.load(open(HERE/"rb_tables.json"))
BOTH = T["pinn_ramp"]["agg"]["both"]


def cycles(t, x, dt=0.01, min_sep=0.3):
    """Как osc_lib.cycles, но моменты и значения экстремумов уточняются параболой по трём соседним отсчётам
    (без уточнения период квантуется шагом сетки 0,01 с)."""
    g = np.arange(t[0], t[-1] + 1e-12, dt)
    y = np.interp(g, t, x)
    d = np.diff(y)
    idx = np.flatnonzero(np.sign(d[1:]) != np.sign(d[:-1])) + 1
    ex = []
    for i in idx:
        kind = 1 if d[i - 1] > 0 else -1
        den = y[i - 1] - 2*y[i] + y[i + 1]
        sh = 0.5*(y[i - 1] - y[i + 1])/den if den != 0 else 0.0
        sh = float(np.clip(sh, -0.5, 0.5))
        te_, ye_ = g[i] + sh*dt, y[i] - 0.25*(y[i - 1] - y[i + 1])*sh
        if ex and ex[-1][0] == kind:
            if (kind == 1 and ye_ > ex[-1][2]) or (kind == -1 and ye_ < ex[-1][2]):
                ex[-1] = (kind, te_, ye_)
            continue
        if ex and min_sep is not None and te_ - ex[-1][1] < min_sep:
            ex.pop()
            continue
        ex.append((kind, te_, ye_))
    mx = [(tt, yy) for kd, tt, yy in ex if kd == 1]
    rows = []
    for (ta, ya), (tb, yb) in zip(mx[:-1], mx[1:]):
        mins = [yy for kd, tt, yy in ex if kd == -1 and ta < tt < tb]
        if mins:
            rows.append(dict(t=.5*(ta + tb), period=tb - ta, amp=.5*(.5*(ya + yb) - min(mins))))
    out = []
    for r0, r1 in zip(rows[:-1], rows[1:]):
        if r0["amp"] > 0 and r1["amp"] > 0:
            out.append(dict(t=.5*(r0["t"] + r1["t"]), period=.5*(r0["period"] + r1["period"]), amp=r0["amp"],
                            sigma=np.log(r1["amp"]/r0["amp"])/(r1["t"] - r0["t"])))
    return out


def dense(c):
    z = np.load(RF/"data/dense"/f"dense_FK_{c}.npz")
    return z["t"], z["mdot"], z["lam"]


def local(c, t, m, t0, t1):
    td, md, _ = dense(c)
    k = (t >= t0) & (t <= min(t1, td[-1]))
    x = m[k] - np.interp(t[k], td, md)
    rows = cycles(t[k], x, dt=0.01, min_sep=0.3)
    return [dict(t=r["t"], period=r["period"], amp=r["amp"], sigma=r["sigma"]) for r in rows]


def main():
    out = {}
    for c in BOTH:
        td, md, lam = dense(c)
        k = np.flatnonzero(np.diff(np.sign(lam.real)) > 0)
        t_th = float(td[k[0]] - lam.real[k[0]]*(td[k[0] + 1] - td[k[0]])/(lam.real[k[0] + 1] - lam.real[k[0]]))
        t1n, m1n, _, _ = br.integ(c, 128)
        tp, mp = ra.pinn_series(c)
        rows = T["pinn_ramp"]["rows"][c]
        t0 = t_th - 50.0
        num = local(c, t1n, m1n, t0, float(t1n[-1]))
        pin = local(c, tp, mp, t0, float(tp[-1]))
        out[c] = dict(t_th=t_th, on_num=rows["on_t_num"], on_pinn=rows["on_t"], num=num, pinn=pin,
                      eig=dict(t=td.tolist(), sigma=lam.real.tolist(), period=(2*np.pi/lam.imag).tolist()))
        # сравнение с собственными значениями на общем участке после возникновения колебаний в нейросетевом решении
        def dev(rows_, t_a, t_b):
            r = [x for x in rows_ if t_a <= x["t"] <= t_b and x["amp"] > 0]
            if not r:
                return None
            s_e = np.interp([x["t"] for x in r], td, lam.real)
            p_e = np.interp([x["t"] for x in r], td, 2*np.pi/lam.imag)
            ds = np.array([x["sigma"] for x in r]) - s_e
            dp = 100*(np.array([x["period"] for x in r])/p_e - 1)
            return dict(n=len(r), sigma_mean=float(ds.mean()), sigma_rms=float(np.sqrt((ds**2).mean())),
                        period_mean=float(dp.mean()), period_rms=float(np.sqrt((dp**2).mean())))
        t_a = rows["on_t"]
        t_b = min(float(t1n[-1]), float(tp[-1]))
        out[c]["dev_num"] = dev(num, t_a, t_b)
        out[c]["dev_pinn"] = dev(pin, t_a, t_b)
        # отношение амплитуд двух решений в одни и те же моменты (по циклам, интерполяция ln A)
        def lnA(rows_):
            r = [x for x in rows_ if x["amp"] > 0]
            return np.array([x["t"] for x in r]), np.log(np.array([x["amp"] for x in r]))
        ta, la = lnA(num)
        tb, lb = lnA(pin)
        grid = np.arange(max(ta[0], tb[0], t_th), min(ta[-1], tb[-1]), 5.0)
        ratio = np.exp(np.interp(grid, tb, lb) - np.interp(grid, ta, la)) if len(grid) else np.array([])
        out[c]["ratio"] = dict(t=grid.tolist(), r=ratio.tolist())
        # постоянное отношение амплитуд k: медиана при надёжной амплитуде численного решения (> 1e-8 кг/с) и
        # линейной амплитуде нейросетевого (< 1e-3 кг/с); прогноз сдвига Δt: ∫_{t_on,Ч − Δt}^{t_on,Ч} σ dt = ln k
        g = np.arange(max(ta[0], tb[0]), min(ta[-1], tb[-1]), 0.5)
        An, Ap = np.exp(np.interp(g, ta, la)), np.exp(np.interp(g, tb, lb))
        sel = (An > 1e-8) & (Ap < 1e-3)
        if sel.sum() >= 3:
            K = float(np.median(Ap[sel]/An[sel]))
            ton = rows["on_t_num"]
            D = np.linspace(0, 200, 4001)
            I = np.array([np.trapezoid(np.interp(np.linspace(ton - d, ton, 400), td, lam.real),
                                       np.linspace(ton - d, ton, 400)) for d in D])
            shift = float(np.interp(np.log(K), I, D)) if K > 1.0 else 0.0
            out[c]["k"] = dict(k=K, k_min=float((Ap[sel]/An[sel]).min()), k_max=float((Ap[sel]/An[sel]).max()),
                               n=int(sel.sum()), t_from=float(g[sel][0]), t_to=float(g[sel][-1]),
                               shift_pred=shift, shift_obs=float(ton - rows["on_t"]))
        print(f"{c}: t_th {t_th:.1f}, t_on Н {rows['on_t']:.1f} Ч {rows['on_t_num']:.1f}; циклов Ч {len(num)} Н {len(pin)}; "
              f"после t_on,Н: Ч {out[c]['dev_num']} | Н {out[c]['dev_pinn']}; отношение амплитуд Н/Ч "
              f"{np.round(ratio[::max(1, len(ratio)//8)], 1) if len(ratio) else '—'}; k {out[c].get('k')}")
    (HERE/"rb_local.json").write_text(json.dumps(out, ensure_ascii=False, default=float))
    print("ok")


if __name__ == "__main__":
    main()
