"""Данные для таблиц главы 3, редакция 8 (06.10.2026; внутренний отчёт, не текст ВКР). Только единые прогоны.

  windows    — расписание окон нейросетевого решения: момент перехода на окна ≤ 1 с, доли времени по длинам окон;
  predev     — расход до колебаний: отклонение нейросетевого решения от численного и оценка погрешности дискретизации
               численного решения на 128 КО по Ричардсону для первого порядка, ε = 4/3·(ṁ_128 − ṁ_512);
  cycles     — инкремент и период по циклам (ch3_numbers.json) по диапазонам амплитуды, оба решения;
  n25        — экстремумы расхода при K20, N_SPC = 2,5: численное, нейросетевое, ТЕМПА-СК;
  drop25     — сдвиг быстрого спада расхода при N_SPC = 2,5 между численным решением и ТЕМПА-СК.
Результат — печать и ch3_tables.json. Запуск: /Users/suchotin/pinn/.venv/bin/python -B ch3_tables.py
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.argv = sys.argv[:1]
import build_report as br  # noqa: E402

CASES = ["K20_N0p5", "K20_N1p0", "K20_N1p5", "K20_N2p0", "K20_N2p5", "K10_N1p5", "K05_N1p5", "K02_N1p5"]
SUB = {c: ("results_v2_fresh" if c in ("K20_N2p0", "K20_N2p5") else "results_v2") for c in CASES}
THESIS = br.HERE.parents[3]
TEMPA = THESIS/"work/chapter3/verification/tempa/data/tempa_series.npz"
ON_P = {"K20_N0p5": None, "K20_N1p0": 1463.1, "K20_N1p5": 972.7, "K20_N2p0": 1658.6, "K20_N2p5": 1439.7,
        "K10_N1p5": 870.9, "K05_N1p5": 1187.7, "K02_N1p5": None}
ON_M = {"K20_N0p5": 2460.4, "K20_N1p0": 1618.3, "K20_N1p5": 1146.8, "K20_N2p0": 1799.9, "K20_N2p5": 1428.5,
        "K10_N1p5": 1051.9, "K05_N1p5": 1356.1, "K02_N1p5": None}
ON_512 = {"K20_N0p5": 2415.82, "K20_N1p0": 1628.16, "K20_N1p5": 1139.10, "K20_N2p0": 1799.85, "K20_N2p5": 1427.54,
          "K10_N1p5": 1046.65, "K05_N1p5": 1335.05, "K02_N1p5": None}
OUT = {}


def pinn(c):
    d = br.DATA/"pinn_ramp"/c/SUB[c]
    tr = np.load(d/"trace.npz")["trace"]
    t, i = np.unique(np.round(tr[:, 0] + 2.0, 9), return_index=True)
    return t, tr[i, 1], json.load(open(d/"diagnostics.json")), json.load(open(d/"manifest.json"))


def windows():
    print("Окна: режим | переход на окна ≤ 1 с, с | доля времени: >1 с, 1 с, <1 с | число окон <1 с")
    res = {}
    for c in CASES:
        _, _, dg, man = pinn(c)
        acc = [x for x in dg if x.get("accepted")]
        t0 = np.array([x["t0"] + 2 for x in acc]); L = np.array([x["t1"] - x["t0"] for x in acc])
        cap = man["window_policy"]["cap_start_tau_s"] + 2
        tot = L.sum()
        res[c] = dict(t_cap=cap, t0=t0.tolist(), L=L.tolist(), share_long=float(L[L > 1 + 1e-9].sum()/tot),
                      share_1=float(L[np.abs(L - 1) < 1e-6].sum()/tot), share_short=float(L[L < 1 - 1e-6].sum()/tot),
                      n_short=int((L < 1 - 1e-6).sum()), max_L=float(L.max()))
        r = res[c]
        print(f"  {br.NAME[c]} | {cap:.1f} | {r['share_long']:.2f}, {r['share_1']:.2f}, {r['share_short']:.2f} | {r['n_short']}, "
              f"наибольшее окно {r['max_L']:.2f} с")
    OUT["windows"] = res


def predev():
    print("До колебаний: режим | участок | δ: среднее, ср.кв., max | среднее |δ| | погрешность дискретизации 128 КО (Ричардсон): среднее, max")
    res = {}
    for c in CASES:
        tp, mp, _, _ = pinn(c)
        t1, m1, _, _ = br.integ(c, 128)
        t5, m5, _, _ = br.integ(c, 512)
        T = min(x for x in (ON_P[c], ON_M[c], ON_512[c], tp[-1], t1[-1], t5[-1]) if x)
        k = (tp >= 20) & (tp <= T)
        d = 100*(mp[k]/np.interp(tp[k], t1, m1) - 1)
        g = np.arange(20, T, 0.1)
        eps = 100*(4/3)*np.abs(np.interp(g, t1, m1) - np.interp(g, t5, m5))/np.interp(g, t1, m1)
        dp = np.abs(100*(np.interp(g, tp, mp)/np.interp(g, t1, m1) - 1))
        res[c] = dict(T=float(T), mean=float(d.mean()), rms=float(np.sqrt((d**2).mean())), max=float(np.abs(d).max()),
                      t_max=float(tp[k][np.argmax(np.abs(d))]), abs_mean=float(dp.mean()), eps_mean=float(eps.mean()),
                      eps_max=float(eps.max()), share_below=float((dp <= eps).mean()))
        r = res[c]
        print(f"  {br.NAME[c]} | 20–{T:.0f} | {r['mean']:+.4f}, {r['rms']:.4f}, {r['max']:.3f} (t={r['t_max']:.0f}) | {r['abs_mean']:.4f} | "
              f"{r['eps_mean']:.4f}, {r['eps_max']:.3f}; доля времени |δ| ≤ ε: {r['share_below']:.2f}")
    OUT["predev"] = res


def cycles():
    d = json.load(open(br.HERE/"ch3_numbers.json"))["cycles"]
    bands = [(0, 0.003), (0.003, 0.01), (0.01, 0.03), (0.03, 1)]
    print("Циклы: режим | решение | по диапазонам амплитуды (0–0,3; 0,3–1; 1–3; >3 %): n, ср. Δσ, ср. ΔP/P %")
    res = {}
    for c, v in d.items():
        res[c] = {}
        for who in ("PINN", "модель"):
            rows = v[who]
            out = []
            for a, b in bands:
                sel = [r for r in rows if a <= r["amp"] < b]
                if sel:
                    out.append(dict(band=[a, b], n=len(sel), dsig=float(np.mean([r["sigma"] - r["sigma_eig"] for r in sel])),
                                    dP=float(np.mean([100*(r["period"]/r["P_eig"] - 1) for r in sel])),
                                    dsig_max=float(np.max(np.abs([r["sigma"] - r["sigma_eig"] for r in sel])))))
                else:
                    out.append(dict(band=[a, b], n=0))
            res[c][who] = out
            print(f"  {br.NAME[c]} | {who} | " + "; ".join(f"n={o['n']}" + (f", {o['dsig']:+.3f}, {o['dP']:+.1f}" if o['n'] else "") for o in out))
    OUT["cycles_bands"] = res


def n25():
    c = "K20_N2p5"
    tp, mp, _, _ = pinn(c)
    t1, m1, _, _ = br.integ(c, 128)
    z = np.load(TEMPA)
    tt, mt = z[f"{c}__t"], z[f"{c}__m_in"]

    def ext(t, y, a, b):
        k = (t >= a) & (t <= b)
        t, y = t[k], y[k]
        i = np.flatnonzero((np.sign(np.diff(y))[1:] != np.sign(np.diff(y))[:-1])) + 1
        out = []
        for j in i:
            kind = "max" if y[j] > y[j - 1] else "min"
            if out and out[-1][2] == kind:
                continue
            out.append((float(t[j]), float(y[j]), kind))
        return out
    res = dict(model=ext(t1, m1, 1415, t1[-1]), pinn=ext(tp, mp, 1415, tp[-1]), tempa=ext(tt, mt, 1415, tt[-1]))
    for k, v in res.items():
        print(f"  N2,5 {k}: " + "; ".join(f"{a:.2f} {b*1e3:.2f} г/с {s}" for a, b, s in v[:10]))
    OUT["n25_extrema"] = res


def drop25():
    c = "K20_N2p5"
    t1, m1, _, _ = br.integ(c, 128)
    z = np.load(TEMPA)
    tt, mt = z[f"{c}__t"], z[f"{c}__m_in"]
    res = []
    for lev in (0.080, 0.075, 0.070, 0.065, 0.060, 0.055, 0.052):
        def first(t, m):
            k = np.flatnonzero((m[:-1] >= lev) & (m[1:] < lev) & (t[:-1] > 1000))
            return float(np.interp(lev, [m[k[0] + 1], m[k[0]]], [t[k[0] + 1], t[k[0]]])) if len(k) else None
        a, b = first(t1, m1), first(tt, mt)
        res.append(dict(level=lev, t_model=a, t_tempa=b))
        print(f"  N2,5: расход {lev*1e3:.0f} г/с — численное {a}, ТЕМПА-СК {b}, сдвиг {None if a is None or b is None else round(b - a, 1)} с")
    OUT["drop25"] = res


if __name__ == "__main__":
    windows()
    predev()
    cycles()
    n25()
    drop25()
    json.dump(OUT, open(br.HERE/"ch3_tables.json", "w"), ensure_ascii=False, indent=1)
