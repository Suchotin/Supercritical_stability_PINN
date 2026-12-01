"""Числа для главы 3 (редакция 06.10.2026, только единые прогоны; внутренний отчёт, не текст ВКР).

  A) обучение по режимам: окна, попытки, отказы, окна после случайного старта, наибольший функционал принятых
     окон (контрольные и проверочные моменты), непрерывность на стыках, длины окон, время оптимизации;
  B) развитые колебания при увеличении мощности: по экстремумам расхода на входе — период и инкремент каждого цикла
     (амплитуда — половина размаха соседних экстремумов, инкремент — ln отношения последовательных амплитуд,
     делённый на период) в сравнении с собственными значениями модели в тот же момент; то же для решения модели;
  C) K20, N_SPC = 2,5: экстремумы нейросетевого решения и решения модели на общем участке колебаний;
  D) расход через необогреваемый канал (t = 0) и средний расход до колебаний: модель относительно ТЕМПА-СК.
Результат — печать и ch3_numbers.json. Запуск: /Users/suchotin/pinn/.venv/bin/python -B ch3_numbers.py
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
OUT = {}


def pinn(case):
    d = br.DATA/"pinn_ramp"/case/SUB[case]
    tr = np.load(d/"trace.npz")["trace"]
    t, i = np.unique(np.round(tr[:, 0] + 2.0, 9), return_index=True)
    return t, tr[i, 1], json.load(open(d/"diagnostics.json"))


def eig(case):
    e = json.load(open(br.DATA/"eigs"/f"FK_{case}.json"))
    sc = e["scan"]
    return e, np.array([s["t"] for s in sc]), np.array([s["sigma"] for s in sc]), np.array([s["period"] for s in sc])


def extrema(t, y, t0, t1):
    """Чередующиеся экстремумы y на [t0, t1] (сначала по знаку производной, затем слияние повторов)."""
    k = (t >= t0) & (t <= t1)
    t, y = t[k], y[k]
    dy = np.diff(y)
    idx = np.flatnonzero(np.sign(dy[1:]) != np.sign(dy[:-1])) + 1
    ext = []
    for j in idx:
        kind = 1 if y[j] > y[j - 1] else -1
        if ext and ext[-1][2] == kind:
            if (kind == 1 and y[j] > ext[-1][1]) or (kind == -1 and y[j] < ext[-1][1]):
                ext[-1] = (t[j], y[j], kind)
            continue
        ext.append((t[j], y[j], kind))
    return ext


def cycles(t, y, t0, t1, period):
    """Циклы колебания: тренд — скользящее среднее за период, экстремумы отклонения от тренда; амплитуда цикла —
    половина размаха «максимум → следующий минимум», отнесённая к тренду; инкремент — ln отношения амплитуд
    соседних циклов, делённый на интервал между их максимумами."""
    k = (t >= t0 - period) & (t <= t1)
    t, y = t[k], y[k]
    dt = np.median(np.diff(t))
    n = max(3, int(round(period/dt)))
    trend = np.convolve(y, np.ones(n)/n, mode="same")
    ok = (t >= t0) & (t <= t[-1] - period/2)
    ext = extrema(t[ok], (y - trend)[ok], t0, t1)
    clean = []
    for e in ext:
        if clean and e[0] - clean[-1][0] < 0.3*period:
            clean.pop()
            continue
        clean.append(e)
    tr = np.interp([e[0] for e in clean], t, trend) if clean else []
    cyc = []
    for i in range(len(clean) - 1):
        if clean[i][2] == 1 and clean[i + 1][2] == -1:
            cyc.append((clean[i][0], 0.5*(clean[i][1] - clean[i + 1][1])/tr[i]))
    rows = []
    for (ta, aa), (tb, ab) in zip(cyc[:-1], cyc[1:]):
        if aa > 0 and ab > 0:
            rows.append(dict(t=0.5*(ta + tb), period=tb - ta, amp=aa, amp_next=ab, sigma=np.log(ab/aa)/(tb - ta)))
    return rows


def part_a():
    print("A) обучение: режим | окон | попыток | отказов, % | после случайного старта, % окон | max функционал принятых "
          "(контроль, проверка) | max непрерывность | окна: min, доля ≤ 1 с по времени | время, ч")
    res = {}
    for c in CASES:
        _, _, dg = pinn(c)
        acc = [x for x in dg if x.get("accepted")]
        rnd = sum(1 for x in acc if x.get("start") == "random")
        lc = max(float(x["loss"]) for x in acc)
        la = max(float((x.get("fresh_audit") or {}).get("loss") or 0) for x in acc)
        cont = max(float(x.get("continuity_max") or 0) for x in acc)
        L = np.array([x["t1"] - x["t0"] for x in acc])
        hours = sum(float(x.get("seconds") or 0) for x in dg)/3600
        res[c] = dict(windows=len(acc), attempts=len(dg), rejected=100*(len(dg) - len(acc))/len(dg), random=100*rnd/len(acc),
                      max_loss=lc, max_audit=la, continuity=cont, min_window=float(L.min()),
                      share_le1=float(L[L <= 1 + 1e-9].sum()/L.sum()), hours=hours, t_end=float(acc[-1]["t1"] + 2))
        r = res[c]
        print(f"  {br.NAME[c]} | {r['windows']} | {r['attempts']} | {r['rejected']:.1f} | {r['random']:.1f} | "
              f"{r['max_loss']:.2e}, {r['max_audit']:.2e} | {r['continuity']:.1e} | {r['min_window']:.4f}, {r['share_le1']:.2f} | "
              f"{r['hours']:.1f}")
    OUT["training"] = res


def part_b():
    print("B) развитые колебания: режим | решение | циклы (t, P, P_собств, A %, σ̂, σ_собств)")
    res = {}
    for c in ["K20_N1p0", "K20_N1p5", "K20_N2p0", "K20_N2p5", "K10_N1p5", "K05_N1p5"]:
        e, ts, sg, P = eig(c)
        tp, mp, _ = pinn(c)
        ti, mi, _, _ = br.integ(c, 128)
        X = br.series_from(c, tp, mp, mp, c)
        on_p = br.describe(c, X)["onset"]["t"]
        on_m = e["integrator_onset"]["t"]
        out = {}
        for name, t, m, t0, t1 in (("PINN", tp, mp, on_p - 20, tp[-1]), ("модель", ti, mi, on_m - 20, ti[-1])):
            rows = cycles(t, m, t0, t1, float(np.interp(t0 + 20, ts, P)))
            for r in rows:
                r["P_eig"] = float(np.interp(r["t"], ts, P))
                r["sigma_eig"] = float(np.interp(r["t"], ts, sg))
            out[name] = rows
            line = "; ".join(f"{r['t']:.0f}: {r['period']:.2f}/{r['P_eig']:.2f} с, A {100*r['amp']:.2f} %, "
                             f"σ̂ {r['sigma']:+.3f}/{r['sigma_eig']:+.3f}" for r in rows[:8])
            print(f"  {br.NAME[c]} | {name} | {line}")
        res[c] = dict(onset_pinn=on_p, onset_model=on_m, **out)
    OUT["cycles"] = res


def part_c():
    c = "K20_N2p5"
    tp, mp, _ = pinn(c)
    ti, mi, _, _ = br.integ(c, 128)
    ep = [x for x in extrema(tp, mp, 1415, tp[-1]) if True]
    em = [x for x in extrema(ti, mi, 1415, ti[-1]) if True]
    print("C) N2,5, экстремумы на общем участке: PINN (t, ṁ, тип) | модель")
    for a in ep:
        print(f"  PINN {a[0]:.2f} {a[1]:.5f} {'max' if a[2] > 0 else 'min'}")
    for a in em:
        if a[0] < 1455:
            print(f"  модель {a[0]:.2f} {a[1]:.5f} {'max' if a[2] > 0 else 'min'}")
    OUT["n25_extrema"] = dict(pinn=[list(map(float, a)) for a in ep], model=[list(map(float, a)) for a in em if a[0] < 1455])


def part_d():
    z = np.load(TEMPA)
    print("D) модель относительно ТЕМПА-СК: режим | расход через необогреваемый канал (t ≤ 2 с), % | средний до колебаний, %")
    prot = json.load(open(THESIS/"work/chapter3/verification/integrator/data/fk_flow_protocol.json"))
    res = {}
    for c in CASES:
        ti, mi, _, _ = br.integ(c, 128)
        tt, mt = z[f"{c}__t"], z[f"{c}__m_in"]
        cold_t, cold_m = float(np.interp(1.0, tt, mt)), float(np.interp(1.0, ti, mi))
        res[c] = dict(cold_tempa=cold_t, cold_model=cold_m, cold_rel=100*(cold_m/cold_t - 1), **prot[c])
        print(f"  {br.NAME[c]} | {res[c]['cold_rel']:+.2f} | {prot[c]['rel_of_means']:+.2f} (ср.кв. {prot[c]['rms']:.2f}) "
              f"на {prot[c]['t_from']:.0f}–{prot[c]['t_to']:.0f} с")
    OUT["tempa"] = res


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
    part_d()
    json.dump(OUT, open(br.HERE/"ch3_numbers.json", "w"), ensure_ascii=False, indent=1, default=float)
