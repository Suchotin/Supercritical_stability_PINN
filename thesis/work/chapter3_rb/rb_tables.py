"""Сводные числа и обобщение по совокупности режимов (РБ-166-20, (16)–(21)) для документа «Глава 3 по РБ-166-20»
(07.10.2026; рабочий сценарий). Читает rb_results.json (rb_analysis.py), пишет rb_tables.json и печатает строки
таблиц. Запуск: /Users/suchotin/pinn/.venv/bin/python -B rb_tables.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rb_lib as rb  # noqa: E402

R = json.load(open(HERE/"rb_results.json"))
CASES = ["K20_N0p5", "K20_N1p0", "K20_N1p5", "K20_N2p0", "K20_N2p5", "K10_N1p5", "K05_N1p5", "K02_N1p5"]
OSC = CASES[:-1]
OUT: dict = {}


def num(c, key):
    return R["grids"][c]["values"]["128"][key]


def u(c, key):
    g = R["grids"][c]["gci"][key]
    return g["u_num"] if g else None


def show(title, agg, unit):
    print(f"  {title}: n={agg['n']}, Ē={agg['E_mean']:+.3f}{unit}, ū={agg['u_mean']:.3f}, u_E={agg['u_E']:.3f}, "
          f"u_u={agg['u_u']:.3f}, U={agg['U']:.3f} -> ({agg['lo']:+.3f}; {agg['hi']:+.3f}){unit}; "
          f"min {agg['E_min']:+.3f}, max {agg['E_max']:+.3f}")


# ------------------------------------------------------------ 1. численная неопределённость (GCI)
print("1. GCI численного решения (128 объёмов):")
g1 = {}
for c in CASES:
    G = R["grids"][c]["gci"]
    row = {}
    for key in ("mean", "on_t", "on_n", "period"):
        g = G[key]
        if g is None:
            row[key] = None
            continue
        row[key] = dict(S=g["S"], p_obs=g["p_obs"], p=g["p"], observed=g["p_used_observed"], monotone=g["monotone"],
                        gci=g["gci"], u=g["u_num"], u_rel=g["u_rel"], S256=g["S_mid"], S512=g["S_fine"])
    g1[c] = row
    m = row["mean"]
    print(f"  {c}: ⟨ṁ⟩={m['S']:.6f} p={m['p_obs']:.2f} GCI={100*m['gci']/m['S']:.4f} % u={100*m['u_rel']:.4f} % | " + " | ".join(
        (f"{k}={row[k]['S']:.4g} (256: {row[k]['S256']:.4g}, 512: {row[k]['S512']:.4g}) p_obs="
         f"{'—' if row[k]['p_obs'] is None else round(row[k]['p_obs'], 2)}{'' if row[k]['observed'] else '→1'} "
         f"{'м' if row[k]['monotone'] else 'о'} u={row[k]['u']:.3g}") if row[k] else f"{k}=—"
        for k in ("on_t", "on_n", "period")))
OUT["gci"] = g1

# ------------------------------------------------------------ 2. ТЕМПА-СК (численное решение на 61 объёме)
print("2. Численное решение (61 объём) относительно расчётов по программе ТЕМПА-СК:")
T = R["tempa"]


def g61(c, key):
    g = R["grids"][c]["gci61"][key]
    return g


t2 = {}
E_m, u_m = [], []
E_n, u_n = [], []
E_p, u_p = [], []
E_t, u_t = [], []
for c in CASES:
    x = T[c]
    gm = g61(c, "mean")
    row = dict(mean_dev=x["mean_dev"], rms=x["rms"], absmean=x["absmean"], min=x["min"], max=x["max"],
               t_end=x["t_end"], u_mean_rel=100*gm["u_rel"])
    E_m.append(x["mean_dev"])
    u_m.append(100*gm["u_rel"])
    if c in OSC:
        tc = x["tempa"]
        nv = x["num"]
        gt, gn, gp = g61(c, "on_t"), g61(c, "on_n"), g61(c, "period")
        row.update(on_t_num=nv["on_t"], on_t_T=tc["on_t"], d_on_t=nv["on_t"] - tc["on_t"], u_on_t=gt["u_num"],
                   on_n_num=nv["on_n"], on_n_T=tc["on_n"], E_on_n=100*(nv["on_n"]/tc["on_n"] - 1),
                   u_on_n=100*gn["u_num"]/tc["on_n"],
                   P_num=nv["period"], P_T=tc["period"], E_P=100*(nv["period"]/tc["period"] - 1),
                   u_P=100*gp["u_num"]/tc["period"])
        E_n.append(row["E_on_n"]); u_n.append(row["u_on_n"])
        E_p.append(row["E_P"]); u_p.append(row["u_P"])
        E_t.append(row["d_on_t"]); u_t.append(row["u_on_t"])
    t2[c] = row
    print(f"  {c}: ⟨ṁ⟩ {row['mean_dev']:+.2f} % (ср.кв. {row['rms']:.2f}, u {row['u_mean_rel']:.3f}) | " + (
        f"t_on {row['on_t_num']:.1f}/{row['on_t_T']:.1f} Δ={row['d_on_t']:+.1f} с (u {row['u_on_t']:.1f}) | N_TPC "
        f"{row['on_n_num']:.3f}/{row['on_n_T']:.3f} E={row['E_on_n']:+.2f} % (u {row['u_on_n']:.2f}) | P {row['P_num']:.2f}/"
        f"{row['P_T']:.2f} E={row['E_P']:+.1f} % (u {row['u_P']:.2f})" if c in OSC else "колебаний нет"))
noK10 = [i for i, c in enumerate(CASES) if c != "K10_N1p5"]
a2 = dict(mean=rb.aggregate(E_m, u_m), mean_noK10=rb.aggregate([E_m[i] for i in noK10], [u_m[i] for i in noK10]),
          on_n=rb.aggregate(E_n, u_n), period=rb.aggregate(E_p, u_p), on_t=rb.aggregate(E_t, u_t),
          period_le15=rb.aggregate([e for e, c in zip(E_p, OSC) if c not in ("K20_N2p0", "K20_N2p5")],
                                   [x for x, c in zip(u_p, OSC) if c not in ("K20_N2p0", "K20_N2p5")]),
          period_no25=rb.aggregate([e for e, c in zip(E_p, OSC) if c != "K20_N2p5"],
                                   [x for x, c in zip(u_p, OSC) if c != "K20_N2p5"]))
for k, v in a2.items():
    show(k, v, " с" if k == "on_t" else " %")
OUT["tempa"] = dict(rows=t2, agg=a2, grid=61)

# выбор основной сетки: наибольшая по режимам стандартная неопределённость на сетках 61, 128, 256, 512
print("Выбор сетки: наибольшая u_числ по режимам:")
choice = {}
for n, key in ((61, "gci61"), (128, "gci"), (256, "gci256"), (512, "gci512")):
    um = max(100*R["grids"][c][key]["mean"]["u_rel"] for c in CASES)
    un = [100*R["grids"][c][key]["on_n"]["u_num"]/R["grids"][c][key]["on_n"]["S"] for c in OSC]
    ut = [R["grids"][c][key]["on_t"]["u_num"] for c in OSC]
    upp = [100*R["grids"][c][key]["period"]["u_num"]/R["grids"][c][key]["period"]["S"] for c in OSC]
    choice[n] = dict(u_mean_max=um, u_on_n_max=max(un), u_on_n_med=float(np.median(un)), u_on_t_max=max(ut),
                     u_on_t_med=float(np.median(ut)), u_P_max=max(upp))
    print(f"  N={n}: ⟨ṁ⟩ ≤ {um:.3f} %, N_TPC(t_on) ≤ {max(un):.2f} % (медиана {np.median(un):.2f}), t_on ≤ {max(ut):.1f} с "
          f"(медиана {np.median(ut):.1f}), P ≤ {max(upp):.2f} %")
OUT["grid_choice"] = choice

# ------------------------------------------------------------ 3. нейросетевое решение на увеличении мощности
print("3. Нейросетевое решение относительно численного (увеличение мощности):")
P = R["pinn_ramp"]
BOTH = [c for c in CASES if P[c]["on_t"] and num(c, "on_t")]     # колебания возникли в обоих решениях
t3 = {}
F_mean, F_rms, F_max, F_abs = [], [], [], []
E_n, E_t, E_p = [], [], []
for c in CASES:
    x = P[c]
    row = dict(T_end=x["T_end"], mean=x["mean"], rms=x["rms"], maxabs=x["maxabs"], t_maxabs=x["t_maxabs"],
               absmean=x["absmean"], share_band=x["share_band"], u_mean_rel=100*g1[c]["mean"]["u_rel"],
               t_end_traj=x["t_end_traj"], status=x["status"], u_t_max=x["u_t_max"], both=c in BOTH,
               on_t_num=num(c, "on_t"), on_n_num=num(c, "on_n"), P_num=num(c, "period"))
    F_mean.append(x["mean"]); F_rms.append(x["rms"]); F_max.append(x["maxabs"]); F_abs.append(x["absmean"])
    if c in BOTH:
        row.update(on_t=x["on_t"], on_t_num=num(c, "on_t"), d_on_t=x["on_t"] - num(c, "on_t"),
                   on_n=x["on_n"], on_n_num=num(c, "on_n"), E_on_n=100*(x["on_n"]/num(c, "on_n") - 1),
                   P=x["period"], P_num=num(c, "period"), E_P=100*(x["period"]/num(c, "period") - 1))
        E_n.append(row["E_on_n"]); E_t.append(row["d_on_t"]); E_p.append(row["E_P"])
    t3[c] = row
    print(f"  {c}: 20–{row['T_end']:.0f} с δ ср. {row['mean']:+.5f} ср.кв. {row['rms']:.5f} |δ| {row['absmean']:.5f} max {row['maxabs']:.4f} % "
          f"(u ⟨ṁ⟩ {row['u_mean_rel']:.3f} %, в полосе {100*row['share_band']:.0f} %) | " + (
        f"t_on {row['on_t']:.2f}/{row['on_t_num']:.2f} Δ={row['d_on_t']:+.2f} с | N_TPC {row['on_n']:.4f}/{row['on_n_num']:.4f} "
        f"E={row['E_on_n']:+.2f} % | P {row['P']:.3f}/{row['P_num']:.3f} E={row['E_P']:+.2f} %" if c in BOTH else
        f"колебаний нет до {x['t_end_traj']:.1f} с (численное: {num(c, 'on_t')})"))
zero = lambda v: [0.0]*len(v)
a3 = dict(flow_mean=rb.aggregate(F_mean, zero(F_mean)), flow_rms=rb.aggregate(F_rms, zero(F_rms)),
          flow_absmean=rb.aggregate(F_abs, zero(F_abs)), flow_max=rb.aggregate(F_max, zero(F_max)),
          on_n=rb.aggregate(E_n, zero(E_n)), on_t=rb.aggregate(E_t, zero(E_t)), period=rb.aggregate(E_p, zero(E_p)),
          both=BOTH)
for k, v in a3.items():
    if k != "both":
        show(k, v, " с" if k.startswith("on_t") else " %")
OUT["pinn_ramp"] = dict(rows=t3, agg=a3)

# ------------------------------------------------------------ 4. постоянная мощность
print("4. Постоянная мощность (полуволны расхода):")
Fx = R["fixed"]
t4 = {}
Eg_P, Eg_D, Ed_P, Ed_D = [], [], [], []
Eg_r, Ed_r = [], []
meth_P, meth_D = [], []
for key, x in Fx.items():
    a, b, e = x["num_same"], x["pinn"], x["eig"]
    n128 = x["128"]
    row = dict(grow=x["grow"], N_TPC=x["N_TPC"], P_eig=e["P"], DR_eig=e["DR"], nrmse=x["nrmse"], t_cmp=x["t_cmp"],
               dm_max=x["dm_max"], eps_int=x["eps_int"], status=x["status"], t_pinn_end=x["t_pinn_end"],
               t_full=x["t_full"], amp_full=x["amp_full"], eps_int_full=x["eps_int_full"])
    if n128.get("ok"):
        row.update(P128=n128["P"], DR128=n128["DR"], meth_P=100*(n128["P"]/e["P"] - 1), meth_DR=100*(n128["DR"]/e["DR"] - 1))
        meth_P.append(row["meth_P"]); meth_D.append(row["meth_DR"])
    gP, gD = x["gci"]["P"], x["gci"]["DR"]
    if gP:
        row.update(uP=gP["u_num"], uDR=gD["u_num"], uP_rel=100*gP["u_rel"], uDR_rel=100*gD["u_rel"])
    if a.get("ok") and b.get("ok"):
        row.update(P_num=a["P"], P_pinn=b["P"], DR_num=a["DR"], DR_pinn=b["DR"], E_P=100*(b["P"]/a["P"] - 1),
                   E_DR=100*(b["DR"]/a["DR"] - 1))
        (Eg_P if x["grow"] else Ed_P).append(row["E_P"])
        (Eg_D if x["grow"] else Ed_D).append(row["E_DR"])
    (Eg_r if x["grow"] else Ed_r).append(x["eps_int"])
    t4[key] = row
    print(f"  {key} {'рост' if x['grow'] else 'зат.'}: собств. P={e['P']:.3f} DR={e['DR']:.3f} | Ч128 " + (
        f"P={row['P128']:.3f} ({row['meth_P']:+.1f} %) DR={row['DR128']:.3f} ({row['meth_DR']:+.1f} %)" if "P128" in row else "не опр.") +
        (f" u_P={row['uP_rel']:.2f} % u_DR={row['uDR_rel']:.1f} %" if "uP" in row else "") + " | " + (
        f"общий 2–{row['t_cmp']:.0f} с: Ч P={row['P_num']:.3f} DR={row['DR_num']:.3f}; Н P={row['P_pinn']:.3f} DR={row['DR_pinn']:.3f}; "
        f"E_P={row['E_P']:+.2f} % E_DR={row['E_DR']:+.1f} %" if "E_P" in row else "сравнение не опр.") + f" | ε_инт {row['eps_int']:.3f} (НСКО {row['nrmse']:.3f})")
a4 = dict(grow_P=rb.aggregate(Eg_P, zero(Eg_P)), grow_DR=rb.aggregate(Eg_D, zero(Eg_D)),
          dec_P=rb.aggregate(Ed_P, zero(Ed_P)), dec_DR=rb.aggregate(Ed_D, zero(Ed_D)),
          method_P=dict(min=min(meth_P), max=max(meth_P), absmax=max(abs(v) for v in meth_P)),
          method_DR=dict(min=min(meth_D), max=max(meth_D), absmax=max(abs(v) for v in meth_D)),
          nrmse_grow=dict(min=min(Eg_r), max=max(Eg_r), mean=float(np.mean(Eg_r))),
          nrmse_dec=dict(min=min(Ed_r), max=max(Ed_r), mean=float(np.mean(Ed_r))))
for k in ("grow_P", "grow_DR", "dec_P", "dec_DR"):
    show(k, a4[k], " %")
print("  способ оценки (Ч128 относительно собств.): P", a4["method_P"], "DR", a4["method_DR"])
print("  ε_инт: рост", a4["nrmse_grow"], "затух.", a4["nrmse_dec"])
print("  до конца нейросетевого решения:", {k: (r["status"], round(r["t_pinn_end"], 2), round(100*r["amp_full"], 1),
                                             round(r["eps_int_full"], 4)) for k, r in t4.items()})
OUT["fixed"] = dict(rows=t4, agg=a4, small=R["fixed_small"])
(HERE/"rb_tables.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=float))
print("ok")
