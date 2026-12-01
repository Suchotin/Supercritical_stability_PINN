"""Строки таблиц LaTeX для документа «Глава 3 по РБ-166-20» из rb_tables.json (07.10.2026; рабочий сценарий).
Печатает фрагменты таблиц; они вставлены в parts/chapter3-rb166.tex. Запуск:
/Users/suchotin/pinn/.venv/bin/python -B rb_latex.py > tables_latex.txt
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = json.load(open(HERE/"rb_tables.json"))
R = json.load(open(HERE/"rb_results.json"))
CASES = ["K20_N0p5", "K20_N1p0", "K20_N1p5", "K20_N2p0", "K20_N2p5", "K10_N1p5", "K05_N1p5", "K02_N1p5"]
OSC = CASES[:-1]
KN = {"K20_N0p5": ("20", "0,5"), "K20_N1p0": ("20", "1,0"), "K20_N1p5": ("20", "1,5"), "K20_N2p0": ("20", "2,0"),
      "K20_N2p5": ("20", "2,5"), "K10_N1p5": ("10", "1,5"), "K05_N1p5": (r"\hphantom{0}5", "1,5"),
      "K02_N1p5": (r"\hphantom{0}2", "1,5")}


def f(x, nd=2, sign=False, math=True):
    if x is None:
        return "---"
    if sign and abs(x) < 0.5*10**(-nd):
        sign = False                     # нуль после округления — без знака
        x = 0.0
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    s = s.replace("-", "−").replace(".", ",")
    if math and (s.startswith("−") or s.startswith("+")):
        s = s.replace("−", "-")
        s = "$" + s.replace(",", "{,}") + "$"
    return s


def pexp(g):
    """Порядок: наблюдаемый (если принят) или 1 со знаком сноски."""
    if g is None:
        return "---"
    if g["observed"]:
        return f(g["p_obs"], 2)
    return r"1$^{*}$"


print("% ---- таблица GCI")
G = T["gci"]
for c in CASES:
    k, n = KN[c]
    g = G[c]
    m = g["mean"]
    cells = [k, n, f(m["S"], 5), f(m["p_obs"], 2), f(100*m["u_rel"], 3)]
    for key, nd in (("on_t", 1), ("on_n", 3), ("period", 2)):
        x = g[key]
        if x is None:
            cells += ["---", "---", "---"] if key != "on_t" else ["---", "---"]
            continue
        if key == "on_t":
            cells += [f(x["S"], 1), f(x["u"], 1)]
        else:
            cells += [f(x["S"], nd), pexp(x), f(x["u"], 3 if key == "on_n" else 3)]
    print(" & ".join(cells) + r" \\" + "\n        \\hline")

print("% ---- ТЕМПА-СК по режимам")
TT = T["tempa"]["rows"]
for c in CASES:
    k, n = KN[c]
    r = TT[c]
    cells = [k, n, f(r["mean_dev"], 2, True), f(r["rms"], 2)]
    if c in OSC:
        cells += [f(r["on_t_num"], 1), f(r["on_t_T"], 1), f(r["d_on_t"], 1, True), f(r["u_on_t"], 1),
                  f(r["on_n_num"], 3), f(r["on_n_T"], 3), f(r["E_on_n"], 1, True), f(r["u_on_n"], 1),
                  f(r["P_num"], 2), f(r["P_T"], 2), f(r["E_P"], 1, True), f(r["u_P"], 1)]
    else:
        cells += [r"\multicolumn{12}{c|}{колебаний нет в обоих расчётах до 3590~с}"]
    print(" & ".join(cells) + r" \\" + "\n        \\hline")


def agg_row(name, a, unit_nd=2, sign=True):
    return (f"{name} & {a['n']} & {f(a['E_mean'], unit_nd, True)} & {f(a['u_mean'], unit_nd)} & {f(a['u_E'], unit_nd)} & "
            f"{f(a['u_u'], unit_nd)} & {f(a['U'], unit_nd)} & {f(a['lo'], unit_nd, True)}; {f(a['hi'], unit_nd, True)}")


print("% ---- ТЕМПА-СК обобщение")
A = T["tempa"]["agg"]
for name, key, nd in (("Средний расход до колебаний, \\%", "mean", 2),
                      ("То же без $K_{\\mathrm{out}}=10$, \\%", "mean_noK10", 2),
                      ("$N_{\\mathrm{TPC}}(t_{\\mathrm{on}})$, \\%", "on_n", 1),
                      ("$t_{\\mathrm{on}}$, с", "on_t", 1),
                      ("Период $P$, \\%", "period", 1),
                      ("То же при $N_{\\mathrm{SPC}}\\le1{,}5$, \\%", "period_le15", 1)):
    print(agg_row(name, A[key], nd) + r" \\" + "\n        \\hline")

print("% ---- PINN до колебаний (δ и u в единицах 10^-3 %)")
PR = T["pinn_ramp"]["rows"]
BOTH = T["pinn_ramp"]["agg"]["both"]


def m3(x, nd, sign=False):
    """Величина в % -> в единицах 10^-3 %; меньше половины младшего разряда -> «<…»."""
    v = 1e3*x
    if abs(v) < 0.5*10**(-nd):
        return "$<0{,}%s1$" % ("0"*(nd - 1)) if not sign else f(0.0, nd)
    return f(v, nd, sign)


for c in CASES:
    k, n = KN[c]
    r = PR[c]
    cells = [k, n, f"20--{r['T_end']:.0f}", m3(r["mean"], 3, True), m3(r["absmean"], 3), m3(r["rms"], 3),
             m3(r["maxabs"], 3 if 1e3*r["maxabs"] < 1 else 1), f(r["t_maxabs"], 0), f(1e3*r["u_mean_rel"], 0),
             f(100*r["share_band"], 0)]
    print(" & ".join(cells) + r" \\" + "\n        \\hline")

print("% ---- PINN возникновение колебаний")
for c in CASES:
    k, n = KN[c]
    r = PR[c]
    if c in BOTH:
        cells = [k, n, f(r["on_t"], 1), f(r["on_t_num"], 1), f(r["d_on_t"], 1, True), f(r["on_n"], 3), f(r["on_n_num"], 3),
                 f(r["E_on_n"], 1, True), f(r["P"], 2), f(r["P_num"], 2), f(r["E_P"], 1, True)]
    elif r["on_t_num"]:
        cells = [k, n, r"\multicolumn{9}{c|}{в нейросетевом решении колебаний нет до %.0f~с; в численном "
                 r"$t_{\mathrm{on}}=%s$~с}" % (r["t_end_traj"], f(r["on_t_num"], 1, math=False).replace(",", "{,}"))]
    elif r["t_end_traj"] >= 3590 - 0.5:
        cells = [k, n, r"\multicolumn{9}{c|}{колебаний нет в обоих решениях до 3590~с}"]
    else:
        cells = [k, n, r"\multicolumn{9}{c|}{колебаний нет: в нейросетевом решении до %.0f~с, в численном до 3590~с}"
                 % r["t_end_traj"]]
    print(" & ".join(cells) + r" \\" + "\n        \\hline")
for c in BOTH:
    g = T["gci"][c]
    print(f"%   u_числ {c}: N_TPC {100*g['on_n']['u']/g['on_n']['S']:.2f} %, t_on {g['on_t']['u']:.1f} с, "
          f"P {100*g['period']['u']/g['period']['S']:.2f} %")

print("% ---- PINN обобщение (увеличение мощности)")
A = T["pinn_ramp"]["agg"]
for name, key, nd, scale in (("Среднее $\\delta$, $10^{-3}$~\\%", "flow_mean", 3, 1e3),
                             ("Среднеквадратическое значение $\\delta$, $10^{-3}$~\\%", "flow_rms", 2, 1e3),
                             ("$N_{\\mathrm{TPC}}(t_{\\mathrm{on}})$, \\%", "on_n", 1, 1.0), ("$t_{\\mathrm{on}}$, с", "on_t", 0, 1.0),
                             ("Период $P$, \\%", "period", 1, 1.0)):
    a = A[key]
    print(f"{name} & {a['n']} & {f(scale*a['E_mean'], nd, True)} & {f(scale*a['u_E'], nd)} & {f(scale*a['lo'], nd, True)}; "
          f"{f(scale*a['hi'], nd, True)} & {f(scale*a['E_min'], nd, True)}; {f(scale*a['E_max'], nd, True)}" + r" \\" + "\n        \\hline")

print("% ---- постоянная мощность")
FX = T["fixed"]["rows"]
ORDER = ["K20_N0p5_1869", "K20_N0p5_2410", "K20_N1p0_1084", "K20_N1p0_1581", "K20_N1p5_708", "K20_N1p5_1113",
         "K20_N2p0_1500", "K20_N2p0_1760", "K20_N2p5_1364", "K20_N2p5_1427", "K10_N1p5_476", "K10_N1p5_1019",
         "K05_N1p5_648", "K05_N1p5_1345", "K02_N1p5_3259"]
TT_ = {"1869": "1869,1", "2410": "2410,5", "1084": "1084,5", "1581": "1581,2", "708": r"\hphantom{0}708,8", "1113": "1113,3",
       "1500": "1500,0", "1760": "1760,0", "1364": "1364,6", "1427": "1427,8", "476": r"\hphantom{0}476,7", "1019": "1019,5",
       "648": r"\hphantom{0}648,2", "1345": "1345,6", "3259": "3259,4"}
for key in ORDER:
    c = key.rsplit("_", 1)[0]
    tag = key.rsplit("_", 1)[1]
    k, n = KN[c]
    r = FX[key]
    cells = [k, n, TT_[tag], "рост" if r["grow"] else "затух."]
    if "P128" in r:
        cells += [f(r["P128"], 3), f(r.get("uP"), 3), f(r["DR128"], 3), f(r.get("uDR"), 3)]
    else:
        cells += [r"\multicolumn{4}{c|}{не определяются}"]
    if "E_P" in r:
        cells += [f(r["P_pinn"], 3), f(r["DR_pinn"], 3), f(r["E_P"], 2, True), f(r["E_DR"], 2, True)]
    else:
        cells += [r"\multicolumn{4}{c|}{не определяются}"]
    cells += [f(r["eps_int"], 4)]
    print(" & ".join(cells) + r" \\" + "\n        \\hline")

print("% ---- постоянная мощность обобщение")
A = T["fixed"]["agg"]
for name, key in (("Период нарастающих колебаний, \\%", "grow_P"), ("$\\mathrm{DR}$ нарастающих колебаний, \\%", "grow_DR"),
                  ("Период затухающих колебаний, \\%", "dec_P"), ("$\\mathrm{DR}$ затухающих колебаний, \\%", "dec_DR")):
    a = A[key]
    print(f"{name} & {a['n']} & {f(a['E_mean'], 3, True)} & {f(a['u_E'], 3)} & {f(a['lo'], 3, True)}; {f(a['hi'], 3, True)} & "
          f"{f(a['E_min'], 3, True)}; {f(a['E_max'], 3, True)}" + r" \\" + "\n        \\hline")
print("% способ:", A["method_P"], A["method_DR"], A["nrmse_grow"], A["nrmse_dec"])
print("% малый импульс:", T["fixed"]["small"]["num"].get("P"), T["fixed"]["small"]["num"].get("DR"),
      T["fixed"]["small"]["pinn"].get("P"), T["fixed"]["small"]["pinn"].get("DR"), T["fixed"]["small"]["eps_int"],
      T["fixed"]["small"]["amp_num"], T["fixed"]["small"]["amp_pinn"])
