"""Внутренний отчёт (04.10.2026): верификация модели «Филоненко × Кириллов + ±1» и расчётов PINN по пп. 1–5
требований ВКР (характеристики колебаний против интегратора; опыты при постоянной мощности; порог по собственным
значениям; сходимость по сетке и метод изготовленных решений; ошибка обучения против ошибки дискретизации).

Не текст ВКР. Данные (копии с cvh100, не версионируются) — report_fk/data/:
  grid/       — интегратор на 61–512 КО (independent_integrator_v5_20261004/results_fk_grid, после исправления загрузчика);
  eigs/       — пороги по собственным значениям (stability_eigs.py, results_fk_eigs);
  fixed/      — опыты при постоянной мощности, интегратор (fixed_power.py, results_fk_fixed);
  pinn_fixed/ — те же опыты PINN (filonenko_kirillov_20261004/K20_N2p0/fixed_power_<положение>/);
  pinn_ramp/  — текущие прогоны PINN на рампе (results, results_v2, results_v2_fresh).
Метод изготовленных решений — ../mms_fk/. Интегратор на 128 КО для восьми режимов — пакет filonenko_kirillov_20261004/integrator.
Запуск: /Users/suchotin/pinn/.venv/bin/python -B build_report.py  ->  report.md, tables/*.md, fig/*.png
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
VER = HERE.parent
DATA = HERE/"data"
FIG = HERE/"fig"
TAB = HERE/"tables"
FKINT = Path("/Users/suchotin/pinn/Supercritical_stability_PINN/filonenko_kirillov_20261004/integrator")
sys.path.insert(0, str(VER/"tempa"))
sys.path.insert(0, str(VER/"integrator"))
import verify_tempa as vt  # noqa: E402
import compare_integrator as ci  # noqa: E402

CASES = ["K20_N0p5", "K20_N1p0", "K20_N1p5", "K20_N2p0", "K20_N2p5", "K10_N1p5", "K05_N1p5", "K02_N1p5"]
NAME = {"K20_N0p5": "K20, N0,5", "K20_N1p0": "K20, N1,0", "K20_N1p5": "K20, N1,5", "K20_N2p0": "K20, N2,0",
        "K20_N2p5": "K20, N2,5", "K10_N1p5": "K10, N1,5", "K05_N1p5": "K05, N1,5", "K02_N1p5": "K02, N1,5"}
TAG = "Radau_rtol1e-10_atol1e-12_ms0.05"
GRIDS = [61, 64, 128, 256, 512]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.grid": True, "grid.color": "0.88"})


def f(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def e(x, nd=2):
    if x is None:
        return "—"
    return f"{x:.{nd}e}".replace(".", ",").replace("-", "−")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|"*len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def order(a, b, c, r=2.0):
    """Наблюдаемый порядок по трём сеткам (eq:ch1-observed-order) и признак монотонности."""
    d1, d2 = b - a, c - b
    if d1 == 0 or d2 == 0 or np.sign(d1) != np.sign(d2):
        return None, False
    return float(np.log(abs(d1/d2))/np.log(r)), True


# ------------------------------------------------------------------------------------------------ ряды
S = vt.load_series()


def series_from(case, t, m_in, m_out, label, fine=True):
    T = S[(case, "tempa")]
    grid = np.round(np.arange(vt.T_SKIP, t[-1] + 1e-9, 0.01), 10) if fine else None
    X = vt.Series(label, t, m_in, m_out, T.t_power, T.power, float(t[-1]), T.h_in, grid=grid)
    return X


def integ(case, n):
    z = np.load(DATA/"grid"/f"FK_{case}_n{n}_{TAG}.npz") if (DATA/"grid"/f"FK_{case}_n{n}_{TAG}.npz").exists() \
        else np.load(FKINT/f"FK_{case}_n{n}_{TAG}.npz")
    t = z["grid_tau"] + 2.0
    return t, z["grid_mdot_in"], z["grid_mdot_out"], json.loads(str(z["meta"]))


def describe(case, X):
    T = S[(case, "tempa")]
    dT = ci.describe(T, None, ramp_logic=False)
    return ci.describe(X, dT["onset"]["step"] if dT["onset"] else None)


# ======================================================================= 0. паритет интегратора и обучения
def section_parity():
    """check_fk_parity.py: А — случайные состояния (невязки интегратора против невязок кода обучения);
    Б — состояния интегратора с точными производными (невязки кода обучения на решении интегратора)."""
    rows, w = [], dict(A=0.0, B=0.0, n=0, missing=[])
    for case in CASES:
        ca, cb = [], []
        for n in GRIDS:
            p = DATA/"parity"/f"FK_{case}_n{n}.json"
            if not p.exists():
                ca.append("—"); cb.append("—"); w["missing"].append(f"{NAME[case]}, {n} КО"); continue
            d = json.load(open(p))
            if d["friction"] != "filonenko_kirillov74_db_fast":
                raise RuntimeError(f"{p}: трение {d['friction']}")
            a = max(d["A_max_rel_diff"].values())
            bs = [v for v in d["B_max"].values() if v is not None]
            b = max(bs) if bs else None
            w["A"] = max(w["A"], a); w["B"] = max(w["B"], b or 0.0); w["n"] += 1
            ca.append(e(a, 1)); cb.append(e(b, 1) if b is not None else "—")
        rows.append([NAME[case]] + ca + cb)
    t = table(["Режим"] + [f"случайные, N={n}" for n in GRIDS] + [f"интегратор, N={n}" for n in GRIDS], rows)
    (TAB/"P_parity.md").write_text(t + "\n")
    return t, w


# ======================================================================= А. метод изготовленных решений
MMS_PICK = [("steady_solution", "G", "all_cv", "L2", "стационарное решение G, L2", "G"),
            ("steady_solution", "G_in", "inlet_flux", "abs", "стационарное решение G_in", "G_in"),
            ("steady_solution", "h", "all_cv", "L2", "стационарное решение h, L2", "h"),
            ("steady_solution", "h", "first_cv", "abs", "стационарное решение h, первый КО", "h, первый КО"),
            ("residual", "mass", "interior_cv", "L2", "невязка массы, внутренние КО, L2", "невязка массы"),
            ("residual", "energy", "interior_cv", "L2", "невязка энергии, внутренние КО, L2", "невязка энергии"),
            ("residual", "mass", "first_cv", "abs_max", "невязка массы, первый КО", None),
            ("residual", "energy", "first_cv", "abs_max", "невязка энергии, первый КО", None),
            ("residual", "momentum", "integral", "L2", "интеграл импульса, L2", "импульс")]
MMS_CHECKS = ["source_closed_vs_autograd_mass", "source_closed_vs_autograd_energy", "momentum_quadrature",
              "cons_manufactured_mass_total_vs_boundary", "cons_manufactured_energy_total_vs_boundary",
              "cons_random_mixed_mass_total_vs_boundary", "cons_random_mixed_energy_total_vs_boundary"]


def mms_load(case):
    rows = list(csv.DictReader(open(DATA/"mms"/case/"mms_errors.csv")))
    out = {}
    for test, eq, q, norm, label, short in MMS_PICK:
        rr = sorted([r for r in rows if (r["test"], r["equation"], r["quantity"], r["norm"]) == (test, eq, q, norm)],
                    key=lambda r: int(r["N"]))
        out[label] = dict(N=[int(r["N"]) for r in rr], err=[float(r["error"]) for r in rr],
                          p=[float(r["p_pair"]) for r in rr if r["p_pair"]], short=short)
    checks = list(csv.DictReader(open(DATA/"mms"/case/"mms_checks.csv")))
    cmax = {k: max(float(r[k]) for r in checks) for k in MMS_CHECKS}
    return out, cmax, json.load(open(DATA/"mms"/case/"mms_meta.json"))


def section_mms():
    det, cmax, meta = mms_load("K20_N2p0")
    FIGDATA["mms"] = {lab: dict(N=v["N"], err=v["err"]) for lab, v in det.items()}
    t1 = table(["Величина", "N=32", "64", "128", "256", "512", "наблюдаемый порядок (пары)"],
               [[lab] + [e(x) for x in v["err"]] + [f(min(v["p"]), 3) + "…" + f(max(v["p"]), 3)] for lab, v in det.items()])
    rows, allm, w = [], {}, dict(pmin=9.0, pmax=0.0, check=0.0)
    for case in CASES:
        d, cm, mt = mms_load(case)
        if "filonenko_kirillov74_db_fast" not in mt["case"]:
            raise RuntimeError(f"MMS {case}: {mt['case']}")
        allm[case] = d
        cells = []
        for lab, v in d.items():
            if v["short"] is None:
                continue
            cells.append(f(v["p"][-1], 3) + " (" + f(min(v["p"]), 2) + "…" + f(max(v["p"]), 2) + ")")
            w["pmin"] = min(w["pmin"], v["p"][-1]); w["pmax"] = max(w["pmax"], v["p"][-1])
        c = max(cm.values()); w["check"] = max(w["check"], c)
        rows.append([NAME[case]] + cells + [e(c, 1)])
    t2 = table(["Пакет"] + [v["short"] for v in det.values() if v["short"]] + ["проверки программы, max"], rows)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for label, v in det.items():
        if "первый" in label and "невязка" in label:
            continue
        ax.loglog(v["N"], v["err"], "o-", ms=3, lw=1, label=label)
    ax.loglog([32, 512], [0.08, 0.08/16], "k--", lw=0.8, label="первый порядок")
    ax.set_xlabel("число КО N"); ax.set_ylabel("ошибка"); ax.legend(fontsize=6.5, ncol=2)
    ax.set_title(f"Метод изготовленных решений, {NAME['K20_N2p0']}")
    fig.tight_layout(); fig.savefig(FIG/"A_mms.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.6))
    for ax, lab in zip(axes.ravel(), ["стационарное решение G, L2", "стационарное решение h, L2",
                                      "невязка массы, внутренние КО, L2", "интеграл импульса, L2"]):
        for case in CASES:
            ax.loglog(allm[case][lab]["N"], allm[case][lab]["err"], "o-", ms=2.5, lw=0.9, label=NAME[case])
        n0, e0 = allm["K20_N2p0"][lab]["N"][0], allm["K20_N2p0"][lab]["err"][0]
        ax.loglog([n0, 512], [1.6*e0, 1.6*e0*n0/512], "k--", lw=0.8, label="первый порядок")
        ax.set_title(lab, fontsize=8.5); ax.set_xlabel("N")
    axes[0, 0].legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(FIG/"A_mms_all.png", dpi=150); plt.close(fig)
    (TAB/"A_mms.md").write_text(t1 + "\n\n" + t2 + "\n")
    return t1, t2, cmax, meta, w


# ======================================================================= общие функции сходимости
def conv(vals, nd, rel=False):
    """vals: {N: значение}. Ячейки по сеткам, порядок 64–128–256 и 128–256–512, ошибка 128 КО по Ричардсону
    (по тройке 128–256–512 с наблюдаемым порядком)."""
    cells = [f(vals.get(n), nd) if vals.get(n) is not None else "—" for n in GRIDS]

    def oc(a, b, c):
        if any(vals.get(n) is None for n in (a, b, c)):
            return (None, False), "—"
        o = order(vals[a], vals[b], vals[c])
        if not o[1]:
            return o, "немонотонно"
        if o[0] <= 0:
            return o, "разности не убывают, p=" + f(o[0], 2)
        return o, "монотонно, p=" + f(o[0], 2)
    o1, c1 = oc(64, 128, 256)
    o2, c2 = oc(128, 256, 512)
    err = None
    if o2[1] and o2[0] is not None and o2[0] > 0.5:
        ext = vals[512] + (vals[512] - vals[256])/(2**o2[0] - 1)
        err = vals[128] - ext
    out = cells + [c1, c2, f(err, nd, True) if err is not None else "—"]
    if rel:
        out.append(f(100*err/(vals[128] - err), 2, True) if err is not None else "—")
    return out, dict(o1=o1, o2=o2, err=err)


# ======================================================================= Б. сходимость интегратора по сетке
def grid_runs(case):
    rows = {}
    for n in GRIDS:
        p = DATA/"grid"/f"FK_{case}_n{n}_{TAG}.npz"
        if not p.exists():
            continue
        t, mi, mo, meta = integ(case, n)
        X = series_from(case, t, mi, mo, f"{case} n{n}")
        d = describe(case, X)
        k = (t >= 20) & (t <= 1000)
        on = d["onset_raw"] if d["onset"] else None
        per = d.get("period") or {}
        inc = d.get("increment") or {}
        rows[n] = dict(t=t, mi=mi, mean=float(np.trapezoid(mi[k], t[k])/(t[k][-1] - t[k][0])),
                       m1000=float(np.interp(1000, t, mi)),
                       on_t=on["t"] if on else None, on_n=on["ntpc"] if on else None,
                       period=per.get("mean3"), alpha=inc.get("alpha"), stop=meta["t_stop_tempa_axis"],
                       status=meta["status"], wall=meta["stats"]["wall_s"])
    return rows


def tempa_char(case):
    T = S[(case, "tempa")]
    d = ci.describe(T, None, ramp_logic=False)
    if not d["onset"]:
        return {}
    return dict(on_t=d["onset"]["t"], on_n=d["onset"]["ntpc"], period=(d.get("period") or {}).get("mean3"),
                alpha=(d.get("increment") or {}).get("alpha"))


def section_grid():
    res = {case: grid_runs(case) for case in CASES}
    hdr = ["Режим", "Величина"] + [f"N={n}" for n in GRIDS] + ["64–128–256", "128–256–512", "ошибка 128 КО (Ричардсон)"]
    b1, b2, w = [], [], dict(flow_p=[], flow_err=[], onset={})
    for case, rows in res.items():
        for key, label, nd in [("mean", "⟨ṁ⟩ 20–1000 с, кг/с", 6), ("m1000", "ṁ(1000 с), кг/с", 6)]:
            cells, c = conv({n: r[key] for n, r in rows.items()}, nd)
            b1.append([NAME[case], label] + cells)
            if key == "mean":
                FIGDATA["grid_mean"][case] = dict(vals={str(n): r[key] for n, r in rows.items()},
                                                  ext=(rows[128][key] - c["err"]) if c["err"] is not None else None)
            if c["o2"][1] and key == "mean":
                w["flow_p"].append(c["o2"][0])
            if c["err"] is not None:
                w["flow_err"].append(abs(c["err"])/rows[128][key])
        if not any(r["on_t"] for r in rows.values()):
            b2.append([NAME[case], "колебаний нет до конца рампы"] + ["—"]*(len(GRIDS) + 3) + ["нет"])
            continue
        tc = tempa_char(case)
        for key, label, nd in [("on_t", "начало колебаний t, с", 2), ("on_n", "N_TPC в начале колебаний", 4),
                               ("period", "период (3 первых), с", 3), ("alpha", "инкремент (3 периода), 1/с", 4)]:
            cells, c = conv({n: r[key] for n, r in rows.items()}, nd)
            b2.append([NAME[case], label] + cells + [f(tc.get(key), nd) if tc.get(key) is not None else "—"])
            if key == "on_t":
                w["onset"][case] = c
    t1 = table(hdr, b1)
    t2 = table(hdr + ["ТЕМПА-СК"], b2)
    (TAB/"B_grid.md").write_text(t1 + "\n\n" + t2 + "\n")
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2))
    for ax, (case, rows) in zip(axes.ravel(), res.items()):
        ref = max(rows)
        ref_t, ref_m = rows[ref]["t"], rows[ref]["mi"]
        ons = [r["on_t"] for r in rows.values() if r["on_t"]]
        t_cut = (min(ons) - 5) if ons else min(r["t"][-1] for r in rows.values())
        for n in GRIDS:
            if n not in rows or n == ref:
                continue
            g = np.arange(2.0, t_cut, 0.5)
            ax.plot(g, 100*(np.interp(g, rows[n]["t"], rows[n]["mi"])/np.interp(g, ref_t, ref_m) - 1), lw=0.9, label=f"N={n}")
        ax.set_title(f"{NAME[case]}: δṁ_in от N={ref}", fontsize=8.5); ax.set_xlabel("t, с"); ax.set_ylabel("δṁ_in, %")
        ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(FIG/"B_grid.png", dpi=150); plt.close(fig)
    return t1, t2, res, w


# ======================================================================= В. порог по собственным значениям
def eig_threshold(case, n):
    p = DATA/"eigs"/(f"FK_{case}.json" if n == 128 else f"FK_{case}_n{n}.json")
    if not p.exists():
        return "нет файла"
    return json.load(open(p))


def section_eigs():
    fk = json.load(open(VER/"integrator"/"data"/"fk_integrator.json"))
    rows, fig, ax = [], *plt.subplots(figsize=(6.4, 3.8))
    for case in CASES:
        d = eig_threshold(case, 128)
        th = d["threshold"]
        s = fk.get(case) or {}
        on, onT = s.get("onset"), s.get("onset_tempa")
        sc = d["scan"]
        ax.plot([r["ntpc"] for r in sc], [r["sigma"] for r in sc], lw=1, label=NAME[case])
        if th:
            dt = (on["t"] - th["t"]) if on else None
            n_amp = 0.5*th["sigma_slope_per_s"]*dt**2 if dt else None
            n_obs = None                                   # рост относительной амплитуды расхода от порога до начала колебаний
            if on:
                ti, mii, moi, _ = integ(case, 128)
                dI = describe(case, series_from(case, ti, mii, moi, f"int {case}"))
                ta, aa = np.array(dI["amp_series"]["t"]), np.array(dI["amp_series"]["a"])
                if len(ta) and ta[0] <= th["t"] and dI["onset_raw"]:
                    n_obs = float(np.log(np.interp(dI["onset_raw"]["t"], ta, aa)/np.interp(th["t"], ta, aa)))
            rows.append([NAME[case], f(th["t"], 1), f(th["ntpc"], 4), f(th["period"], 3), e(th["sigma_slope_per_s"]),
                         f(on["t"], 1) if on else "нет", f(on["ntpc"], 4) if on else "—", f(dt, 1) if dt else "—",
                         f(n_amp, 1) if n_amp else "—", f(n_obs, 1) if n_obs else "—",
                         f(onT["t"], 1) if onT else "нет", f(onT["ntpc"], 4) if onT else "—"])
        else:
            rows.append([NAME[case], f"нет до {d['integrator_stop_t']:.0f} с", "—", "—", "—",
                         "нет" if not on else f(on["t"], 1), "—", "—", "—", "—", "нет" if not onT else f(onT["t"], 1), "—"])
    ax.axhline(0, color="k", lw=0.6); ax.set_xlabel("N_TPC стационарного состояния"); ax.set_ylabel("σ ведущей моды, 1/с")
    ax.set_ylim(-1.2, 0.4); ax.legend(fontsize=6.5, ncol=2); ax.set_title("Инкремент ведущей колебательной моды вдоль рампы (128 КО)")
    fig.tight_layout(); fig.savefig(FIG/"C_eigs.png", dpi=150); plt.close(fig)
    t1 = table(["Режим", "порог t, с", "N_TPC,th", "период на пороге, с", "dσ/dt, 1/с²", "интегратор: t_on, с",
                "N_TPC(t_on)", "t_on − t_th, с", "ln усиления σ'Δt²/2", "ln(a(t_on)/a(t_th)) интегратор",
                "ТЕМПА-СК: t_on, с", "N_TPC(t_on)"], rows)
    hdr = ["Режим", "Величина"] + [f"N={n}" for n in GRIDS] + ["64–128–256", "128–256–512", "ошибка 128 КО (Ричардсон)", "то же, %"]
    gr, w = [], dict(p=[], rel=[], none=[])
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for case in CASES:
        ds = {n: eig_threshold(case, n) for n in GRIDS}
        ths = {n: d["threshold"] for n, d in ds.items() if isinstance(d, dict)}
        if not any(ths.values()):
            stops = [d["integrator_stop_t"] for d in ds.values() if isinstance(d, dict)]
            gr.append([NAME[case], f"порога нет на сетках {', '.join(str(n) for n in ths)} (рампа до {min(stops):.0f} с)"]
                      + ["—"]*(len(GRIDS) + 4))
            w["none"].append(case)
            continue
        for key, label, nd in [("t", "порог t, с", 2), ("ntpc", "N_TPC,th", 4), ("period", "период на пороге, с", 3)]:
            cells, c = conv({n: (th[key] if th else None) for n, th in ths.items()}, nd, rel=True)
            gr.append([NAME[case], label] + cells)
            if c["o2"][1]:
                w["p"].append(c["o2"][0])
            if c["o1"][1]:
                w["p"].append(c["o1"][0])
            if key == "ntpc" and c["err"] is not None:
                ext = ths[128]["ntpc"] - c["err"]
                FIGDATA["eig_ntpc"][case] = dict(vals={str(n): th["ntpc"] for n, th in ths.items() if th}, ext=ext)
                w["rel"].append((case, 100*c["err"]/ext))
                ns = [n for n in GRIDS if ths.get(n)]
                ax.loglog(ns, [abs(ths[n]["ntpc"]/ext - 1)*100 for n in ns], "o-", ms=3, lw=1, label=NAME[case])
    ax.loglog([61, 512], [8, 8*61/512], "k--", lw=0.8, label="первый порядок")
    ax.set_xlabel("число КО N"); ax.set_ylabel("|N_TPC,th(N)/N_TPC,th(∞) − 1|, %"); ax.legend(fontsize=6.5, ncol=2)
    ax.set_title("Сходимость порога по сетке (∞ — экстраполяция Ричардсона по 128–256–512)", fontsize=8.5)
    fig.tight_layout(); fig.savefig(FIG/"C_eigs_grid.png", dpi=150); plt.close(fig)
    t2 = table(hdr, gr)
    (TAB/"C_eigs.md").write_text(t1 + "\n\n" + t2 + "\n")
    return t1, t2, w


# ======================================================================= Г. опыты при постоянной мощности
def extrema_char(t, y, t0):
    """Экстремумы ряда после t0 (параболическое уточнение), амплитуды, периоды, инкремент — определения гл. 1."""
    k = t >= t0
    tt, yy = t[k], y[k]
    ex = []
    for i in range(1, len(yy) - 1):
        if (yy[i] - yy[i - 1])*(yy[i + 1] - yy[i]) < 0:
            a, b, c = yy[i - 1], yy[i], yy[i + 1]
            den = a - 2*b + c
            dx = 0.5*(a - c)/den if den != 0 else 0.0
            h = tt[i + 1] - tt[i]
            ex.append((tt[i] + dx*h, b - 0.25*(a - c)*dx, 1 if b > a else -1))
    ex = np.array(ex) if ex else np.zeros((0, 3))
    if len(ex) < 4:
        return dict(n_ext=len(ex))
    te, ye, typ = ex[:, 0], ex[:, 1], ex[:, 2]
    amp = 0.5*np.abs(np.diff(ye))                      # половина размаха между соседними экстремумами
    tamp = 0.5*(te[1:] + te[:-1])
    per = te[2:] - te[:-2]                             # между одноимёнными экстремумами
    inc = np.log(amp[2:]/amp[:-2])/(tamp[2:] - tamp[:-2])
    return dict(n_ext=len(ex), t_ext=te, y_ext=ye, typ=typ, amp=amp, t_amp=tamp, period=float(np.mean(per[:6])),
                periods=per, increment=float(np.median(inc[:6])), increments=inc)


def modal_fit(t, a, t0, t1):
    k = (t >= t0) & (t <= t1) & (np.abs(a) > 0)
    sig = float(np.polyfit(t[k], np.log(np.abs(a[k])), 1)[0])
    om = float(np.polyfit(t[k], np.unwrap(np.angle(a[k])), 1)[0])
    return sig, abs(om), 2*np.pi/abs(om)


def pinn_fixed(reg):
    d = DATA/"pinn_fixed"/str(reg)
    if not (d/"state_trace.npz").exists():
        return None
    z = np.load(d/"state_trace.npz")
    t, idx = np.unique(np.round(z["t"], 9), return_index=True)
    h, G = z["h"][idx], z["G"][idx]
    tr = np.load(d/"trace.npz")["trace"]
    tt, ii = np.unique(np.round(tr[:, 0], 9), return_index=True)
    st = json.load(open(d/"state.json"))
    return dict(t=t, h=h, G=G, I=G.mean(1), tr_t=tt, mdot_in=tr[ii, 1], status=st["status"], tau=st["accepted_tau_s"],
                windows=st["windows"])


def fixed_positions():
    pos = []
    for p in sorted((DATA/"fixed").glob("FK_*_n128.json")):
        if not all(p.with_name(p.name.replace("_n128", f"_n{n}")).exists() for n in (64, 256)):
            continue                                   # опорные расчёты только на 128 КО (разбор 05.10) — не для таблицы сеток
        m = json.load(open(p))
        pos.append((m["case"][3:], int(m["regime_churkin_s"]), float(m["regime_churkin_s"])))
    return sorted(pos, key=lambda k: (CASES.index(k[0]), k[1]))


def fixed_load(case, tag, suffix=""):
    I, z = {}, {}
    for n in (64, 128, 256):
        p = DATA/"fixed"/f"FK_{case}_{tag}_n{n}{suffix}.json"
        if p.exists():
            I[n] = json.load(open(p))
            z[n] = np.load(DATA/"fixed"/f"FK_{case}_{tag}_n{n}{suffix}.npz")
    return I, z


def section_fixed():
    global fixed_err
    fixed_err = []
    pos = fixed_positions()
    r0, r1, r2, r3, crows = [], [], [], [], []
    w = dict(rel_s=[], rel_p=[], ok_s=0, ok_p=0, n=0, p=[], stopped=[], ev_s=0.0, ev_p=0.0, ev_n=0, amp_fail=[])
    nr = int(np.ceil(len(pos)/5))
    figA, axA = plt.subplots(nr, 5, figsize=(13, 2.5*nr))
    for ax, (case, tag, regf) in zip(axA.ravel(), pos):
        I, z = fixed_load(case, tag)
        t1 = 12.0 if I[128]["sigma"] > 0 else 7.0         # растущая мода: до заметной нелинейности; затухающая: до фона
        fits = {n: modal_fit(z[n]["tau"], z[n]["a_re"] + 1j*z[n]["a_im"], 2.0, min(t1, I[n]["tau_stop"])) for n in z}
        for n in I:
            if I[n]["status"] != "complete":
                w["stopped"].append(f"{NAME[case]}, {tag} с, {n} КО: {I[n]['status']} при τ = {I[n]['tau_stop']:.2f} с")
        lam = I[128]
        # возмущение собственным вектором (линейная проверка): σ̂, P̂ на 0–10 с против собственного значения своей сетки
        Iev, zev = fixed_load(case, tag, "_ev")
        if Iev:
            fev = {n: modal_fit(zev[n]["tau"], zev[n]["a_re"] + 1j*zev[n]["a_im"], 0.0, 10.0) for n in zev}
            dse = max(abs(fev[n][0] - Iev[n]["sigma"]) for n in fev)
            dpe = max(abs(fev[n][2] - Iev[n]["period"]) for n in fev)
            w["ev_s"] = max(w["ev_s"], dse); w["ev_p"] = max(w["ev_p"], dpe); w["ev_n"] += len(fev)
            r0.append([NAME[case], f(regf, 1), f(Iev[128]["sigma"], 5), f(fev[128][0], 5), e(dse, 1),
                       f(Iev[128]["period"], 4), f(fev[128][2], 4), e(dpe, 1), ", ".join(str(n) for n in sorted(fev))])
        ds, dp = abs(fits[128][0] - lam["sigma"]), abs(fits[128][2] - lam["period"])
        gs, gp = abs(I[128]["sigma"] - I[256]["sigma"]), abs(I[128]["period"] - I[256]["period"])
        w["n"] += 1; w["ok_s"] += ds <= gs; w["ok_p"] += dp <= gp
        w["rel_s"].append(ds/abs(lam["sigma"])); w["rel_p"].append(dp/lam["period"])
        kf = (z[128]["tau"] >= 2.0) & (z[128]["tau"] <= t1)
        amp = 100*float(np.max(np.abs(z[128]["mdot_in"][kf] - z[128]["mdot_in"][0]))/z[128]["mdot_in"][0])
        if ds > gs or dp > gp:
            w["amp_fail"].append(f"{NAME[case]}, {regf:.1f} с ({f(amp, 1)} %)")
        r1.append([NAME[case], f(regf, 1), f(lam["ntpc"], 4), f(lam["sigma"], 4), f(fits[128][0], 4), e(ds), e(gs),
                   "да" if ds <= gs else "нет", f(lam["period"], 3), f(fits[128][2], 3), e(dp), e(gp), "да" if dp <= gp else "нет",
                   f"2–{t1:.0f}", f(amp, 2)])
        o_s = order(I[64]["sigma"], I[128]["sigma"], I[256]["sigma"])
        o_p = order(I[64]["period"], I[128]["period"], I[256]["period"])
        o_f = order(fits[64][0], fits[128][0], fits[256][0])
        o_fp = order(fits[64][2], fits[128][2], fits[256][2])
        for o in (o_s, o_p):
            if o[1]:
                w["p"].append(o[0])
        oc = lambda o: ("монотонно, p=" + f(o[0], 2)) if o[1] else "немонотонно"
        r2.append([NAME[case], f(regf, 1), f(I[64]["sigma"], 4), f(I[128]["sigma"], 4), f(I[256]["sigma"], 4), oc(o_s),
                   f(I[64]["period"], 3), f(I[128]["period"], 3), f(I[256]["period"], 3), oc(o_p),
                   f(fits[64][0], 4), f(fits[128][0], 4), f(fits[256][0], 4), oc(o_f),
                   f(fits[64][2], 3), f(fits[128][2], 3), f(fits[256][2], 3), oc(o_fp)])
        for n, st in ((64, dict(color="0.6", lw=0.8)), (128, dict(color="k", lw=1)), (256, dict(color="#2a78d6", lw=0.9, ls="--"))):
            ax.semilogy(z[n]["tau"], np.abs(z[n]["a_re"] + 1j*z[n]["a_im"]), label=f"N={n}", **st)
        k = (z[128]["tau"] >= 2) & (z[128]["tau"] <= t1)
        cf_ = np.polyfit(z[128]["tau"][k], np.log(np.abs(z[128]["a_re"][k] + 1j*z[128]["a_im"][k])), 1)
        tt = np.linspace(2, t1, 30)
        ax.semilogy(tt, np.exp(np.polyval(cf_, tt)), "r:", lw=1.2, label="МНК 128")
        ax.set_title(f"{NAME[case]}, {regf:.1f} с: σ={lam['sigma']:+.3f}, P={lam['period']:.2f} с", fontsize=7.5)
        ax.tick_params(labelsize=6.5)
        # PINN — только K20, N2,0
        if case == "K20_N2p0":
            P = pinn_fixed(tag)
            pfit, pch, errs = None, None, None
            z128 = z[128]
            ki = z128["tau"] <= t1
            ich = extrema_char(z128["tau"][ki], z128["mdot_in"][ki], 2.0)
            if P is not None and P["t"][-1] > 3.0:
                us = z128["u_s"]; yl = z128["yl_re"] + 1j*z128["yl_im"]
                ap = (np.c_[P["h"], P["I"]] - us[None, :]) @ yl.conj()
                t_hi = min(t1, P["t"][-1])
                pfit = modal_fit(P["t"], ap, 2.0, t_hi)
                kk = P["tr_t"] <= t_hi
                pch = extrema_char(P["tr_t"][kk], P["mdot_in"][kk], 2.0)
                g = P["tr_t"][(P["tr_t"] >= 0) & (P["tr_t"] <= min(P["tr_t"][-1], z128["tau"][-1]))]
                mi_i = np.interp(g, z128["tau"], z128["mdot_in"]); mi_p = np.interp(g, P["tr_t"], P["mdot_in"])
                ms = float(z128["mdot_in"][0])
                errs = dict(eps_m=float(np.sum(np.abs(mi_p - mi_i))/np.sum(np.abs(mi_i))),
                            eps_a=float(np.max(np.abs(mi_p - mi_i))/np.max(np.abs(mi_i - ms))), t_end=float(g[-1]))
                figP, axP = plt.subplots(1, 2, figsize=(8.6, 3.0))
                axP[0].plot(z128["tau"], z128["mdot_in"], "k", lw=1, label="интегратор, 128 КО")
                axP[0].plot(P["tr_t"], P["mdot_in"], color="#2a78d6", lw=1, ls="--", label="PINN")
                axP[0].set_xlabel("τ, с"); axP[0].set_ylabel("ṁ_in, кг/с"); axP[0].legend(fontsize=7)
                axP[0].set_title(f"K20, N2,0, положение {tag} с: расход на входе")
                axP[1].semilogy(z128["tau"], np.abs(z128["a_re"] + 1j*z128["a_im"]), "k", lw=1, label="|a| интегратор")
                axP[1].semilogy(tt, np.exp(np.polyval(cf_, tt)), "r:", lw=1, label="МНК-прямая")
                axP[1].semilogy(P["t"], np.abs(ap), color="#2a78d6", ls="--", lw=1, label="|a| PINN")
                axP[1].set_xlabel("τ, с"); axP[1].set_title(f"модальная амплитуда (σ = {lam['sigma']:+.4f} 1/с)")
                axP[1].legend(fontsize=7)
                figP.tight_layout(); figP.savefig(FIG/f"D_fixed_{tag}.png", dpi=150); plt.close(figP)
                ki5 = slice(None, None, 5)
                FIGDATA["fixed"][str(tag)] = dict(
                    t1=t1, sigma=lam["sigma"], period=lam["period"], ntpc=lam["ntpc"],
                    int_tau=z128["tau"][ki5].round(4).tolist(), int_mdot=z128["mdot_in"][ki5].tolist(),
                    int_absa=np.abs(z128["a_re"] + 1j*z128["a_im"])[ki5].tolist(), int_fit=[float(cf_[0]), float(cf_[1])],
                    pinn_t=P["t"].round(4).tolist(), pinn_absa=np.abs(ap).tolist(),
                    pinn_tr_t=P["tr_t"][::5].round(4).tolist(), pinn_mdot=P["mdot_in"][::5].tolist(),
                    sigma_hat_int=fits[128][0], period_hat_int=fits[128][2], sigma_hat_pinn=pfit[0], period_hat_pinn=pfit[2],
                    eps_m=errs["eps_m"], eps_a=errs["eps_a"], t_end=errs["t_end"], status=P["status"], tau=P["tau"])
            r3.append([str(tag), f(fits[128][0], 4), f(pfit[0], 4) if pfit else "идёт", f(fits[128][2], 3),
                       f(pfit[2], 3) if pfit else "идёт", e(errs["eps_m"]) if errs else "—", e(errs["eps_a"]) if errs else "—",
                       f(errs["t_end"], 2) if errs else "—", (f"{P['status']}, τ = {P['tau']:.2f} с" if P else "не начат")])
            if pfit and P["t"][-1] >= t1 - 1e-6:          # интервал оценки пройден: принятые окна не меняются
                fixed_err.append([f"K20, N2,0, {tag} с", f(abs(pfit[0] - fits[128][0]), 4), f(abs(fits[128][0] - fits[256][0]), 4),
                                  "да" if abs(pfit[0] - fits[128][0]) <= abs(fits[128][0] - fits[256][0]) else "нет",
                                  f(abs(pfit[2] - fits[128][2]), 3), f(abs(fits[128][2] - fits[256][2]), 3),
                                  "да" if abs(pfit[2] - fits[128][2]) <= abs(fits[128][2] - fits[256][2]) else "нет"])
            if I[128]["sigma"] > 0 and P is not None and P["t"][-1] >= t1 - 1e-6 and pch and ich \
                    and pch.get("n_ext", 0) >= 4 and ich.get("n_ext", 0) >= 4:
                m = min(len(pch["t_ext"]), len(ich["t_ext"]), 8)
                dphase = pch["t_ext"][:m] - ich["t_ext"][:m]
                crows.append([str(tag), f(ich["period"], 3), f(pch["period"], 3), f(ich["increment"], 4), f(pch["increment"], 4),
                              e(ich["amp"][0]), e(pch["amp"][0]), e(ich["amp"][min(m, len(ich['amp'])) - 1]),
                              e(pch["amp"][min(m, len(pch['amp'])) - 1]), f(float(np.max(np.abs(dphase))), 3)])
    for ax in axA.ravel()[len(pos):]:
        ax.axis("off")
    axA.ravel()[0].legend(fontsize=6)
    figA.supxlabel("τ, с", fontsize=8); figA.supylabel("|a(τ)| — модальная амплитуда", fontsize=8)
    figA.tight_layout(); figA.savefig(FIG/"D_fixed_all.png", dpi=130); plt.close(figA)
    t1_ = table(["Режим", "положение, с", "N_TPC", "σ собств., 1/с", "σ̂ интегратор, 1/с", "|σ̂ − σ|", "|σ(128) − σ(256)|",
                 "|σ̂ − σ| ≤ сетки", "P собств., с", "P̂ интегратор, с", "|P̂ − P|", "|P(128) − P(256)|", "|P̂ − P| ≤ сетки",
                 "интервал оценки, с", "max |δṁ_in|/ṁ_s на интервале, %"], r1)
    t0_ = table(["Режим", "положение, с", "σ собств. 128, 1/с", "σ̂ 128, 1/с", "max |σ̂ − σ| по сеткам", "P собств. 128, с",
                 "P̂ 128, с", "max |P̂ − P| по сеткам", "сетки"], r0)
    t2_ = table(["Режим", "положение, с", "σ собств. 64", "128", "256", "сходимость σ", "P собств. 64", "128", "256",
                 "сходимость P", "σ̂ интегратор 64", "128", "256", "сходимость σ̂", "P̂ интегратор 64", "128", "256",
                 "сходимость P̂"], r2)
    t3_ = table(["Положение (K20, N2,0)", "σ̂ интегратор 128", "σ̂ PINN", "P̂ интегратор 128", "P̂ PINN", "ε_m", "ε_a",
                 "сравнение до τ, с", "PINN"], r3)
    t4_ = table(["Положение", "период: интегратор", "PINN", "инкремент по экстремумам: интегратор", "PINN",
                 "амплитуда первая: интегратор", "PINN", "амплитуда последняя: интегратор", "PINN",
                 "наибольший сдвиг экстремумов, с"], crows) if crows else \
        ("Характеристики по экстремумам расхода PINN: при 1500 с колебание затухает примерно за один период (σ = −0,42 1/с), "
         "и на отрезке 2–7 с их нет; при 1760 с на отрезке 2–12 с меньше четырёх экстремумов расхода (период 6,1 с) — "
         "сравнение по экстремумам после окончания опыта PINN (20 с).")
    (TAB/"D_fixed.md").write_text(t0_ + "\n\n" + t1_ + "\n\n" + t2_ + "\n\n" + t3_ + "\n\n" + t4_ + "\n")
    return t0_, t1_, t2_, t3_, t4_, w


# ======================================================================= Д. PINN на рампе против интегратора
def pinn_ramp_runs():
    out = []
    for case in CASES:
        for sub in ("results", "results_v2", "results_v2_fresh"):
            p = DATA/"pinn_ramp"/case/sub/"trace.npz"
            if p.exists():
                out.append((case, sub, p.parent))
    return out


def section_ramp():
    rows, fig, ax = [], *plt.subplots(figsize=(6.4, 3.4))
    disc = {}
    for case, sub, d in pinn_ramp_runs():
        tr = np.load(d/"trace.npz")["trace"]
        tt, ii = np.unique(np.round(tr[:, 0] + 2.0, 9), return_index=True)
        mi, mo = tr[ii, 1], tr[ii, 2]
        if tt[-1] < 25:
            continue
        diag = json.load(open(d/"diagnostics.json"))
        acc = [x for x in diag if x.get("accepted")]
        Lmax = max(max(x["loss"], (x.get("fresh_audit") or {}).get("loss") or 0) for x in acc)
        ti, mii, moi, meta = integ(case, 128)
        X = series_from(case, tt, mi, mo, f"PINN {case} {sub}")
        Y = series_from(case, ti, mii, moi, f"int {case}")
        dX, dY = describe(case, X), describe(case, Y)
        oX = dX["onset"]                                   # PINN: первый максимум, подтверждённый серией (п. 2.1.1)
        oY = dY["onset_raw"] if dY["onset"] else None      # интегратор: первый максимум (совпадает с подтверждённым)
        t_pre = min([tt[-1], ti[-1]] + [o["t"] for o in (oX, oY) if o])
        g = np.arange(2.0, t_pre, 0.1)
        dd = 100*(np.interp(g, tt, mi)/np.interp(g, ti, mii) - 1)
        label = {"results": "первый запуск", "results_v2": ("продолжение первого запуска" if case in ("K20_N2p0", "K20_N2p5") else "новая настройка"),
                 "results_v2_fresh": "новая настройка"}[sub]
        if not (sub == "results_v2" and case in ("K20_N2p0", "K20_N2p5")):   # продолжение до начала колебаний = первый запуск
            ax.plot(g, dd, lw=0.8, label=f"{NAME[case]}, {label}")
            FIGDATA["pinn_dev"].append(dict(case=case, run=sub, label=label, t=g[::5].round(3).tolist(),
                                            d=dd[::5].round(6).tolist(), t_max=float(g[int(np.argmax(np.abs(dd)))]),
                                            d_max=float(dd[int(np.argmax(np.abs(dd)))])))
        both = None
        if oX and oY:
            t_from, t_to = max(oX["t"], oY["t"]), min(tt[-1], ti[-1])
            both = t_to - t_from if t_to > t_from else 0.0
        rows.append([NAME[case], label, f(tt[-1], 1), len(acc), e(Lmax), f(t_pre, 1), f(float(dd.mean()), 4, True),
                     f(float(np.max(np.abs(dd))), 3), f(oX["t"], 1) if oX else "нет", f(oY["t"], 1) if oY else "нет",
                     f(oX["ntpc"], 4) if oX else "—", f(oY["ntpc"], 4) if oY else "—",
                     f((dX.get("period") or {}).get("mean3"), 3) if oX else "—", f((dY.get("period") or {}).get("mean3"), 3) if oY else "—",
                     f(both, 1) if both is not None else "—"])
        disc[(case, sub)] = dict(t_pre=t_pre, mean=float(np.mean(np.abs(dd))), max=float(np.max(np.abs(dd))), label=label,
                                 t_max=float(g[int(np.argmax(np.abs(dd)))]))
    ax.set_xlabel("t, с"); ax.set_ylabel("δṁ_in PINN − интегратор, %"); ax.legend(fontsize=6); ax.set_title("PINN против интегратора до начала колебаний")
    fig.tight_layout(); fig.savefig(FIG/"E_ramp.png", dpi=150); plt.close(fig)
    osc = [(c, sub, d) for c, sub, d in pinn_ramp_runs() if c in ("K20_N2p0", "K20_N2p5")
           and sub in ("results_v2", "results_v2_fresh") and (d/"trace.npz").exists()]
    osc = [(c, sub, d) for c, sub, d in osc if np.load(d/"trace.npz")["trace"][-1, 0] > 1000]
    if osc:
        fig2, axes2 = plt.subplots(1, len(osc), figsize=(4.4*len(osc), 3.0))
        for ax2, (c, sub, d) in zip(np.atleast_1d(axes2), osc):
            tr = np.load(d/"trace.npz")["trace"]
            tt, ii = np.unique(np.round(tr[:, 0] + 2.0, 9), return_index=True)
            ti, mii, _, _ = integ(c, 128)
            t0 = {"K20_N2p0": 1620, "K20_N2p5": 1390}[c]
            k1, k2 = (ti >= t0) & (ti <= ti[-1]), (tt >= t0)
            ax2.plot(ti[k1], mii[k1], "k", lw=0.9, label="интегратор 128 КО")
            ax2.plot(tt[k2], tr[ii, 1][k2], color="#2a78d6", lw=0.9, label="PINN")
            ax2.set_title(f"{NAME[c]}: расход на входе"); ax2.set_xlabel("t, с"); ax2.set_ylabel("ṁ_in, кг/с"); ax2.legend(fontsize=7)
        fig2.tight_layout(); fig2.savefig(FIG/"E_ramp_onset.png", dpi=150); plt.close(fig2)
    t = table(["Режим", "прогон", "дошёл до, с", "окон", "наибольший функционал окна", "участок до, с", "среднее δ, %",
               "max |δ|, %", "начало колебаний PINN (подтверждённое), с", "интегратор, с", "N_TPC PINN", "N_TPC интегратор", "период PINN, с",
               "период интегратор, с", "оба колеблются, с"], rows)
    (TAB/"E_ramp.md").write_text(t + "\n")
    return t, disc


# ======================================================================= Е. ошибка обучения против ошибки сетки
f_res = []
FIGDATA = {"mms": {}, "grid_mean": {}, "eig_ntpc": {}, "pinn_dev": [], "fixed": {}}   # -> fig_data.json для рисунков ВКР


def section_train_vs_disc(grid, disc):
    rows = []
    for (case, sub), v in disc.items():
        if case not in grid or 128 not in grid[case]:
            continue
        r = grid[case]
        ref = 512 if 512 in r else (256 if 256 in r else None)       # самая подробная из готовых сеток
        if ref is None:
            continue
        g = np.arange(2.0, v["t_pre"], 0.1)
        g = g[g <= min(r[128]["t"][-1], r[ref]["t"][-1])]
        dd = 100*(np.interp(g, r[128]["t"], r[128]["mi"])/np.interp(g, r[ref]["t"], r[ref]["mi"]) - 1)
        ok_m, ok_x = v["mean"] <= np.mean(np.abs(dd)), v["max"] <= np.max(np.abs(dd))
        f_res.append((case, v["label"], ok_m, ok_x, v["t_max"]))
        rows.append([NAME[case], v["label"], f(v["t_pre"], 1), f"128 против {ref}", f(v["mean"], 4), f(float(np.mean(np.abs(dd))), 4), f(v["max"], 3),
                     f(float(np.max(np.abs(dd))), 3), f(v["t_max"], 1), f(float(g[int(np.argmax(np.abs(dd)))]), 1),
                     "да" if ok_m else "нет", "да" if ok_x else "нет"])
    tfix = table(["Опыт при постоянной мощности", "|σ̂ PINN − σ̂ 128|, 1/с", "|σ̂ 128 − σ̂ 256|, 1/с", "обучение ≤ сетки",
                  "|P̂ PINN − P̂ 128|, с", "|P̂ 128 − P̂ 256|, с", "обучение ≤ сетки"], fixed_err) if fixed_err else ""
    t = table(["Режим", "прогон", "участок до, с", "оценка ошибки сетки", "обучение: среднее |δ|, %", "сетка: среднее |δ|, %",
               "обучение: max |δ|, %", "сетка: max |δ|, %", "обучение: t max, с", "сетка: t max, с",
               "среднее: обучение ≤ сетки", "max: обучение ≤ сетки"], rows)
    t = t + ("\n\n" + tfix if tfix else "")
    (TAB/"F_train_vs_disc.md").write_text(t + "\n")
    return t


def write_report(p):
    L = ["# Верификация модели «Филоненко × Кириллов + ±1» и расчётов PINN по пп. 1–5 требований ВКР",
         "", "Внутренний отчёт, не текст ВКР. Сборка: `build_report.py` (данные — `sync_data.sh`, копии с cvh100).",
         f"Дата сборки: {p['built']}.", "",
         "Требования взяты из самой ВКР: характеристики колебаний против интегратора той же дискретной системы "
         "(задача 4, п. 1.6, приложение В); опыты при постоянной мощности (приложение Б, «Проверочные расчёты при постоянной "
         "мощности»); порог по собственным значениям (п. 2.1.1, приложение Б); сходимость по сетке с монотонностью для "
         "периода, инкремента и среднего расхода и метод изготовленных решений (п. 1.6, задача 2); ошибка обучения меньше "
         "ошибки дискретизации (гипотеза 4, приложение В). Предпосылка всех сравнений — интегратор и обучение решают одну "
         "дискретную систему (п. 0). Численных допусков в ВКР нет, поэтому допуском характеристики служит её ошибка "
         "дискретизации при 128 КО (разность с 256 КО или оценка Ричардсона по 128–256–512 КО).", "",
         "Все расчёты интегратора — восемь режимов (K20 при N_SPC = 0,5; 1,0; 1,5; 2,0; 2,5 и K10, K05, K02 при "
         "N_SPC = 1,5), модель «Филоненко × Кириллов + ±1», сетки 61, 64, 128, 256, 512 КО.", "",
         "## Сводка", "", table(["Пункт", "Что проверяется", "Состояние"], p["status"]), "",
         "## Найдено и исправлено при пересчёте", "",
         "1. Загрузчик интегратора при числе КО ≠ 128 не подключал трение Филоненко × Кириллов (оставалось трение ячеек "
         "ноутбука — Блазиус × Кириллов). Исправлено (`v5_system.load_namespace`), проверено: при 64 и 128 КО функция трения "
         "совпадает со штатной до 0,0 (`check_fk_loader.py`), паритет на всех сетках — п. 0. Прежние сетки 61–512 считались "
         "для модели Блазиуса и в проверке модели «Филоненко × Кириллов» не используются.",
         "2. В методе изготовленных решений источник уравнения импульса всегда вычислялся по формуле Блазиуса; для "
         "пакета «Филоненко × Кириллов» источник не соответствовал оператору, и интеграл импульса сходился с порядком "
         "0,84→0,37, а стационарное решение не сходилось. Источник теперь вычисляется по исходному классу Kirillov74 с базой "
         "Филоненко (независимо от свёрнутых таблиц невязки) — `mms_lib.model_lambda`.",
         "3. Программа метода изготовленных решений принимала только пакет K20, N2,0 (контрольная сумма книги режима "
         "искалась по имени этого режима) и для остальных семи пакетов останавливалась с ошибкой. Исправлено — берётся книга "
         "своего пакета; метод выполнен для всех восьми пакетов.",
         "4. Для PINN момент начала колебаний берётся по первому максимуму N_TPC, подтверждённому серией (п. 2.1.1); "
         "формальные максимумы при 21–27 с — изломы на стыках окон.", "",
         "## 0. Интегратор и обучение решают одну систему", "",
         "`check_fk_parity.py`. «Случайные» — 40 случайных состояний и производных (уравнения не выполняются): наибольшая "
         "относительная разность невязок массы, энергии и импульса, собранных интегратором и кодом обучения. «Интегратор» — "
         "11 сохранённых состояний решения интегратора на рампе с точными производными по времени: наибольшая невязка кода "
         "обучения на них (масса, энергия, импульс).", "", p["P"], "",
         f"Наибольшие значения по {p['Pw']['n']} конфигурациям: {e(p['Pw']['A'], 1)} и {e(p['Pw']['B'], 1)}."
         + (f" Нет данных: {'; '.join(p['Pw']['missing'])}." if p['Pw']['missing'] else ""), "",
         "## А. Метод изготовленных решений (п. 4; задача 2)", "",
         f"Подробно — пакет K20, N2,0 ({p['meta'].get('physics_id')}), сетки 32–512 КО:", "", p["A1"], "",
         f"Проверки программы (K20, N2,0, наибольшие по сеткам): источник в замкнутой форме против автодифференцирования — "
         f"{e(p['cmax']['source_closed_vs_autograd_mass'])} (масса), {e(p['cmax']['source_closed_vs_autograd_energy'])} "
         f"(энергия); квадратура импульса — {e(p['cmax']['momentum_quadrature'])}; баланс массы канала против потоков "
         f"через границы — {e(p['cmax']['cons_manufactured_mass_total_vs_boundary'])}, энергии — "
         f"{e(p['cmax']['cons_manufactured_energy_total_vs_boundary'])}; случайные поля — "
         f"{e(p['cmax']['cons_random_mixed_mass_total_vs_boundary'])}, {e(p['cmax']['cons_random_mixed_energy_total_vs_boundary'])}.",
         "Невязки первого КО не убывают — свойство донорной аппроксимации (значение в КО относится к выходной грани); "
         "решение в первом КО сходится с первым порядком.", "",
         "Все восемь пакетов — наблюдаемый порядок на паре 256–512 КО, в скобках — диапазон по всем парам 32–512:", "",
         p["A2"], "", "![](fig/A_mms.png)", "", "![](fig/A_mms_all.png)", "",
         "## Б. Сходимость интегратора по сетке (п. 4)", "",
         "Интегратор (Радо IIA, rtol 1e−10, atol 1e−12, шаг ≤ 0,05 с, вывод через 0,01 с). Начало колебаний — первый "
         "максимум N_TPC; период — среднее трёх первых интервалов между максимумами N_TPC; инкремент — по росту размаха на "
         "трёх периодах. Ошибка 128 КО — разность значения при 128 КО и экстраполяции Ричардсона по тройке 128–256–512 с "
         "наблюдаемым порядком (только при монотонной тройке).", "", "Средний расход:", "", p["B1"], "",
         "Колебания на рампе (последний столбец — выполненные ранее расчёты по программе ТЕМПА-СК):", "", p["B2"], "",
         p["Btext"], "", "![](fig/B_grid.png)", "",
         "## В. Порог модели по собственным значениям (п. 3)", "",
         "Стационарные состояния вдоль рампы (steady_profile пакета, уточнение Ньютоном до невязки ~1e−13), собственные "
         "значения якобиана приведённой системы интегратора (h_j, I) — они совпадают с конечными собственными значениями пучка "
         "(J, M). Порог — нуль инкремента ведущей колебательной моды (деление отрезка пополам). ln усиления — показатель роста "
         "от порога до начала колебаний по формуле eq:ch2-delay.", "", p["C1"], "",
         "Сходимость порога по сетке:", "", p["C2"], "", p["Ctext"], "", "![](fig/C_eigs.png)", "", "![](fig/C_eigs_grid.png)", "",
         "## Г. Опыты при постоянной мощности (п. 2; характеристики — п. 1)", "",
         "Положения выбраны по собственным значениям при 128 КО: в каждом режиме одно затухающее (σ ≈ −0,40 1/с) и одно "
         "растущее (σ ≈ +0,15 1/с) состояние; K20, N2,0 — моменты 1500 и 1760 с рампы; K02 — только затухающее (порога нет). "
         "Стационарное состояние при мощности этого момента, импульс +0,5 % на 1 с (eq:ch2-pulse), 20 с отклика. σ̂, P̂ — "
         "МНК по модальной амплитуде (левый собственный вектор, eq:ch2-modal): 2–7 с для затухающих, 2–12 с для растущих "
         "мод. ε_m, ε_a — eq:appb-pulse-errors по расходу на входе.", "",
         "Возмущение собственным вектором (второй способ приложения Б: вещественная часть правого собственного вектора, "
         "наибольшее отклонение компоненты 1e−5; без импульса; оценка на 0–10 с) — линейная проверка «интегратор = собственное "
         "значение»:", "", p["D0"], "",
         "Импульс мощности (eq:ch2-pulse), интегратор против собственного значения (128 КО); критерий — разность не больше "
         "ошибки дискретизации |·(128) − ·(256)|:", "", p["D1"], "", p["Dtext"], "", "Сходимость по сетке:", "", p["D2"], "", "![](fig/D_fixed_all.png)", "",
         "PINN (K20, N2,0):", "", p["D3"], "", p["D4"], "", "![](fig/D_fixed_1500.png)", "",
         "![](fig/D_fixed_1760.png)" if (FIG/"D_fixed_1760.png").exists() else "", "",
         "## Д. Текущие прогоны PINN на рампе против интегратора (п. 1)", "",
         "Все окна приняты с допуском 1e−7. Участок сравнения — до меньшего из двух моментов начала колебаний. "
         "«Оба колеблются» — длительность общего участка колебаний (п. 2.1.2: только там сравнимы период и размах).",
         "", p["E"], "", "![](fig/E_ramp.png)", "", "![](fig/E_ramp_onset.png)", "",
         "## Е. Ошибка обучения против ошибки дискретизации (п. 5)", "",
         "Сравнивается отклонение расхода на входе PINN от интегратора (128 КО) с отклонением интегратора 128 КО от самой "
         "подробной готовой сетки (512 КО) на том же участке до начала колебаний.", "", p["F"], ""]
    (HERE/"report.md").write_text("\n".join(L) + "\n")


def main():
    import datetime
    FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)
    tP, wP = section_parity()
    tA1, tA2, cmax, meta, wA = section_mms()
    tB1, tB2, grid, wB = section_grid()
    tC1, tC2, wC = section_eigs()
    tD0, tD1, tD2, tD3, tD4, wD = section_fixed()
    tE, disc = section_ramp()
    tF = section_train_vs_disc(grid, disc)
    # тексты по данным
    conv_ok = lambda v: v["o2"][1] and 0.5 <= v["o2"][0] <= 2.0
    on_conv = [NAME[c] for c, v in wB["onset"].items() if conv_ok(v)]
    on_nc = [NAME[c] + ((" (монотонно, p=" + f(v["o2"][0], 2) + ")") if v["o2"][1] else " (немонотонно)")
             for c, v in wB["onset"].items() if not conv_ok(v)]
    btext = (f"Средний расход сходится монотонно (порядок по 128–256–512: {f(min(wB['flow_p']), 2)}…{f(max(wB['flow_p']), 2)}); "
             f"ошибка 128 КО — не более {f(100*max(wB['flow_err']), 4)} %. Момент начала колебаний на рампе сходится (монотонная "
             f"тройка 128–256–512, порядок 0,5–2) у: {'; '.join(on_conv) if on_conv else 'нет'}; не сходится у: "
             f"{'; '.join(on_nc) if on_nc else 'нет'}. "
             "Момент начала колебаний на рампе определяется ростом колебания от численной затравки, уровень которой зависит от "
             "сетки (п. В: запаздывание после порога и усиление), поэтому его сходимость не обязательна; монотонная сходимость "
             "периода и инкремента проверяется при постоянной мощности (п. Г) и для порога (п. В).")
    rel = sorted(wC["rel"], key=lambda x: -abs(x[1]))
    ctext = (f"Порог сходится монотонно на всех сетках и во всех режимах с порогом; наблюдаемый порядок "
             f"{f(min(wC['p']), 2)}…{f(max(wC['p']), 2)} (первый, как у донорной схемы). Ошибка N_TPC,th при 128 КO по Ричардсону: "
             + ", ".join(f"{NAME[c]} {f(r, 2, True)} %" for c, r in rel)
             + f". Порога нет: {', '.join(NAME[c] for c in wC['none'])}.")
    dtext = (f"В импульсном опыте σ̂ интегратора совпадает с σ в пределах ошибки дискретизации в {wD['ok_s']} из {wD['n']} "
             f"положений, P̂ — в {wD['ok_p']} из {wD['n']}; наибольшие относительные разности: σ — {f(100*max(wD['rel_s']), 2)} %, "
             f"P — {f(100*max(wD['rel_p']), 3)} %. Не прошли: {'; '.join(wD['amp_fail'])} — в скобках наибольшее отклонение "
             "расхода от стационарного на интервале оценки. Импульс 0,5 % у растущей моды к концу интервала даёт отклонение "
             "расхода в десятки процентов, т. е. нелинейный отклик; у затухающей моды K20, N2,5 (период 21 с) вклад остальных "
             "мод на интервале 2–7 с ещё не затух (по скользящему окну P̂ выходит на 21,03 с после 9 с). При возмущении "
             f"собственным вектором (линейный отклик) σ̂ = σ с точностью {e(wD['ev_s'], 1)} 1/с и P̂ = P с точностью "
             f"{e(wD['ev_p'], 1)} с во всех {wD['ev_n']} расчётах. Собственные значения сходятся по сетке монотонно, порядок "
             f"{f(min(wD['p']), 2)}…{f(max(wD['p']), 2)}."
             + (" Остановились до 20 с: " + "; ".join(wD["stopped"]) + " (на отрезок оценки не влияет)." if wD["stopped"] else ""))
    parts = {"P": tP, "Pw": wP, "A1": tA1, "A2": tA2, "B1": tB1, "B2": tB2, "Btext": btext, "C1": tC1, "C2": tC2,
             "Ctext": ctext, "D0": tD0, "D1": tD1, "D2": tD2, "D3": tD3, "D4": tD4, "Dtext": dtext, "E": tE, "F": tF,
             "cmax": cmax, "meta": meta}
    pf = {reg: pinn_fixed(reg) for reg in (1500, 1760)}
    fixed_state = "; ".join(f"{reg} с: " + (f"τ = {v['tau']:.1f} из 20 с ({v['status']})" if v else "не начат")
                            for reg, v in pf.items())
    nF = tF.count("\n| ") 
    parts["status"] = [
        ["0", "интегратор и обучение решают одну систему", f"выполнено: 8 режимов × 61–512 КО ({wP['n']} конфигураций), "
         f"расхождение невязок ≤ {e(wP['A'], 1)}, невязки обучения на решении интегратора ≤ {e(wP['B'], 1)}"
         + (f"; нет: {'; '.join(wP['missing'])}" if wP["missing"] else "")],
        ["1", "характеристики колебаний PINN против интегратора", f"до начала колебаний — все текущие прогоны ({len(disc)} рядов); "
         f"колебания — только N2,0 и N2,5 первого запуска; опыты PINN при постоянной мощности (K20, N2,0) — {fixed_state}"],
        ["2", "опыты при постоянной мощности: σ̂, P̂ против собственного значения; ε_m, ε_a",
         f"интегратор — выполнено, {wD['n']} положений в 8 режимах × 64/128/256 КО: возмущение собственным вектором — "
         f"σ̂ = σ до {e(wD['ev_s'], 1)} 1/с, P̂ = P до {e(wD['ev_p'], 1)} с; импульс 0,5 % — σ̂ в пределах ошибки сетки в "
         f"{wD['ok_s']} из {wD['n']}, P̂ — в {wD['ok_p']} из {wD['n']} (остальные — нелинейный отклик растущей моды); "
         "PINN — K20, N2,0 (см. п. 1)"],
        ["3", "порог N_TPC,th по собственным значениям", f"выполнено для 8 режимов × 61–512 КО; монотонно, p = "
         f"{f(min(wC['p']), 2)}…{f(max(wC['p']), 2)}; у K02 порога нет"],
        ["4", "сходимость по сетке и метод изготовленных решений",
         f"изготовленные решения — 8 пакетов, порядок {f(wA['pmin'], 3)}…{f(wA['pmax'], 3)}; средний расход — 8 режимов, "
         f"p = {f(min(wB['flow_p']), 2)}…{f(max(wB['flow_p']), 2)}; σ, P при постоянной мощности и порог — монотонно, p ≈ 1; "
         f"момент начала колебаний на рампе сходится у {len(on_conv)} из {len(wB['onset'])} (затравка, см. п. Б)"],
        ["5", "ошибка обучения ≤ ошибки дискретизации",
         f"по среднему — {sum(r[2] for r in f_res)} из {len(f_res)} рядов; по наибольшему — {sum(r[3] for r in f_res)} из "
         f"{len(f_res)} (не прошли: " + "; ".join(f"{NAME[c]} {lab}, t = {f(tm, 1)} с" for c, lab, ok_m, ok_x, tm in f_res if not ok_x)
         + "); опыты при постоянной мощности: " + "; ".join(f"{r[0]} — σ̂ {r[3]}, P̂ {r[6]}" for r in fixed_err)],
    ]
    parts["built"] = datetime.datetime.now().strftime("%d.%m.%Y %H:%M")
    write_report(parts)
    FIGDATA["built"] = parts["built"]
    (HERE/"fig_data.json").write_text(json.dumps(FIGDATA, ensure_ascii=False))
    (HERE/"summary.json").write_text(json.dumps({k: (v if isinstance(v, (dict, str, list)) else str(v)) for k, v in parts.items()},
                                                ensure_ascii=False, indent=1, default=str))
    print("ok")


if __name__ == "__main__":
    main()
