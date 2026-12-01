"""Интегратор V5 против ТЕМПА-СК по всем восьми файлам: трение × поправка на нагрев × поправки камер ±1.

Рабочий скрипт (не текст ВКР). Только чтение готовых результатов интегратора
(P/independent_integrator_v5_20261004/results; расчёт на cvh100, logs/launch_friction_matrix.sh и
logs/launch_plena_matrix.sh). Все критерии — функции verify_tempa.py / compare_integrator.py без изменений.

Варианты: база трения Блазиус | Филоненко | Колбрук (ε = 25 мкм); поправка на нагрев нет | Кириллов;
камеры ±1 включены | выключены. Остальная модель одна и та же (Δp — табл. 1 S14, IAPWS-95, 128 КО).

Запуск: /Users/suchotin/pinn/.venv/bin/python -B work/chapter3/verification/integrator/compare_closures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tempa"))
sys.path.insert(0, str(HERE))
import verify_tempa as vt  # noqa: E402
import compare_integrator as ci  # noqa: E402

CASES = ["K20_N0p5", "K20_N1p0", "K20_N1p5", "K20_N2p0", "K20_N2p5", "K10_N1p5", "K05_N1p5", "K02_N1p5"]
K20 = CASES[:5]
LOWK = CASES[5:]
SHORT = {"K20_N0p5": "K20 N0,5", "K20_N1p0": "K20 N1,0", "K20_N1p5": "K20 N1,5", "K20_N2p0": "K20 N2,0",
         "K20_N2p5": "K20 N2,5", "K10_N1p5": "K10 N1,5", "K05_N1p5": "K05 N1,5", "K02_N1p5": "K02 N1,5"}
NAME = {"blasius": "Блазиус", "filonenko": "Филоненко", "colebrook": "Колбрук 25 мкм",
        "none": "", "kirillov": " + Кириллов", "popov": " + Попов"}
ROWS = [(b, h, p) for p in ("on", "off") for b in ("blasius", "filonenko", "colebrook")
        for h in ("none", "kirillov", "popov")
        if not (b == "colebrook" and p == "off") and not (h == "popov" and (b != "filonenko" or p == "off"))]


def load(case, base, heat, plena, T):
    suffix = f"_fr-{base}-{heat}" + ("_pl-off" if plena == "off" else "")
    f = ci.INTEG / f"{case}_n128_{ci.TAG}{suffix}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    meta = json.loads(str(z["meta"]))
    t = z["grid_tau"] + 2.0
    S = vt.Series(f"{case}/{base}-{heat}-{plena}", t, z["grid_mdot_in"], z["grid_mdot_out"], T.t_power, T.power,
                  float(t[-1]), T.h_in)
    S.meta = meta
    return S


def pct(a, b):
    return None if a is None or b is None else 100.0 * (a / b - 1.0)


def main():
    S = vt.load_series()
    res = dict(cases={})
    for case in CASES:
        T = S[(case, "tempa")]
        dT = ci.describe(T, None, ramp_logic=False)
        T_ref = dT["onset"]["step"] if dT["onset"] else None
        oT = dT["onset_raw"] if dT["onset"] else None       # колебания ТЕМПА-СК (у K02 их нет)
        R = dict(tempa=dict(onset=oT, t_end=T.t_end,
                            period=dT["period"]["mean3"] if dT.get("onset") else None,
                            alpha=dT["increment"].get("alpha") if dT.get("onset") else None), variants={})
        for b, h, p in ROWS:
            X = load(case, b, h, p, T)
            if X is None:
                continue
            if X.t_end < 50.0:      # короткий расчёт (--tau-end 1 с): только холодное состояние
                R["variants"][f"{b}|{h}|{p}"] = dict(status="cold only", t_stop=X.t_end, cold_pct=pct(
                    float(X.meta["mdot_cold"]), float(np.interp(2.0, T.t, T.m_in))), flow_mean=None,
                    flow_end=None, onset=None, onset_dt=None, onset_dN_pct=None, period_pct=None, alpha_ratio=None)
                continue
            d = ci.describe(X, T_ref)
            oX = d["onset_raw"] if d["onset"] else None
            ons = [x["t"] for x in (oT, oX) if x]
            t_pre = min([T.t_end, X.t_end] + ons)
            mf = vt.mean_flow(T, X, 2.0, t_pre)
            v = dict(status=X.meta["status"], t_stop=X.t_end, t_pre=t_pre, cold_pct=mf["cold_t2_rel_pct"],
                     flow_mean=mf["inlet"]["rel_pct"]["mean"], flow_end=mf["inlet"]["at_end"]["rel_pct"],
                     onset=oX, onset_dt=(oX["t"] - oT["t"]) if (oX and oT) else None,
                     onset_dN_pct=pct(oX["ntpc"], oT["ntpc"]) if (oX and oT) else None,
                     period_pct=pct(d["period"]["mean3"], R["tempa"]["period"]) if d.get("onset") else None,
                     alpha_ratio=(d["increment"]["alpha"] / R["tempa"]["alpha"])
                     if (d.get("onset") and d["increment"].get("alpha") and R["tempa"]["alpha"]) else None)
            R["variants"][f"{b}|{h}|{p}"] = v
        res["cases"][case] = R
    (HERE / "data" / "closures_matrix.json").write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                                    default=vt._json) + "\n")
    write_table(res)


def f(x, nd=2, sign=True):
    if x is None:
        return "—"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def rms(vals):
    ok = [x for x in vals if x is not None]
    return float(np.sqrt(np.mean(np.square(ok)))) if ok else None


def write_table(res):
    L = ["# Интегратор V5 против ТЕМПА-СК: трение × поправка на нагрев × поправки камер ±1, все 8 файлов\n",
         "Рабочая таблица. Отклонения от ТЕМПА-СК. Δp — табл. 1 S14 (K20 — 120, K10 — 100, K05 — 93, K02 — 87 кПа). "
         "RMS — среднеквадратичное по файлам.\n"]

    def get(c, row, key):
        v = res["cases"][c]["variants"].get("|".join(row))
        return None if v is None else v[key]

    def table(title, key, rows, nd=2, sign=True, groups=True, note=None):
        L.append(f"## {title}\n")
        if note:
            L.append(note + "\n")
        head = "| Вариант | " + " | ".join(SHORT[c] for c in CASES) + " |"
        if groups:
            head += " RMS K20 | RMS K10–K02 | RMS все |"
        L.append(head)
        L.append("|---|" + "---|" * (len(CASES) + (3 if groups else 0)))
        for row in rows:
            vals = [get(c, row, key) for c in CASES]
            name = NAME[row[0]] + NAME[row[1]] + (", ±1" if row[2] == "on" else ", без ±1")
            line = f"| {name} | " + " | ".join(f(x, nd, sign) for x in vals) + " |"
            if groups:
                line += (f" {f(rms(vals[:5]), nd, False)} | {f(rms(vals[5:]), nd, False)} | "
                         f"{f(rms(vals), nd, False)} |")
            L.append(line)
        L.append("")

    cold_rows = [("blasius", "none", "on"), ("filonenko", "none", "on"), ("colebrook", "none", "on")]
    table("1. Холодный расход (t = 2 с, нагрева ещё нет), %", "cold_pct", cold_rows,
          note="В холодном состоянии поправка на нагрев равна 1, поправки камер ±1 взаимно сокращаются: "
               "результат зависит только от трения стенки (проверено: у всех вариантов одной базы значения совпадают).")
    # контроль: холодный расход не зависит от поправки на нагрев и камер
    spread = 0.0
    for c in CASES:
        for b in ("blasius", "filonenko", "colebrook"):
            vals = [res["cases"][c]["variants"][k]["cold_pct"] for k in res["cases"][c]["variants"]
                    if k.startswith(b) and res["cases"][c]["variants"][k]["cold_pct"] is not None]
            if len(vals) > 1:
                spread = max(spread, max(vals) - min(vals))
    L.append(f"Наибольший разброс холодного расхода внутри одной базы трения (по поправкам и камерам): {spread:.1e} %.\n")
    table("2. Расход на входе до начала колебаний: среднее отклонение, %", "flow_mean", ROWS,
          note="Участок — от 2 с до более раннего из двух начал колебаний (или до конца записи).")
    table("3. Расход прямо перед началом колебаний (конец участка), %", "flow_end", ROWS)
    best = [("filonenko", "kirillov", "on"), ("filonenko", "popov", "on"), ("blasius", "kirillov", "on"),
            ("blasius", "none", "on"), ("blasius", "kirillov", "off")]
    table("4. N_TPC в начале колебаний (первый максимум N_TPC): отклонение, %", "onset_dN_pct", best, groups=False)
    table("5. Момент начала колебаний: Δt, с", "onset_dt", best, nd=1, groups=False)
    table("6. Период (среднее трёх первых): отклонение, %", "period_pct", best, nd=1, groups=False)
    table("7. Инкремент: отношение к ТЕМПА-СК", "alpha_ratio", best, nd=2, sign=False, groups=False)
    L.append("## 8. Где закончился расчёт\n")
    L.append("| Вариант | " + " | ".join(SHORT[c] for c in CASES) + " |")
    L.append("|---|" + "---|" * len(CASES))
    for row in ROWS:
        cells = []
        for c in CASES:
            v = res["cases"][c]["variants"].get("|".join(row))
            cells.append("нет" if v is None else f"{f(v['t_stop'], 0, False)} ({v['status'].replace('stopped:', '')})")
        name = NAME[row[0]] + NAME[row[1]] + (", ±1" if row[2] == "on" else ", без ±1")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L.append("\nТЕМПА-СК, первый максимум N_TPC: " + "; ".join(
        (f"{SHORT[c]} — {f(res['cases'][c]['tempa']['onset']['t'], 1, False)} с, "
         f"{f(res['cases'][c]['tempa']['onset']['ntpc'], 3, False)}") if res['cases'][c]['tempa']['onset']
        else f"{SHORT[c]} — колебаний нет до {f(res['cases'][c]['tempa']['t_end'], 0, False)} с" for c in CASES))
    (HERE / "tables" / "closures_matrix.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
    print((HERE / "tables" / "closures_matrix.md").read_text())
