"""Интегратор V5 с разными корреляциями трения против расчётов ТЕМПА-СК (K_out = 20).

Рабочий скрипт (не текст ВКР). Только чтение готовых результатов интегратора
(P/independent_integrator_v5_20261004/results/*_fr-<база>-<поправка>.npz, расчёт на cvh100,
logs/launch_friction_matrix.sh). Все критерии — функции verify_tempa.py / compare_integrator.py без изменений.

Варианты трения (friction_variants.py): база Блазиус | Филоненко | Колбрук (ε = 25 мкм) ×
поправка на нагрев: нет | Кириллов (ρ̄/ρ)^0,74. Остальная модель V5 одна и та же (камеры ±1, Δp = 120 кПа,
IAPWS-95/R12-08, 128 КО).

Запуск: /Users/suchotin/pinn/.venv/bin/python -B work/chapter3/verification/integrator/compare_friction.py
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

CASES = ci.CASES
BASES = ["blasius", "filonenko", "colebrook"]
HEAT = ["none", "kirillov"]
NAME = {"blasius": "Блазиус", "filonenko": "Филоненко", "colebrook": "Колбрук, ε = 25 мкм",
        "none": "без поправки", "kirillov": "с поправкой Кириллова"}


def load(case, base, heat, T):
    f = ci.INTEG / f"{case}_n128_{ci.TAG}_fr-{base}-{heat}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    meta = json.loads(str(z["meta"]))
    t = z["grid_tau"] + 2.0
    S = vt.Series(f"{case}/{base}-{heat}", t, z["grid_mdot_in"], z["grid_mdot_out"], T.t_power, T.power,
                  float(t[-1]), T.h_in)
    S.meta = meta
    S.tw = (z["state_tau"] + 2.0, z["state_tw_max_C"]) if "state_tw_max_C" in z.files else None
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
        oT = dT["onset_raw"]
        R = dict(tempa=dict(onset=oT, period=dT["period"]["mean3"] if dT.get("onset") else None,
                            alpha=dT["increment"].get("alpha") if dT.get("onset") else None,
                            amp1=dT["onset_amp"]["0.01"]), variants={})
        for b in BASES:
            for h in HEAT:
                X = load(case, b, h, T)
                if X is None:
                    continue
                d = ci.describe(X, T_ref)
                oX = d["onset_raw"]
                ons = [x["t"] for x in (oT, oX) if x]
                t_pre = min([T.t_end, X.t_end] + ons)
                mf = vt.mean_flow(T, X, 2.0, t_pre)
                v = dict(status=X.meta["status"], t_stop=X.t_end, t_pre=t_pre,
                         cold_pct=mf["cold_t2_rel_pct"], flow=mf["inlet"]["rel_pct"],
                         flow_end_pct=mf["inlet"]["at_end"]["rel_pct"],
                         onset=oX,
                         onset_dt=(oX["t"] - oT["t"]) if (oX and oT) else None,
                         onset_dN_pct=pct(oX["ntpc"], oT["ntpc"]) if (oX and oT) else None,
                         period=d["period"]["mean3"] if d.get("onset") else None,
                         alpha=d["increment"].get("alpha") if d.get("onset") else None,
                         amp1=d["onset_amp"]["0.01"])
                v["period_pct"] = pct(v["period"], R["tempa"]["period"])
                v["alpha_ratio"] = (v["alpha"] / R["tempa"]["alpha"]) if (v["alpha"] and R["tempa"]["alpha"]) else None
                a1, aT = v["amp1"], R["tempa"]["amp1"]
                v["amp1_dt"] = (a1["t"] - aT["t"]) if (a1["reached"] and aT["reached"]) else None
                v["amp1_dN_pct"] = pct(a1["ntpc"], aT["ntpc"]) if (a1["reached"] and aT["reached"]) else None
                if X.tw is not None:
                    tt, tw = X.tw
                    k = np.flatnonzero(tw > 800.0)
                    v["t_wall_800C"] = float(tt[k[0]]) if len(k) else None
                    v["tw_max_C"] = float(tw.max())
                R["variants"][f"{b}|{h}"] = v
        res["cases"][case] = R
    (HERE / "data" / "friction_matrix.json").write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                                    default=vt._json) + "\n")
    write_table(res)


def f(x, nd=2, sign=True):
    if x is None:
        return "—"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def write_table(res):
    cases = list(res["cases"])
    short = [ci.RNAME[c] for c in cases]
    rows = [(b, h) for b in BASES for h in HEAT]
    L = ["# Интегратор V5 с разными корреляциями трения против ТЕМПА-СК (K_out = 20, 128 КО)\n",
         "Рабочая таблица. Камеры ±1, Δp = 120 кПа, IAPWS-95 — во всех вариантах одинаково; меняется только "
         "трение. «RMS» — среднеквадратичное по режимам, где величина определена.\n"]

    def block(title, key, nd=2, sign=True, note=None):
        L.append(f"## {title}\n")
        if note:
            L.append(note + "\n")
        L.append("| Трение | " + " | ".join(short) + " | RMS |")
        L.append("|---|" + "---|" * (len(short) + 1))
        for b, h in rows:
            vals = []
            for c in cases:
                v = res["cases"][c]["variants"].get(f"{b}|{h}")
                vals.append(None if v is None else key(v))
            ok = [x for x in vals if x is not None]
            rms = float(np.sqrt(np.mean(np.square(ok)))) if ok else None
            L.append(f"| {NAME[b]}, {NAME[h]} | " + " | ".join(f(x, nd, sign) for x in vals)
                     + f" | {f(rms, nd, False)} |")
        L.append("")

    block("1. Холодный расход (t = 2 с), отклонение от ТЕМПА-СК, %", lambda v: v["cold_pct"])
    block("2. Расход на входе до начала колебаний: среднее отклонение от ТЕМПА-СК, %", lambda v: v["flow"]["mean"],
          note="Участок — от 2 с до более раннего из двух начал колебаний (ТЕМПА-СК и интегратор).")
    block("3. То же в конце участка (перед началом колебаний), %", lambda v: v["flow_end_pct"])
    block("4. N_TPC в начале колебаний (первый максимум N_TPC): отклонение от ТЕМПА-СК, %",
          lambda v: v["onset_dN_pct"])
    block("5. Момент начала колебаний (первый максимум N_TPC): Δt к ТЕМПА-СК, с", lambda v: v["onset_dt"], nd=1)
    block("6. Момент, когда амплитуда расхода достигает 1 %: Δt к ТЕМПА-СК, с", lambda v: v["amp1_dt"], nd=1)
    block("7. Период (среднее трёх первых): отклонение от ТЕМПА-СК, %", lambda v: v["period_pct"], nd=1)
    block("8. Инкремент: отношение к ТЕМПА-СК", lambda v: v["alpha_ratio"], nd=2, sign=False)
    L.append("## 9. Где закончился расчёт и температура стенки\n")
    L.append("| Трение | " + " | ".join(short) + " |")
    L.append("|---|" + "---|" * len(short))
    for b, h in rows:
        cells = []
        for c in cases:
            v = res["cases"][c]["variants"].get(f"{b}|{h}")
            if v is None:
                cells.append("нет")
                continue
            s = f"{f(v['t_stop'], 0, False)} с ({v['status'].replace('stopped:', '')})"
            if v.get("tw_max_C") is not None:
                s += f"; T_w ≤ {f(v['tw_max_C'], 0, False)} °C"
                if v.get("t_wall_800C"):
                    s += f", 800 °C при {f(v['t_wall_800C'], 0, False)} с"
            cells.append(s)
        L.append(f"| {NAME[b]}, {NAME[h]} | " + " | ".join(cells) + " |")
    L.append("\nТЕМПА-СК, первый максимум N_TPC: " + "; ".join(
        f"{ci.RNAME[c]} — {f(res['cases'][c]['tempa']['onset']['t'], 1, False)} с, "
        f"{f(res['cases'][c]['tempa']['onset']['ntpc'], 3, False)}" for c in cases if res['cases'][c]['tempa']['onset']))
    (HERE / "tables" / "friction_matrix.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
    print((HERE / "tables" / "friction_matrix.md").read_text())
