"""Интегратор V5 на пакетах прогонов PINN 04.10.2026 «Филоненко × Кириллов + ±1»: сводка по 8 режимам.

Рабочий скрипт (не текст ВКР). Читает results/FK_<режим>_n128_*.npz (расчёт на cvh100,
logs/launch_fk_integrator.sh), сравнивает с ТЕМПА-СК теми же функциями, что verify_tempa.py /
compare_integrator.py, и сверяет с прежним расчётом той же физики через friction_variants
(…_fr-filonenko-kirillov.npz). Пишет tables/fk_integrator.md и data/fk_integrator.json.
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
SHORT = {"K20_N0p5": "K20 N0,5", "K20_N1p0": "K20 N1,0", "K20_N1p5": "K20 N1,5", "K20_N2p0": "K20 N2,0",
         "K20_N2p5": "K20 N2,5", "K10_N1p5": "K10 N1,5", "K05_N1p5": "K05 N1,5", "K02_N1p5": "K02 N1,5"}


def load(path, T, label):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    t = z["grid_tau"] + 2.0
    S = vt.Series(label, t, z["grid_mdot_in"], z["grid_mdot_out"], T.t_power, T.power, float(t[-1]), T.h_in)
    S.meta = meta
    return S


def f(x, nd=2, sign=True):
    if x is None:
        return "—"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def main():
    S = vt.load_series()
    out = {}
    for case in CASES:
        T = S[(case, "tempa")]
        fk = ci.INTEG / f"FK_{case}_n128_{ci.TAG}.npz"
        if not fk.exists():
            out[case] = None
            continue
        X = load(fk, T, f"FK/{case}")
        dT = ci.describe(T, None, ramp_logic=False)
        T_ref = dT["onset"]["step"] if dT["onset"] else None
        d = ci.describe(X, T_ref)
        oT = dT["onset_raw"] if dT["onset"] else None
        oX = d["onset_raw"] if d["onset"] else None
        t_pre = min([T.t_end, X.t_end] + [o["t"] for o in (oT, oX) if o])
        mf = vt.mean_flow(T, X, 2.0, t_pre)
        r = dict(status=X.meta["status"], t_stop=X.t_end, cold_mdot=X.meta["mdot_cold"],
                 friction=X.meta.get("friction_variant"), physics_id=X.meta["physics_id"],
                 flow_mean_pct=mf["inlet"]["rel_pct"]["mean"], flow_end_pct=mf["inlet"]["at_end"]["rel_pct"],
                 onset=oX, onset_tempa=oT,
                 onset_dt=(oX["t"] - oT["t"]) if (oX and oT) else None,
                 onset_dN_pct=(100*(oX["ntpc"]/oT["ntpc"] - 1)) if (oX and oT) else None,
                 period=d["period"]["mean3"] if d.get("onset") else None,
                 period_tempa=dT["period"]["mean3"] if dT.get("onset") else None,
                 wall_s=X.meta["stats"]["wall_s"])
        # сверка с прежним расчётом той же физики через friction_variants (до начала колебаний)
        old = ci.INTEG / f"{case}_n128_{ci.TAG}_fr-filonenko-kirillov.npz"
        if old.exists():
            Y = load(old, T, f"FV/{case}")
            t1 = min(X.t_end, Y.t_end, oX["t"] if oX else 1e9) - 5.0
            g = np.round(np.arange(2.0, t1, 0.1), 10)
            a, b = np.interp(g, X.t, X.m_in), np.interp(g, Y.t, Y.m_in)
            r["vs_friction_variants_max_rel"] = float(np.max(np.abs(a/b - 1)))
            r["vs_friction_variants_cold"] = float(X.meta["mdot_cold"]/Y.meta["mdot_cold"] - 1)
        out[case] = r
    (HERE/"data"/"fk_integrator.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=vt._json) + "\n")
    L = ["# Интегратор на пакетах прогонов PINN «Филоненко × Кириллов + ±1» (04.10.2026), 8 режимов\n",
         "Рабочая таблица. Отклонения — от расчётов ТЕМПА-СК. Начало колебаний — первый максимум N_TPC "
         "(подтверждённый ростом амплитуды).\n",
         "| Режим | Конец расчёта, с (причина) | Расход до колебаний: среднее; в конце, % | Начало колебаний: t, с; N_TPC | ТЕМПА-СК: t, с; N_TPC | Δt, с; ΔN_TPC, % | Период: интегратор / ТЕМПА-СК, с | Сверка с прежним расчётом, макс. |Δṁ/ṁ| |",
         "|---|---|---|---|---|---|---|---|"]
    for case in CASES:
        r = out[case]
        if r is None:
            L.append(f"| {SHORT[case]} | нет результата | | | | | | |")
            continue
        o, oT = r["onset"], r["onset_tempa"]
        L.append(f"| {SHORT[case]} | {f(r['t_stop'], 1, False)} ({r['status'].replace('stopped:', '')}) | "
                 f"{f(r['flow_mean_pct'])}; {f(r['flow_end_pct'])} | "
                 f"{(f(o['t'], 1, False) + '; ' + f(o['ntpc'], 3, False)) if o else 'нет'} | "
                 f"{(f(oT['t'], 1, False) + '; ' + f(oT['ntpc'], 3, False)) if oT else 'нет'} | "
                 f"{f(r['onset_dt'], 1)}; {f(r['onset_dN_pct'])} | {f(r['period'], 2, False)} / {f(r['period_tempa'], 2, False)} | "
                 f"{r.get('vs_friction_variants_max_rel', float('nan')):.1e} |")
    (HERE/"tables"/"fk_integrator.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
