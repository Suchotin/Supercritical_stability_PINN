"""Погрешность обучения: прогоны PINN против интегратора той же модели (до начала колебаний модели).

Рабочий скрипт (не текст ВКР). PINN — снимок 03.10.2026 18:27 (verify_tempa: pinn_series.npz),
только надёжная часть (невязка каждого окна ≤ 1e-7). Интегратор той же модели:
  PINN-Б (Блазиус)          ↔ интегратор на пакетах Блазиуса (K20: …_n128_*.npz; K10/K05/K02: _fr-blasius-none);
  PINN-К (Блазиус×Кириллов) ↔ интегратор _fr-blasius-kirillov (та же функция трения, побитно).
Пишет data/pinn_vs_integrator.json и tables/pinn_vs_integrator.md.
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


def integ_file(case, var):
    if var == "blasius":
        f = ci.INTEG / f"{case}_n128_{ci.TAG}.npz"
        return f if f.exists() else ci.INTEG / f"{case}_n128_{ci.TAG}_fr-blasius-none.npz"
    return ci.INTEG / f"{case}_n128_{ci.TAG}_fr-blasius-kirillov.npz"


def main():
    S = vt.load_series()
    out = {}
    for case in CASES:
        T = S[(case, "tempa")]
        dT = ci.describe(T, None, ramp_logic=False)
        T_ref = dT["onset"]["step"] if dT["onset"] else None
        for var in ("blasius", "kirillov"):
            f = integ_file(case, var)
            if not f.exists():
                continue
            z = np.load(f)
            t = z["grid_tau"] + 2.0
            I = vt.Series(f"int/{case}/{var}", t, z["grid_mdot_in"], z["grid_mdot_out"], T.t_power, T.power,
                          float(t[-1]), T.h_in)
            P = S[(case, var)]
            dI = ci.describe(I, T_ref)
            dP = ci.describe(P, T_ref)
            oI = dI["onset_raw"]["t"] if dI["onset"] else None
            oP = dP["onset_raw"]["t"] if dP["onset"] else None
            t_pre = min([P.t_end, I.t_end] + [x for x in (oI, oP) if x is not None])
            c = ci.compare_flows(P, I, 2.0, t_pre)["inlet"]["rel_pct"]
            out[f"{case}|{var}"] = dict(t_pre=t_pre, pinn_reliable_to=P.t_end, integrator_stop=I.t_end,
                                        mean_pct=c["mean"], std_pct=c["std"], maxabs_pct=c["maxabs"],
                                        t_maxabs=c["t_maxabs"], onset_integrator=oI, onset_pinn=oP,
                                        onset_dt=(oP - oI) if (oP and oI) else None)
    (HERE / "data" / "pinn_vs_integrator.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    L = ["| Режим | Замыкание | Участок до начала колебаний, с | Среднее δ, % | max |δ|, % (t, с) | Начало колебаний: интегратор / PINN, с |",
         "|---|---|---|---|---|---|"]
    for k, v in out.items():
        case, var = k.split("|")
        L.append(f"| {case} | {var} | 2–{v['t_pre']:.1f} | {v['mean_pct']:+.4f} | {v['maxabs_pct']:+.3f} ({v['t_maxabs']:.1f}) | "
                 f"{v['onset_integrator'] or '—'} / {v['onset_pinn'] or '—'} |")
    (HERE / "tables" / "pinn_vs_integrator.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
