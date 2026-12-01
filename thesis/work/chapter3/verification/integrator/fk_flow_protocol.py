"""Средний расход до начала колебаний по протоколу п. 2.1.2 (средний расход (вход + выход)/2, участок
от 20 с до меньшего из двух первых максимумов N_TPC): интегратор «Филоненко × Кириллов + ±1» против
ТЕМПА-СК, 8 режимов. Рабочий скрипт (не текст ВКР). Пишет data/fk_flow_protocol.json и
tables/fk_flow_protocol.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tempa"))
import verify_tempa as vt  # noqa: E402

FK = Path("/Users/suchotin/pinn/Supercritical_stability_PINN/filonenko_kirillov_20261004/integrator")
TAG = "n128_Radau_rtol1e-10_atol1e-12_ms0.05"
CASES = ["K20_N0p5", "K20_N1p0", "K20_N1p5", "K20_N2p0", "K20_N2p5", "K10_N1p5", "K05_N1p5", "K02_N1p5"]


def main():
    S = vt.load_series()
    summ = json.loads((HERE / "data/fk_integrator.json").read_text())
    out = {}
    for c in CASES:
        T = S[(c, "tempa")]
        z = np.load(FK / f"FK_{c}_{TAG}.npz")
        tm = z["grid_tau"] + 2.0
        mm = 0.5 * (z["grid_mdot_in"] + z["grid_mdot_out"])
        s = summ[c]
        ons = [o["t"] for o in (s["onset"], s["onset_tempa"]) if o]
        t_pre = min([T.t_end, float(tm[-1])] + ons)
        g = T.t[(T.t >= 20.0 - 1e-9) & (T.t <= t_pre + 1e-9)]
        mt = 0.5 * (np.interp(g, T.t, T.m_in) + np.interp(g, T.t, T.m_out))
        mp = np.interp(g, tm, mm)
        e = 100 * (mp / mt - 1)
        w = np.r_[(g[1] - g[0]) / 2, (g[2:] - g[:-2]) / 2, (g[-1] - g[-2]) / 2]
        avg = lambda x: float(np.sum(w * x) / np.sum(w))
        out[c] = dict(t_from=float(g[0]), t_to=float(g[-1]), mean_tempa=avg(mt), mean_model=avg(mp),
                      rel_of_means=100 * (avg(mp) / avg(mt) - 1), rms=float(np.sqrt(avg(e**2))),
                      e_min=float(e.min()), e_max=float(e.max()), e_end=float(e[-1]),
                      max_abs_g_s=float(1e3 * np.max(np.abs(mp - mt))))
    (HERE / "data/fk_flow_protocol.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    fmt = lambda x, n=2: f"{x:+.{n}f}".replace(".", ",").replace("-", "−")
    L = ["| Режим | Участок, с | ⟨ṁ_r⟩, кг/с | ⟨ṁ⟩, кг/с | Отклонение средних, % | ε_rms, % | Диапазон ε, % | ε в конце, % | max |Δṁ|, г/с |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c, v in out.items():
        L.append(f"| {c} | {v['t_from']:.0f}–{v['t_to']:.1f} | {v['mean_tempa']:.6f} | {v['mean_model']:.6f} | {fmt(v['rel_of_means'])} | "
                 f"{v['rms']:.2f} | {fmt(v['e_min'])}…{fmt(v['e_max'])} | {fmt(v['e_end'])} | {v['max_abs_g_s']:.2f} |")
    (HERE / "tables/fk_flow_protocol.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
