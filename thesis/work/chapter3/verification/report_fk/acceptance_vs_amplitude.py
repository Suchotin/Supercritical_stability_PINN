"""Как выглядят проверки приёмки окон PINN там, где колебания растут раньше, чем у интегратора
(внутренний отчёт, не текст ВКР). Для каждого режима окна после перехода на окна по 1 с делятся по амплитуде
колебаний расхода PINN в конце окна (onset_cause.amp): < 1e-4, 1e-4…1e-3, 1e-3…1e-2, > 1e-2; для сравнения —
спокойные окна за 100 с до перехода. По группам: число окон и неудачных попыток, функционал (наибольший из
контрольного и независимого) в долях допуска, доля энергии, наибольшие невязки, физические проверки (энтальпия
в таблице, прямое течение, поправка Кириллова), длина окон.
Запуск: /Users/suchotin/pinn/.venv/bin/python -B acceptance_vs_amplitude.py
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.argv = sys.argv[:1]
import build_report as br  # noqa: E402
from onset_cause import amp, eig, pinn  # noqa: E402

CASES = [("K20_N1p0", "results_v2"), ("K20_N1p5", "results_v2"), ("K20_N2p0", "results_v2_fresh"),
         ("K05_N1p5", "results_v2"), ("K20_N2p5", "results_v2_fresh")]
BINS = [(0, 1e-4, "< 1e-4"), (1e-4, 1e-3, "1e-4…1e-3"), (1e-3, 1e-2, "1e-3…1e-2"), (1e-2, 10, "> 1e-2")]


def main():
    fk = json.load(open(br.VER/"integrator"/"data"/"fk_integrator.json"))
    for case, sub in CASES:
        te, se, pe, th = eig(case)
        t_int = fk[case]["onset"]["t"]
        tp, mp, _, _ = pinn(case, sub)
        d = json.load(open(br.DATA/"pinn_ramp"/case/sub/"diagnostics.json"))
        acc = [r for r in d if r.get("accepted")]
        t_sw = next(r["t0"] + 2 for r in acc if abs(r["t1"] - r["t0"] - 1) < 1e-9)
        ta, aa = amp(tp, mp, th["period"], t_sw - 120)
        print(f"\n{br.NAME[case]}: окна по 1 с с {t_sw:.1f} с; граница {th['t']:.1f} с; колебания у интегратора {t_int:.1f} с; "
              f"PINN дошёл до {tp[-1]:.1f} с")
        print("  группа | окон | неудачных попыток | функционал/допуск: медиана, макс | энергия, доля | "
              "макс. невязки (масса, энергия, импульс) | проверки | окно, с")
        groups = [("спокойные, 100 с до перехода", [r for r in acc if t_sw - 100 <= r["t1"] + 2 < t_sw], None)]
        for lo, hi, name in BINS:
            rows = []
            for r in acc:
                te_ = r["t1"] + 2
                if te_ < t_sw or te_ > min(t_int, tp[-1]):
                    continue
                if te_ > ta[-1]:
                    continue
                a_end = float(np.interp(te_, ta, aa))
                if lo <= a_end < hi:
                    rows.append(r)
            groups.append((f"после перехода, амплитуда {name}", rows, (lo, hi)))
        for name, rows, rng in groups:
            if not rows:
                print(f"  {name} | 0")
                continue
            t0s = {round(r["t0"], 6) for r in rows}
            failed = [x for x in d if not x.get("accepted") and round(x["t0"], 6) in t0s]
            lt = np.array([max(r["loss"], r["fresh_audit"]["loss"])/1e-7 for r in rows])
            parts = np.array([r["fresh_audit"]["parts"] for r in rows])
            share_e = np.median(0.5*parts[:, 1]/(2*parts[:, 0] + 0.5*parts[:, 1] + 20*parts[:, 2]))
            mx = np.array([r["fresh_audit"]["maximum"] for r in rows]).max(0)
            gates = all(r["fresh_audit"]["inside_tabulated_EOS"] and r["fresh_audit"]["forward_flow"] and
                        r["fresh_audit"]["wall_closure"]["valid"] for r in rows)
            lens = np.array([r["t1"] - r["t0"] for r in rows])
            print(f"  {name} | {len(rows)} | {len(failed)} | {np.median(lt):.2f}, {lt.max():.2f} | {share_e:.0%} | "
                  f"{mx[0]:.1e}, {mx[1]:.1e}, {mx[2]:.1e} | {'все пройдены' if gates else 'есть непройденные'} | "
                  f"{lens.min():.3g}–{lens.max():.3g}")


if __name__ == "__main__":
    main()
