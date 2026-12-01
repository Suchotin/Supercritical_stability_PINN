"""Местные период, инкремент и DR нейросетевого и численного решений в одни и те же моменты при увеличении мощности
(27.10.2026, для слайда «Преимущества и недостатки PINN»; в тексте ВКР чисел нет — там «совпадают», п. 3.5.2).

По циклам из rb_local.json (rb_local.py): после возникновения колебаний в нейросетевом решении берутся циклы обоих
решений с полуразмахом не меньше 10⁻⁴ % расхода квазистационарного режима (тот же порог, что у местных периода и
инкремента на рисунке rb_local); местные σ и P численного решения интерполируются к моментам циклов нейросетевого.
DR цикла = exp(σP). Отклонения Н−Ч в процентах: среднее и среднеквадратическое по циклам режима.

Запуск: /Users/suchotin/pinn/.venv/bin/python -B rb_local_pairs.py  ->  rb_local_pairs.json
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RF = HERE.parent/"chapter3/verification/report_fk"
THR = 1e-4   # % расхода


def main():
    d = json.loads((HERE/"rb_local.json").read_text())
    out = {}
    for c, r in d.items():
        z = np.load(RF/"data/dense"/f"dense_FK_{c}.npz")
        td, md = z["t"], z["mdot"]

        def good(rows):
            rows = sorted([x for x in rows if x["t"] >= r["on_pinn"] and x["amp"] > 0], key=lambda x: x["t"])
            return [x for x in rows if 100*x["amp"]/np.interp(x["t"], td, md) >= THR]
        p, n = good(r["pinn"]), good(r["num"])
        tn = np.array([x["t"] for x in n])
        pr = [x for x in p if len(n) >= 2 and tn[0] <= x["t"] <= tn[-1]]
        if not pr:
            out[c] = dict(pairs=0)
            continue
        tp = np.array([x["t"] for x in pr])
        sp, pp = np.array([x["sigma"] for x in pr]), np.array([x["period"] for x in pr])
        s_n = np.interp(tp, tn, [x["sigma"] for x in n])
        p_n = np.interp(tp, tn, [x["period"] for x in n])
        dev = dict(period=100*(pp/p_n - 1), sigma=100*(sp/s_n - 1), dr=100*(np.exp(sp*pp - s_n*p_n) - 1))
        out[c] = dict(pairs=len(pr), **{f"{k}_mean": float(v.mean()) for k, v in dev.items()},
                      **{f"{k}_rms": float(np.sqrt((v**2).mean())) for k, v in dev.items()})
        print(f"{c}: пар {len(pr)}; " + ", ".join(f"{k} {v.mean():+.2f} ± {np.sqrt((v**2).mean()):.2f} %"
                                                    for k, v in dev.items()))
    (HERE/"rb_local_pairs.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
