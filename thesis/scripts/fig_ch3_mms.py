"""Рисунок к верификации невязок методом изготовленных решений (MMS): ошибка в зависимости от шага.

Данные берутся только из work/chapter3/verification/mms/mms_errors.csv; их готовит
Supercritical_stability_PINN/verification_mms_20261004/run_mms.py (см. report.md там же).
  (а) невязка дискретной модели на изготовленном решении минус источник, норма L∞:
      по всем КО, без первого КО, интегральное уравнение импульса;
  (б) та же ошибка, осреднённая по 32 фиксированным объёмам (потоковая форма), и ошибка
      решения стационарной задачи с источником (Ньютон), норма L∞.

Запуск:
    /Users/suchotin/pinn/.venv/bin/python scripts/fig_ch3_mms.py
Результат: figures/chapter3/mms_order.pdf и mms_order.png.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "work" / "chapter3" / "verification" / "mms" / "mms_errors.csv"
OUT = ROOT / "figures" / "chapter3"
C_MASS, C_EN, C_MOM = "#2a78d6", "#d4543a", "black"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "font.size": 10,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.0,
    "lines.markersize": 4.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": False,
})


def load():
    rows = list(csv.DictReader(DATA.open()))
    table = {}
    for r in rows:
        key = (r["test"], r["equation"], r["quantity"], r["norm"])
        table.setdefault(key, []).append((float(r["dz"]), float(r["error"])))
    return {k: np.array(sorted(v, reverse=True)) for k, v in table.items()}


def reference(ax, dz, anchor, label):
    """Прямая наклона 1 через точку anchor на самом мелком шаге (для глаза)."""
    ax.plot(dz, anchor * dz / dz[-1], color="0.55", lw=0.7, ls=(0, (1, 1)), label=label, zorder=1)


def axes_style(ax, dz):
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(dz)
    ax.set_xticklabels([f"1/{round(1 / d)}" for d in dz])
    ax.minorticks_off()
    ax.set_xlabel(r"шаг $\Delta z = 1/N$ (безразмерный)")
    ax.grid(color="0.88", lw=0.5, which="both")
    ax.invert_xaxis()


def main():
    t = load()
    dz = t[("residual", "mass", "all_cv", "Linf")][:, 0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(17 / 2.54, 10.5 / 2.54), constrained_layout=True)

    for eq, color, marker, name in [("mass", C_MASS, "o", "масса"), ("energy", C_EN, "s", "энергия")]:
        all_cv = t[("residual", eq, "all_cv", "Linf")]
        inner = t[("residual", eq, "interior_cv", "Linf")]
        a.plot(all_cv[:, 0], all_cv[:, 1], ls="--", marker=marker, mfc="white", color=color,
               label=f"{name}: все КО")
        a.plot(inner[:, 0], inner[:, 1], ls="-", marker=marker, color=color,
               label=f"{name}: без первого КО")
    mom = t[("residual", "momentum", "integral", "Linf")]
    a.plot(mom[:, 0], mom[:, 1], ls="-", marker="D", color=C_MOM, label="импульс (интегральное)")
    reference(a, dz, 0.5 * mom[-1, 1], "наклон 1")
    a.set_ylabel(r"$\max|R_h-Q_{\mathrm{m}}|$ (нормированные единицы)")
    a.set_title("а) невязка минус источник", fontsize=10)
    axes_style(a, dz)
    a.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=2.6)

    for eq, color, marker, name in [("mass", C_MASS, "^", "масса"), ("energy", C_EN, "v", "энергия")]:
        avg = t[("residual", eq, "coarse32_average", "Linf")]
        b.plot(avg[:, 0], avg[:, 1], ls=":", marker=marker, color=color,
               label=f"{name}: среднее по 32 объёмам")
    for var, color, marker, name in [("G", C_MASS, "o", r"решение: $G^*$"),
                                     ("h", C_EN, "s", r"решение: $h^*$")]:
        sol = t[("steady_solution", var, "all_cv", "Linf")]
        b.plot(sol[:, 0], sol[:, 1], ls="-", marker=marker, color=color, mfc="white", label=name)
    gin = t[("steady_solution", "G_in", "inlet_flux", "abs")]
    b.plot(gin[:, 0], gin[:, 1], ls="-", marker="D", color=C_MOM, mfc="white", label=r"решение: $G^*_{\mathrm{in}}$")
    reference(b, dz, 0.5 * gin[-1, 1], "наклон 1")
    b.set_ylabel(r"ошибка, норма $L_\infty$")
    b.set_title("б) потоковая форма и ошибка решения", fontsize=10)
    axes_style(b, dz)
    b.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=2.6)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "mms_order.pdf")
    fig.savefig(OUT / "mms_order.png", dpi=200)
    print("saved", OUT / "mms_order.pdf", OUT / "mms_order.png")


if __name__ == "__main__":
    main()
