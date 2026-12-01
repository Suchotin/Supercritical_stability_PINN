"""Рисунок к главе 3 (рабочий): диагностика обучения пяти расчётов K_out = 20 с трением Блазиуса.

Данные — только work/chapter3/verification/training/data/training_windows.npz (готовит
work/chapter3/verification/training/training_analysis.py по резервным копиям каталогов вывода
на cvh100: состояние старого раннера на 03.10.2026 18:29 МСК, совпадает со снимком 18:27,
по которому построено сравнение с расчётами ТЕМПА-СК, плюс 0,02–0,18 с).

Панели (по всем принятым окнам каждого расчёта):
  а — доля окон с контрольной невязкой L не больше x·10⁻⁷ (относительно исходного порога);
  б — то же относительно порога, действовавшего при приёмке окна (L/L_доп ≤ 1 по построению);
  в — доля окон длиной не больше Δt;
  г — доля принятого физического времени, покрытого окнами длиной не больше Δt.

Запуск:
    /Users/suchotin/pinn/.venv/bin/python scripts/fig_ch3_training.py
Результат: figures/chapter3/training_diagnostics.pdf и .png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"work"/"chapter3"/"verification"/"training"/"data"/"training_windows.npz"
OUT = ROOT/"figures"/"chapter3"

CASES = [("K20_N0p5", "0,5"), ("K20_N1p0", "1,0"), ("K20_N1p5", "1,5"), ("K20_N2p0", "2,0"), ("K20_N2p5", "2,5")]
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]  # как в fig_ch3_k20.py

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "font.size": 10,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.1,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": False,
})


def fmt_num(v, _=None):
    if v <= 0:
        return "0"
    e = int(np.floor(np.log10(v)+1e-9))
    m = v/10**e
    if abs(m-1) < 1e-6:
        if -2 <= e <= 2:
            return f"{v:g}".replace(".", ",")
        return f"$10^{{{e}}}$".replace("-", "−")
    return ""


comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))


def ecdf(x, w=None):
    order = np.argsort(x)
    x = np.asarray(x)[order]
    w = np.ones_like(x) if w is None else np.asarray(w)[order]
    c = np.cumsum(w)/np.sum(w)
    return np.r_[x[0], x], np.r_[0., c]


def main():
    z = np.load(DATA)
    fig, axes = plt.subplots(2, 2, figsize=(16.5/2.54, 12.0/2.54))
    (a, b), (c, d) = axes
    for (case, label), color in zip(CASES, RAMP):
        k = f"{case}__blasius__"
        L, tgt = z[k+"loss"], z[k+"target"]
        dt = z[k+"t1"]-z[k+"t0"]
        x, y = ecdf(L/1e-7)
        a.step(x, y, where="post", color=color, label=f"$N_{{SPC}}$ = {label} ({len(L)} окон)")
        x, y = ecdf(L/tgt)
        b.step(x, y, where="post", color=color)
        x, y = ecdf(dt)
        c.step(x, y, where="post", color=color)
        x, y = ecdf(dt, dt)
        d.step(x, y, where="post", color=color)
    a.axvline(1, color="0.3", lw=0.8, ls="--")
    a.text(1.2, 0.93, "порог\n10$^{−7}$", fontsize=9, color="0.3", va="top")
    b.axvline(0.4, color="0.3", lw=0.8, ls=":")
    b.text(0.385, 0.75, "0,4 — условие\nроста окна", fontsize=9, color="0.3", va="top", ha="right")
    for ax in (c, d):
        ax.axvline(0.0078125, color="0.3", lw=0.8, ls=":")
    c.text(0.016, 0.38, "минимальное окно\n0,0078 с (пунктир)", fontsize=9, color="0.3")
    a.set_xscale("log"); c.set_xscale("log"); d.set_xscale("log")
    a.set_xlim(0.05, 1e5); b.set_xlim(0.15, 1.02); c.set_xlim(5e-3, 12); d.set_xlim(5e-3, 12)
    a.set_xlabel("Контрольная невязка окна $L$ / 10$^{−7}$")
    b.set_xlabel("$L$ / порог, действовавший при приёмке окна")
    c.set_xlabel("Длина окна Δ$t$, с")
    d.set_xlabel("Длина окна Δ$t$, с")
    a.set_ylabel("Доля принятых окон")
    b.set_ylabel("Доля принятых окон")
    c.set_ylabel("Доля принятых окон")
    d.set_ylabel("Доля принятого времени")
    for ax, letter in zip([a, b, c, d], "абвг"):
        ax.set_ylim(0, 1.02)
        if ax is not b:
            ax.xaxis.set_major_locator(LogLocator(base=10, numticks=12))
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)*.1, numticks=12))
            ax.xaxis.set_major_formatter(FuncFormatter(fmt_num))
        ax.yaxis.set_major_formatter(comma)
        ax.grid(color="0.88", lw=0.5)
        ax.text(0.02, 0.97, letter, transform=ax.transAxes, va="top", ha="left", fontsize=11)
    b.xaxis.set_major_formatter(comma)
    handles, labels = a.get_legend_handles_labels()
    d.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.06, 0.97), fontsize=8.5, handlelength=1.6)
    fig.tight_layout(pad=0.4, h_pad=0.8, w_pad=1.0)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT/"training_diagnostics.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT/"training_diagnostics.png", dpi=200)
    print(OUT/"training_diagnostics.pdf")


if __name__ == "__main__":
    main()
