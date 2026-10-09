"""Publication figures for the cold-start TEMPA-SC / PINN comparison.

Uses only recorded TEMPA-SC samples and accepted neural traces.  Run from this
directory; outputs are written to ``paper_figures`` in PNG, PDF and SVG.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

from v13_physics_base import load_v13


OUT = Path("paper_figures")
OUT.mkdir(exist_ok=True)

COLORS = {"tempa": "#252525", "one": "#1676b9", "half": "#d95f02"}


def clean_trace(filename):
    """Keep only the newest branch after a restart rollback."""
    rows = []
    for row in np.load(filename)["trace"]:
        while rows and rows[-1][0] >= row[0] - 1e-8:
            rows.pop()
        rows.append(row)
    trace = np.asarray(rows)
    return trace[:, 0] + 2.0, trace[:, 1], trace[:, 2]


def save(fig, stem):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def comparison_figures():
    ns = load_v13()
    forcing = ns["forcing"]
    tempa = (forcing.time, forcing.flow_in, forcing.flow_out)
    one = clean_trace("cold_full_main.npz")
    half = clean_trace("cold_full_refined.npz")
    series = [
        (tempa, "TEMPA SC (исходный ряд)", COLORS["tempa"], "--", 1.45),
        (one, "PINN, окно 1 с", COLORS["one"], "-", 1.55),
        (half, "PINN, окно 0,5 с", COLORS["half"], (0, (5, 2)), 1.55),
    ]

    def draw(xlim, stem, title):
        fig, axes = plt.subplots(2, 1, figsize=(7.15, 5.0), sharex=True,
                                 constrained_layout=True)
        for idx, (ax, name) in enumerate(zip(axes, ("Входной расход", "Выходной расход")), 1):
            for values, label, color, ls, lw in series:
                t, gin, gout = values
                y = (gin, gout)[idx - 1]
                mask = (t >= xlim[0]) & (t <= xlim[1])
                ax.plot(t[mask], y[mask], label=label, color=color,
                        linestyle=ls, linewidth=lw)
            ax.set_ylabel("Расход, кг/с")
            ax.set_title(name, loc="left", fontsize=10, fontweight="bold")
            ax.grid(color="#d5dbe3", linewidth=.55)
            ax.set_xlim(*xlim)
        axes[0].legend(loc="best", frameon=True, framealpha=.94, fontsize=8.2)
        axes[-1].set_xlabel("Время по шкале TEMPA SC, с")
        fig.suptitle(title, fontsize=12, fontweight="bold")
        save(fig, stem)

    draw((2, 1800.5), "fig1_tempa_pinn_full", "Холодный старт: TEMPA SC и два PINN-прогона")
    draw((1748, 1800.5), "fig2_tempa_pinn_onset", "Рост колебаний вблизи неустойчивости")


def rounded(ax, xy, wh, text, face="#ffffff", edge="#476b8e", fontsize=8.2, weight="normal"):
    box = FancyBboxPatch(xy, *wh, boxstyle="round,pad=0.012,rounding_size=0.014",
                         facecolor=face, edgecolor=edge, linewidth=1.1)
    ax.add_patch(box)
    ax.text(xy[0] + wh[0] / 2, xy[1] + wh[1] / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=weight, linespacing=1.2)
    return box


def arrow(ax, start, end, color="#34495e", style="-|>", dashed=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=10,
                                 linewidth=1.05, color=color,
                                 linestyle="--" if dashed else "-"))


def architecture_figure():
    fig, ax = plt.subplots(figsize=(12.5, 6.35))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    # Time-marching panel.
    ax.add_patch(Rectangle((.35, 1.15), 1.2, 5.95, facecolor="#f6f8fb",
                           edgecolor="#476b8e", linewidth=1.1))
    for y, label, fill in [(5.25, "замороженный\nпрефикс", "#dbe8f5"),
                           (3.25, "окно k\nΔt = 1 с", "#dbe8f5"),
                           (1.25, "окно k\nΔt = 0,5 с", "#fce4d2")]:
        ax.add_patch(Rectangle((.36, y), 1.18, 1.6, facecolor=fill, edgecolor="none"))
        ax.text(.95, y + .8, label, ha="center", va="center", fontsize=8.4, fontweight="bold")
    ax.text(.95, 7.5, "Последовательное\nобучение", ha="center", va="center", fontsize=9.2, fontweight="bold")
    arrow(ax, (1.58, 4.05), (2.2, 4.05))

    rounded(ax, (2.25, 3.35), (1.65, 1.35), "Входы\n z,  s=(t−tₖ)/Δt\n контекст: h, ρ, χ", "#fff8e5", "#bf812d", 8.6, "bold")
    arrow(ax, (3.92, 4.02), (4.55, 4.02))

    # Separable neural branches.
    rounded(ax, (4.6, 4.9), (2.25, 1.1), "Пространственная ветвь\n4 → 16 → 16 → 2×8\nTanh", "#e5f1fb", "#2877ad", 8.5, "bold")
    rounded(ax, (4.6, 2.0), (2.25, 1.1), "Временная ветвь\n1 → 8 → 8 → 8\nTanh", "#e5f1fb", "#2877ad", 8.5, "bold")
    arrow(ax, (3.92, 4.24), (4.55, 5.35))
    arrow(ax, (3.92, 3.78), (4.55, 2.55))
    rounded(ax, (7.45, 3.35), (1.55, 1.35), "Ранговое\nпроизведение\nrank = 8", "#edf4ea", "#5d8b4e", 8.6, "bold")
    arrow(ax, (6.87, 5.35), (7.4, 4.35))
    arrow(ax, (6.87, 2.55), (7.4, 3.65))
    rounded(ax, (9.55, 3.35), (1.65, 1.35), "Поправка\nΔG, Δh", "#fce4d2", "#c35c16", 8.8, "bold")
    arrow(ax, (9.02, 4.02), (9.5, 4.02))

    rounded(ax, (11.7, 3.35), (1.7, 1.35), "Поля\nG(z,t), h(z,t)\nπ(z,t)", "#e8e1f3", "#775aa5", 8.7, "bold")
    arrow(ax, (11.22, 4.02), (11.65, 4.02))
    ax.text(10.4, 5.05, "yₖ(z,t) = y₍<k₎(z) + Δt·s·Δyθ", ha="center", fontsize=8.4, color="#714c1f")

    # Physics / optimization panel.
    rounded(ax, (14.05, 5.65), (1.55, 1.05), "Автодиффе-\nренцирование", "#f3f3f3", "#555555", 8.1, "bold")
    arrow(ax, (13.42, 4.62), (14.45, 5.58))
    rounded(ax, (13.75, 3.35), (1.95, 1.25), "Физический loss\n2Lₘ + 0,5Lₑ + 20Lₚ\n+ IC + BC", "#f7e4e8", "#a34a5b", 8.2, "bold")
    arrow(ax, (14.8, 5.62), (14.8, 4.65))
    ax.text(14.72, 2.65, "масса · энергия ·\nинтегральный импульс\nΔp = const, hᵢₙ = const", ha="center", va="center", fontsize=7.8)
    rounded(ax, (13.8, .95), (1.85, .95), "Adam → L-BFGS\nпорог 10⁻⁸", "#e9f0df", "#5d8b4e", 8.5, "bold")
    arrow(ax, (14.75, 3.3), (14.75, 1.98))
    arrow(ax, (13.8, 1.42), (9.0, 1.42), color="#5d8b4e", dashed=True)
    arrow(ax, (9.0, 1.42), (9.0, 3.3), color="#5d8b4e", dashed=True)

    ax.text(8, 7.75, "Архитектура и обучение PINN для холодной рампы TEMPA SC",
            ha="center", fontsize=14, fontweight="bold")
    ax.text(8, .25, "Каждое принятое окно сохраняется как точный замороженный префикс для следующего окна; TEMPA SC не используется как обучающая траектория.",
            ha="center", fontsize=8.5, color="#424242")
    save(fig, "fig3_pinn_training_architecture")


if __name__ == "__main__":
    comparison_figures()
    architecture_figure()
    print(f"Written figures to {OUT.resolve()}")
