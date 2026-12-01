"""Карта устойчивости ТВС ВВЭР СКД (IAEA-TECDOC-1746, рис. 8.24 и 8.25) с русскими подписями.

Контуры взяты из векторной графики PDF (с. 307 файла, с. 294 документа), координаты
переведены в N_TPC, N_SPC по делениям осей исходного рисунка. Данные не оцифровываются
вручную и не изменяются.

Запуск из каталога thesis/:
    python work/presentation/relevance/make_vver_skd_map.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import FuncFormatter

SRC = Path("sources/S28_IAEA_TECDOC_1746_2014_SCWR_Heat_Transfer_and_Code_Testing.pdf")
OUT = Path("work/presentation/relevance")
PAGE = 306  # индекс страницы с рис. 8.24 и 8.25

BLUE = "#0055BB"    # акцентный цвет шаблона презентации
ORANGE = "#FF5000"  # второй акцентный цвет шаблона
INK = "#171616"

# Номера векторных объектов на странице: заливка, граница, рабочая область.
PANELS = {
    "a": dict(fill=31, line=32, area=33,
              y_ticks_pt=[370.1, 326.2, 282.0, 237.6, 193.4],
              y_ticks=[0.4, 0.8, 1.2, 1.6, 2.0], y_axis_pt=(370.1, 193.4)),
    "b": dict(fill=66, line=67, area=68,
              y_ticks_pt=[586.3, 539.0, 492.0, 444.7],
              y_ticks=[0.8, 1.2, 1.6, 2.0], y_axis_pt=(621.6, 444.7)),
}
X_PT = (168.5, 454.8)  # N_TPC = 2 и 4,5


def x_of(pt):
    return 2.0 + (np.asarray(pt) - X_PT[0]) / (X_PT[1] - X_PT[0]) * 2.5


def vertices(drawing):
    pts = [(it[1].x, it[1].y) for it in drawing["items"]]
    last = drawing["items"][-1][2]
    pts.append((last.x, last.y))
    return np.array(pts)


def panel_data(drawings, spec):
    k, b = np.polyfit(spec["y_ticks_pt"], spec["y_ticks"], 1)
    to_xy = lambda p: np.column_stack([x_of(p[:, 0]), k * p[:, 1] + b])
    area = to_xy(vertices(drawings[spec["area"]]))
    return dict(
        fill=to_xy(vertices(drawings[spec["fill"]])),
        line=to_xy(vertices(drawings[spec["line"]])),
        tpc_max=area[:, 0].max(),
        spc_min=area[:, 1].min(),
        ylim=tuple(k * y + b for y in spec["y_axis_pt"]),
        yticks=spec["y_ticks"],
    )


def comma(v, _):
    return f"{v:g}".replace(".", ",")


def draw(ax, data, title, fs=13, xlabel=True):
    x0, x1 = 2.0, 4.5
    y0, y1 = data["ylim"]
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)

    ax.add_patch(Polygon(data["fill"], closed=True, facecolor=ORANGE, alpha=0.22,
                         edgecolor="none", zorder=1))
    ax.plot(*data["line"].T, color=ORANGE, lw=2.2, zorder=4)

    area = Rectangle((x0, data["spc_min"]), data["tpc_max"] - x0, y1 - data["spc_min"],
                     facecolor=BLUE, alpha=0.10, edgecolor="none", zorder=2)
    ax.add_patch(area)
    ax.plot([x0, data["tpc_max"], data["tpc_max"]], [data["spc_min"], data["spc_min"], y1],
            color=BLUE, lw=2.6, zorder=5)

    # Пересечение рабочей области с областью неустойчивости.
    hit = Polygon(data["fill"], closed=True, facecolor=ORANGE, alpha=0.85,
                  edgecolor="white", hatch="///", lw=0, zorder=3)
    ax.add_patch(hit)
    hit.set_clip_path(Rectangle((x0, data["spc_min"]), data["tpc_max"] - x0,
                                y1 - data["spc_min"], transform=ax.transData))

    ax.text(2.08, y1 - 0.06, "Область рабочих\nпараметров ВВЭР СКД", va="top",
            fontsize=fs, color=BLUE, fontweight="bold", zorder=6)
    ax.text(2.25, 0.5 * (y0 + data["spc_min"]) + 0.05, "Устойчивое\nтечение",
            va="center", fontsize=fs, color=INK, zorder=6)
    ax.text(4.42, 0.5 * (y0 + data["spc_min"]) - 0.05, "Колебания\nволн\nплотности",
            ha="right", va="center", fontsize=fs, color=INK, zorder=6)

    ax.set_title(title, fontsize=fs + 1, color=INK, loc="left", pad=6)
    if xlabel:
        ax.set_xlabel(r"$N_{\mathrm{TPC}}$", fontsize=fs + 2)
    ax.set_ylabel(r"$N_{\mathrm{SPC}}$", fontsize=fs + 2)
    ax.xaxis.set_major_formatter(FuncFormatter(comma))
    ax.yaxis.set_major_formatter(FuncFormatter(comma))
    ax.set_xticks(np.arange(2.0, 4.51, 0.5))
    ax.set_yticks(data["yticks"])
    ax.tick_params(labelsize=fs - 1, colors="#444444")
    ax.grid(color="#d9d9d9", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color("#8a8a8a")


def main():
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["mathtext.fontset"] = "custom"
    plt.rcParams["mathtext.it"] = "Arial:italic"
    plt.rcParams["mathtext.rm"] = "Arial"
    plt.rcParams["hatch.linewidth"] = 1.2

    drawings = pymupdf.open(SRC)[PAGE].get_drawings()
    data = {key: panel_data(drawings, spec) for key, spec in PANELS.items()}
    for key, d in data.items():
        print(key, f"N_TPC <= {d['tpc_max']:.3f}, N_SPC >= {d['spc_min']:.3f}, "
                   f"ylim {d['ylim'][0]:.3f}..{d['ylim'][1]:.3f}")

    titles = ("а) исходный вариант", "б) с дросселированием на входе ТВС")
    # Две компоновки: панели рядом (для широкого слайда) и одна над другой (для колонки).
    for suffix, shape, size, fs in (("", (1, 2), (11.2, 3.9), 13), ("_vertical", (2, 1), (6.0, 6.1), 12)):
        fig, axes = plt.subplots(*shape, figsize=size, constrained_layout=True)
        for ax, key, title in zip(axes, "ab", titles):
            draw(ax, data[key], title, fs, xlabel=not (suffix and key == "a"))
        for ext in ("png", "svg"):
            fig.savefig(OUT / f"vver_skd_stability_map_ru{suffix}.{ext}", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
