"""Рисунок 1 слайда «Актуальность, научная и практическая значимость»: результат нейросетевого метода.

а) массовый расход на входе при увеличении мощности на всём интервале расчёта, K_out = 20, N_SPC = 1,5
   (те же данные, что рисунок 9 отчёта по практике и рисунки главы 6 ВКР); стрелка t_on — возникновение колебаний;
б) нарастающие колебания при постоянной мощности, K_out = 20, N_SPC = 0,5, мощность момента 2410,5 с
   (рисунок 6.1, б ВКР; там отклонение от стационарного расхода, здесь сам расход).
Обозначения — как в варианте, который автор выбрал 13.10.2026 (заголовки полей формулами, легенда G_in^числ и
G_in^PINN), но заголовки в одну строку; расшифровка — в подписи рисунка на слайде (build_significance_slide.py).

Данные читаются функциями integ(), pinn(), _fixed() из thesis/scripts/fig_ch3_rb.py, каталог thesis не изменяется.
Шрифт Arial и цвета — как у рисунка карты устойчивости (relevance/make_vver_skd_map.py), стили кривых — как в ВКР:
численное решение — сплошная чёрная, нейросетевое — штриховая синяя.

Запуск из каталога thesis/:
    /Users/suchotin/pinn/.venv/bin/python -B work/presentation/significance/make_pinn_result_figure.py
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
THESIS = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(THESIS/"scripts"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import fig_ch3_rb as rb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402

OUT = Path(__file__).resolve().parent
INK = "#171616"
GRAY = "#404040"
NUM = dict(color="#000000", ls="-", lw=1.6)
PINN = dict(color="#0072B2", ls=(0, (5, 2.5)), lw=2.0)
SIZE = (5.45, 4.45)   # дюймы; на слайде ширина 5,35 дюйма, под рисунком остаётся место для подписи
FS = 12


def comma(nd):
    return FuncFormatter(lambda v, _: f"{v:.{nd}f}".replace(".", ",").replace("-", "−"))


def style(ax, xt, yt, xnd, ynd, xlabel, ylabel):
    ax.set_xlim(xt[0], xt[-1])
    ax.set_ylim(yt[0], yt[-1])
    ax.xaxis.set_major_locator(FixedLocator(xt))
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.xaxis.set_major_formatter(comma(xnd))
    ax.yaxis.set_major_formatter(comma(ynd))
    ax.set_xlabel(xlabel, fontsize=FS + 1, color=INK, labelpad=2)
    ax.set_ylabel(ylabel, fontsize=FS + 1, color=INK, labelpad=4)
    ax.tick_params(labelsize=FS - 1, colors=GRAY, direction="in", top=True, right=True)
    ax.grid(color="#d9d9d9", lw=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color("#8a8a8a")


def panel_title(ax, text):
    ax.set_title(text, loc="left", fontsize=FS, color=INK, pad=5)


def main():
    plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                         "mathtext.it": "Arial:italic", "axes.unicode_minus": True})
    fig, (a, b) = plt.subplots(2, 1, figsize=SIZE, constrained_layout=True)
    ylab = r"$G_{\mathrm{in}}$, кг/с"

    # а — увеличение мощности, весь интервал расчёта
    c = "K20_N1p5"
    tn, gn = rb.integ(c, 128)
    tp, gp = rb.pinn(c)
    a.plot(tn, gn, **NUM)
    a.plot(tp, gp, **PINN)
    style(a, np.arange(0, 1201, 200), np.arange(0, 0.1001, 0.02), 0, 2, r"$t$, с", ylab)
    panel_title(a, r"а) $d\dot Q/dt>0$, $K_{\mathrm{out}}=20$, $N_{\mathrm{SPC}}=1{,}5$")
    on = rb.TAB["pinn_ramp"]["rows"][c]["on_t"]
    a.annotate(r"$t_{\mathrm{on}}$", xy=(on - 8, np.interp(on, tp, gp) + 0.004), xytext=(805, 0.085),
               fontsize=FS + 1, color=INK, ha="center", va="top",
               arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.0, shrinkA=2, shrinkB=2))

    # б — постоянная мощность, нарастающие колебания
    c = "K20_N0p5"
    tn, yn, tp, yp, m = rb._fixed(c, "2410")
    gs = m["steady_mdot"]
    tmax = 12.0
    kn, kp = tn <= tmax + 1e-9, tp <= tmax + 1e-9
    b.plot(tn[kn], gs*(1 + yn[kn]), **NUM)
    b.plot(tp[kp], gs*(1 + yp[kp]), **PINN)
    lo, hi = 0.005*np.floor(gs*0.85/0.005), 0.005*np.ceil(gs*1.15/0.005)
    style(b, np.arange(0, 12.01, 2), np.arange(lo, hi + 1e-9, 0.005), 0, 3, r"$t$, с", ylab)
    panel_title(b, r"б) $\dot Q=\dot Q_{\mathrm{s}}$, $t\geq t_{\mathrm{p}}$, $K_{\mathrm{out}}=20$, "
                   r"$N_{\mathrm{SPC}}=0{,}5$")

    h = [Line2D([], [], **NUM), Line2D([], [], **PINN)]
    fig.legend(h, [r"$G_{\mathrm{in}}^{\mathrm{числ}}$", r"$G_{\mathrm{in}}^{\mathrm{PINN}}$"],
               loc="outside lower center", ncol=2, fontsize=FS, frameon=False, handlelength=3.0, columnspacing=1.6)
    for ext in ("png", "svg"):
        fig.savefig(OUT/f"pinn_result.{ext}", dpi=300)
    plt.close(fig)
    print("steady G =", round(gs, 5), "kg/s; y-range", lo, hi, "; t_on (нейросетевое решение)", on, "s")


if __name__ == "__main__":
    main()
