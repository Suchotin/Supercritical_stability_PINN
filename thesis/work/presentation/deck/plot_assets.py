"""Рисунки для слайдов 4–13 презентации (первая версия 14.10.2026): карты устойчивости ТВС ВВЭР СКД, вырезки
рисунков из статей и графики результатов.

- map_vver_skd — карта TECDOC-1746 (рис. 8.24, 8.25) «один в один», как на рисунке 2 отчёта по практике, но с русскими
  подписями и полями друг над другом (просьба автора 14.10.2026). Контуры берутся из векторной графики PDF функциями
  relevance/make_vver_skd_map.py, данные не изменяются; оформление — как в оригинале: серая заливка области
  неустойчивого течения, тонкая граница, жирная линия области рабочих параметров, сетка, Times New Roman.
- src_raissi_burgers, src_krishnapriyan_convection, src_chen_collapse — рисунки статей без перерисовки (рамки — из
  конспектов work/digests S01, S07; рисунок Chen et al. — тот же, что в ВКР).
- res_tempa, res_fixed, res_ramp — графики результатов по данным глав 5 и 6 ВКР (функции thesis/scripts/fig_ch3_rb.py,
  оформление vkr_style), по четыре поля, чтобы на слайде хватало кегля.

Запуск из каталога deck/:  /Users/suchotin/pinn/.venv/bin/python -B plot_assets.py [имя ...]
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
THESIS = HERE.parents[2]
sys.path.insert(0, str(THESIS/"scripts"))
sys.path.insert(0, str(HERE.parent/"relevance"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import fig_ch3_rb as rb  # noqa: E402
import make_vver_skd_map as vmap  # noqa: E402
import pymupdf  # noqa: E402
from PIL import Image  # noqa: E402
from vkr_style import *  # noqa: E402,F401,F403
from matplotlib.patches import Polygon  # noqa: E402

OUT = HERE/"assets"
SOURCES = THESIS/"sources"
DPI = 300


def save(fig, name):
    fig.savefig(OUT/f"{name}.png", dpi=DPI)
    w, h = fig.get_size_inches()
    plt.close(fig)
    record(name, w, h)


def record(name, w, h):
    f = OUT/"sizes.json"
    sizes = json.loads(f.read_text()) if f.exists() else {}
    sizes[name] = [round(float(w), 4), round(float(h), 4)]
    f.write_text(json.dumps(sizes, indent=1, ensure_ascii=False))
    print(f"{name}: {w:.2f} x {h:.2f} дюйма")


# ------------------------------------------------------------------------------------------ карта ВВЭР СКД
def map_vver_skd():
    vmap.SRC = SOURCES/vmap.SRC.name
    drawings = pymupdf.open(vmap.SRC)[vmap.PAGE].get_drawings()
    data = {k: vmap.panel_data(drawings, spec) for k, spec in vmap.PANELS.items()}
    labels = {   # положения подписей — как на исходном рисунке; фон подписи закрывает сетку, как в оригинале
        "a": [((2.95, 1.66), "Область рабочих\nпараметров ВВЭР СКД", "white"),
              ((2.47, 1.16), "Область устойчивого\nтечения теплоносителя", "white"),
              ((3.92, 0.97), "Область неустойчивого\nтечения теплоносителя", "#B3B3B3")],
        "b": [((2.85, 1.64), "Область рабочих\nпараметров ВВЭР СКД", "white"),
              ((2.52, 1.0), "Область устойчивого\nтечения теплоносителя", "white"),
              ((3.98, 1.07), "Область неустойчивого\nтечения теплоносителя", "#B3B3B3")],
    }
    fig, axes = plt.subplots(2, 1, figsize=(5.3, 5.05))
    for i, (ax, key) in enumerate(zip(axes, "ab")):
        d = data[key]
        x0, x1 = 2.0, 4.5
        y0, y1 = d["ylim"]
        ax.add_patch(Polygon(d["fill"], closed=True, facecolor="#B3B3B3", edgecolor="none", zorder=1))
        ax.plot(*d["line"].T, color="k", lw=0.9, zorder=3)
        ax.plot([x0, d["tpc_max"], d["tpc_max"]], [d["spc_min"], d["spc_min"], y1], color="k", lw=2.0, zorder=4)
        for (x, y), text, bg in labels[key]:
            ax.text(x, y, text, ha="center", va="center", fontsize=10.5, zorder=5, linespacing=1.05,
                    bbox=dict(facecolor=bg, edgecolor="none", pad=1.5))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_xticks(np.arange(2.0, 4.51, 0.5))
        ax.set_yticks(d["yticks"])
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.25))
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.2))
        ax.grid(True, which="major", color="0.2", lw=0.5)
        ax.set_axisbelow(False)
        ax.tick_params(labelsize=10.5)
        ax.set_xlabel(r"$N_{\mathrm{TPC}}$", fontsize=12, labelpad=1)
        ax.set_ylabel(r"$N_{\mathrm{SPC}}$", fontsize=12, labelpad=2)
        panel_letter(ax, i)
    save(fig, "map_vver_skd")


# ------------------------------------------------------------------------------------- рисунки из статей
def trim(name, dpi=DPI, pad=12):
    """Обрезать белые поля PNG (рамки конспектов захватывают поля страницы) и записать размер."""
    im = Image.open(OUT/f"{name}.png").convert("RGB")
    mask = Image.eval(im.convert("L"), lambda v: 255 if v < 245 else 0)
    x0, y0, x1, y1 = mask.getbbox()
    im = im.crop((max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, im.width), min(y1 + pad, im.height)))
    im.save(OUT/f"{name}.png")
    record(name, im.width/dpi, im.height/dpi)


def crop_pdf(pdf, page, box, name):
    doc = pymupdf.open(SOURCES/pdf)
    clip = pymupdf.Rect(*box)
    doc[page].get_pixmap(dpi=DPI, clip=clip).save(OUT/f"{name}.png")
    trim(name)


def src_raissi_burgers():
    crop_pdf("S01_Raissi_2019_PINN_Journal.pdf", 13, (104, 50, 436, 285), "src_raissi_burgers")


def src_krishnapriyan_convection():
    # панели (b) точное решение и (c) решение PINN рисунка 1 (рамка конспекта S07 без панели (a))
    crop_pdf("S07_Krishnapriyan_2021_Failure_Modes_arXiv_2109.01050v2.pdf", 4, (255, 66, 546, 191),
             "src_krishnapriyan_convection")


def src_chen_collapse():
    # панели (a) и (c) рисунка Chen et al. (тот же файл, что в ВКР и отчёте): PINN на всём интервале и FT-PINN
    im = Image.open("/Users/suchotin/pinn/practice_report/figures/src_chen_collapse.png").convert("RGB")
    a, c = im.crop((0, 0, im.width, 770)), im.crop((0, 1650, im.width, im.height))
    out = Image.new("RGB", (im.width, a.height + c.height + 40), "white")
    out.paste(a, (0, 0))
    out.paste(c, (0, a.height + 40))
    out.save(OUT/"src_chen_collapse.png")
    trim("src_chen_collapse")


# ------------------------------------------------------------------------------------------- результаты
def _onset_marks(ax, t0, key, t, m, ms=6):
    if t0:
        st = (dict(ms=ms - 1.5, color="k", mfc="k", zorder=6) if key == "num"
              else dict(ms=ms + 1.0, color=ENTITY[key]["color"], mfc="white", mew=1.1, zorder=5))
        ax.plot([t0], [np.interp(t0, t, m)], marker="o", ls="none", **st)


def res_tempa():
    """Расход на входе при возникновении колебаний: численное решение на 61 объёме и расчёты по программе ТЕМПА-СК."""
    T = rb.TAB["tempa"]["rows"]
    cases = ["K20_N1p5", "K20_N2p5", "K10_N1p5", "K05_N1p5"]
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.9))
    for i, (ax, c) in enumerate(zip(axes.ravel(), cases)):
        tn, mn = rb.integ(c, 61)
        tt, mt = rb.TZ[f"{c}__t"], rb.TZ[f"{c}__m_in"]
        on_n, on_t = T[c]["on_t_num"], T[c]["on_t_T"]
        a = 10*np.floor((min(on_n, on_t) - 50)/10)
        b = max(tn[-1], tt[-1])
        for t, m, key in ((tn, mn, "num"), (tt, mt, "tempa")):
            k = (t >= a) & (t <= b)
            ax.plot(t[k], m[k], **dict(ENTITY[key], lw=1.2))
        _onset_marks(ax, on_n, "num", tn, mn)
        _onset_marks(ax, on_t, "tempa", tt, mt)
        step = rb.nice_step(b - a, max_labels=4)
        fixed_ticks(ax, "x", step*np.floor(a/step), step*np.ceil(b/step), step)
        fixed_ticks(ax, "y", 0, 0.12, 0.04)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        axis_quantity(ax, "y", r"$G_{\mathrm{in}}$", "кг/с", decimals=2)
        rb.corner(ax, i, rb.reg_text(c, both=True))
    h = [line("num", lw=1.2), line("tempa", lw=1.2),
         mpl.lines.Line2D([], [], marker="o", color="k", ls="none", ms=4.5),
         mpl.lines.Line2D([], [], marker="o", color=ENTITY["tempa"]["color"], mfc="white", mew=1.1, ls="none", ms=7)]
    legend_below(fig, h, ["численное решение, 61 объём", "расчёт по программе ТЕМПА-СК",
                          r"$t_{\mathrm{on}}$, численное решение", r"$t_{\mathrm{on}}$, ТЕМПА-СК"], ncol=2)
    save(fig, "res_tempa")


def res_fixed():
    """Колебания при постоянной мощности: затухание, развитые нелинейные колебания, малые возмущения, отклонения."""
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.9))
    for ax, (c, tag, lo, hi, step, tmax), i in zip(axes.ravel()[:2], [("K02_N1p5", "3259", -1.2, 1.2, 0.4, 10),   # 28.10: размах −1,18…+1,01 %
                                                                       ("K20_N2p0", "1760", -10, 10, 5, 12)], (0, 1)):
        tn, yn, tp, yp, m = rb._fixed(c, tag)
        k1, k2 = tn <= tmax + 1e-9, tp <= tmax + 1e-9
        ax.plot(tn[k1], 100*yn[k1], **dict(ENTITY["num"], lw=1.3))
        ax.plot(tp[k2], 100*yp[k2], **dict(ENTITY["pinn"], lw=1.3))
        fixed_ticks(ax, "x", 0, tmax, 2)
        fixed_ticks(ax, "y", lo, hi, step)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        axis_quantity(ax, "y", r"$\delta_{\mathrm{ст}}$", "%")
        panel_letter(ax, i)
    ax = axes[1, 0]
    f = np.load(rb.DATA/"fixed"/"FK_K20_N1p5_960_n128.npz", allow_pickle=True)
    m = json.loads(str(f["meta"]))
    tc, ym = rb._envelope(f["tau"], np.abs(f["mdot_in"]/m["steady_mdot"] - 1)*1e-2*100, 1.0)
    ax.plot(tc, ym, **dict(ENTITY["num"], lw=1.3))
    z = np.load(rb.V5/"fixed"/"K20_N1p5_960_small"/"state_trace.npz")
    tp, ix = np.unique(np.round(z["t"], 9), return_index=True)
    tc, ym = rb._envelope(tp, np.abs(z["Gin"][ix]*m["K_FLOW"]/m["steady_mdot"] - 1)*100, 1.0)
    ax.plot(tc, ym, **dict(ENTITY["pinn"], lw=1.3))
    fixed_ticks(ax, "x", 0, 60, 20)
    log_ticks(ax, "y", -4, -1)
    axis_quantity(ax, "x", "$t$", "с", decimals=0)
    axis_quantity(ax, "y", r"$|\delta_{\mathrm{ст}}|$", "%")
    panel_letter(ax, 2)
    ax = axes[1, 1]
    xs, Ep, Ed = [], [], []
    for r in rb.TAB["fixed"]["rows"].values():
        if "E_P" in r:
            xs.append(r["DR_num"])
            Ep.append(r["E_P"])
            Ed.append(r["E_DR"])
    ax.axhline(0, **AUX)
    ax.plot(xs, Ep, ls="none", marker="o", mfc="white", color="#0072B2")
    ax.plot(xs, Ed, ls="none", marker="s", mfc="#D55E00", color="#D55E00")
    ax.set_xscale("log")
    ax.set_xlim(0.15, 3.5)
    fixed_ticks(ax, "y", -3, 3, 1)
    axis_quantity(ax, "x", r"$\mathrm{DR}$")
    ax.xaxis.set_major_locator(ticker.FixedLocator([0.2, 0.5, 1, 2, 3]))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, p: f"{v:g}".replace(".", ",")))
    axis_quantity(ax, "y", r"$E$", "%")
    panel_letter(ax, 3)
    h = [line("num", lw=1.3), line("pinn", lw=1.3),
         mpl.lines.Line2D([], [], ls="none", marker="o", mfc="white", color="#0072B2"),
         mpl.lines.Line2D([], [], ls="none", marker="s", mfc="#D55E00", color="#D55E00")]
    legend_below(fig, h, ["численное решение", "нейросетевое решение", r"$E$ для периода $P$",
                          r"$E$ для $\mathrm{DR}$"], ncol=2)
    save(fig, "res_fixed")


def res_ramp():
    """Расход на входе при возникновении колебаний в численном и нейросетевом решениях при увеличении мощности."""
    rows = rb.TAB["pinn_ramp"]["rows"]
    cases = ["K20_N1p0", "K20_N2p0", "K10_N1p5", "K20_N0p5"]
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.9))
    for i, (ax, c) in enumerate(zip(axes.ravel(), cases)):
        tn, mn = rb.integ(c, 128)
        tp, mp = rb.pinn(c)
        on_n = rows[c].get("on_t_num")
        on_p = rows[c].get("on_t") if rows[c].get("both") else None
        a = 10*np.floor((min(on_n, on_p or on_n) - 50)/10)
        b = max(tn[-1], tp[-1])
        step = rb.nice_step(b - a, max_labels=4)
        a = step*np.floor(a/step)
        for t, m, key in ((tn, mn, "num"), (tp, mp, "pinn")):
            k = (t >= a) & (t <= b)
            ax.plot(t[k], m[k], **dict(ENTITY[key], lw=1.2))
        _onset_marks(ax, on_n, "num", tn, mn)
        _onset_marks(ax, on_p, "pinn", tp, mp)
        fixed_ticks(ax, "x", a, step*np.ceil(b/step), step)
        fixed_ticks(ax, "y", 0, 0.12, 0.04)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        axis_quantity(ax, "y", r"$G_{\mathrm{in}}$", "кг/с", decimals=2)
        rb.corner(ax, i, rb.reg_text(c, both=True))
    h = [line("num", lw=1.2), line("pinn", lw=1.2),
         mpl.lines.Line2D([], [], marker="o", color="k", ls="none", ms=4.5),
         mpl.lines.Line2D([], [], marker="o", color=ENTITY["pinn"]["color"], mfc="white", mew=1.1, ls="none", ms=7)]
    legend_below(fig, h, ["численное решение, 128 объёмов", "нейросетевое решение",
                          r"$t_{\mathrm{on}}$, численное решение", r"$t_{\mathrm{on}}$, нейросетевое решение"], ncol=2)
    save(fig, "res_ramp")


def res_all():
    """Расход на входе на всём интервале расчёта во всех восьми режимах — численное (128 объёмов) и нейросетевое
    решения (просьба автора 25.10.2026: «график всех режимов с полным временным интервалом расчётов»). Данные — те же,
    что у res_ramp (fig_ch3_rb.integ, fig_ch3_rb.pinn); подписи полей — внизу слева, где нет кривых."""
    rows = rb.TAB["pinn_ramp"]["rows"]
    fig, axes = plt.subplots(2, 4, figsize=(12.4, 4.75), sharey=True)
    for i, (ax, (c, _, _)) in enumerate(zip(axes.ravel(), rb.CASES)):
        tn, mn = rb.integ(c, 128)
        tp, mp = rb.pinn(c)
        for t, m, key in ((tn, mn, "num"), (tp, mp, "pinn")):
            ax.plot(t, m, **dict(ENTITY[key], lw=0.9))
        r = rows.get(c, {})
        _onset_marks(ax, r.get("on_t_num"), "num", tn, mn, ms=5)
        _onset_marks(ax, r.get("on_t") if r.get("both") else None, "pinn", tp, mp, ms=5)
        b = max(tn[-1], tp[-1])
        step = rb.nice_step(b, max_labels=4)
        fixed_ticks(ax, "x", 0, step*np.ceil(b/step), step)
        fixed_ticks(ax, "y", 0, 0.12, 0.04)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        axis_quantity(ax, "y", r"$G_{\mathrm{in}}$", "кг/с", decimals=2)
        if i % 4:
            ax.set_ylabel("")
        if i < 4:
            ax.set_xlabel("")
        rb.corner(ax, i, rb.reg_text(c, both=True), where="lower left")
    h = [line("num", lw=1.2), line("pinn", lw=1.2),
         mpl.lines.Line2D([], [], marker="o", color="k", ls="none", ms=4.5),
         mpl.lines.Line2D([], [], marker="o", color=ENTITY["pinn"]["color"], mfc="white", mew=1.1, ls="none", ms=7)]
    legend_below(fig, h, ["численное решение, 128 объёмов", "нейросетевое решение",
                          r"$t_{\mathrm{on}}$, численное решение", r"$t_{\mathrm{on}}$, нейросетевое решение"], ncol=4)
    save(fig, "res_all")


ALL = [map_vver_skd, src_raissi_burgers, src_krishnapriyan_convection, src_chen_collapse, res_tempa, res_fixed,
       res_ramp, res_all]

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    names = sys.argv[1:]
    for fn in ALL:
        if not names or fn.__name__ in names:
            fn()
