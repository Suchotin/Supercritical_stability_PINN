"""Рисунки отчёта по практике (13.10.2026, по запросу автора: «графики расчётов полноценные», в ВКР таких рисунков
нет): расход на входе в численном (128 объёмов) и нейросетевом решениях восьми режимов
  pinn_full_time — на всём интервале расчёта;
  pinn_onset     — при возникновении колебаний, как рис. 5.3 ВКР (rb_tempa_onset) для расчётов по программе ТЕМПА-СК.

Данные и оформление — те же, что у рисунков главы 6 ВКР: функции integ() и pinn() из thesis/scripts/fig_ch3_rb.py
(численное решение — work/chapter3/verification/report_fk/data/grid, нейросетевое — work/chapter3_rb/data_v5),
моменты возникновения колебаний — из work/chapter3_rb/rb_tables.json, стиль — thesis/scripts/vkr_style.py.
Каталог thesis только читается: байт-код не записывается, рисунки сохраняются в practice_report/figures.

Для объёма PDF кривые на всём интервале прорежены: на каждом отрезке 0,5 с оставлены первое, последнее, наименьшее и
наибольшее значения в порядке времени. Период колебаний не меньше 1,6 с, а 0,5 с на шкале рисунка меньше 0,02 мм,
поэтому форма кривых и размах колебаний не изменяются. При возникновении колебаний кривые не прорежены.

Запуск из practice_report/:  /Users/suchotin/pinn/.venv/bin/python tools/fig_full_time.py [имя_функции ...]
Результат — figures/pinn_full_time.pdf, figures/pinn_onset.pdf (и PNG в /tmp/rbfig для просмотра).
"""
import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

THESIS = Path("/Users/suchotin/pinn/thesis")
sys.path.insert(0, str(THESIS/"scripts"))
import fig_ch3_rb as rb  # noqa: E402
from vkr_style import *  # noqa: E402,F401,F403

OUT = Path(__file__).resolve().parents[1]/"figures"
PNG = Path("/tmp/rbfig")
BIN = 0.5   # с
H_FULL, H_ONSET = 222, 222   # высота рисунков, мм (ширина — поле текста 165 мм; рисунки не масштабируются в LaTeX)


def thin(t, y, w=BIN):
    """Наименьшее и наибольшее значения на каждом отрезке длины w в порядке времени."""
    k = np.floor((t - t[0])/w).astype(int)
    edges = np.flatnonzero(np.diff(k)) + 1
    idx = []
    for a, b in zip(np.r_[0, edges], np.r_[edges, len(t)]):
        i, j = a + np.argmin(y[a:b]), a + np.argmax(y[a:b])
        idx.extend(sorted({a, i, j, b - 1}))
    idx = np.array(idx)
    return t[idx], y[idx]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    PNG.mkdir(exist_ok=True)
    fig.savefig(OUT/f"{name}.pdf")
    fig.savefig(PNG/f"{name}.png", dpi=110)
    print(name, "ok", np.round(fig.get_size_inches()/MM, 1))
    plt.close(fig)


def onsets(c):
    """Моменты возникновения колебаний в численном и нейросетевом решениях (None, если колебаний нет)."""
    r = rb.TAB["pinn_ramp"]["rows"][c]
    return r.get("on_t_num"), (r.get("on_t") if r.get("both") else None)


def mark(ax, t0, key, t, m, ms=5.5):
    """Знак момента возникновения колебаний: численное решение — залитый кружок поверх кольца нейросетевого решения
    (при совпадении моментов видны оба знака)."""
    if t0:
        if key == "num":
            st = dict(ms=ms - 1.5, color="k", mfc="k", zorder=6)
        else:
            st = dict(ms=ms + 1.0, color=ENTITY["pinn"]["color"], mfc="white", mew=1.1, zorder=5)
        ax.plot([t0], [np.interp(t0, t, m)], marker="o", ls="none", **st)


def handles(ms=5.5, lw=0.9):
    return [line("num", lw=lw), line("pinn", lw=lw),
            mpl.lines.Line2D([], [], marker="o", color="k", ls="none", ms=ms - 1.5),
            mpl.lines.Line2D([], [], marker="o", color=ENTITY["pinn"]["color"], mfc="white", mew=1.1, ls="none",
                             ms=ms + 1.0)]


LABELS = ["численное решение, 128 объёмов", "нейросетевое решение", r"$t_{\mathrm{on}}$, численное решение",
          r"$t_{\mathrm{on}}$, нейросетевое решение"]


def pinn_full_time():
    fig, axes = plt.subplots(4, 2, figsize=(TEXT_W, H_FULL*MM))
    for i, (ax, (c, _, _)) in enumerate(zip(axes.ravel(), rb.CASES)):
        tn, mn = rb.integ(c, 128)
        tp, mp = rb.pinn(c)
        ax.plot(*thin(tn, mn), **dict(ENTITY["num"], lw=0.9))
        ax.plot(*thin(tp, mp), **dict(ENTITY["pinn"], lw=0.9))
        on_n, on_p = onsets(c)
        mark(ax, on_n, "num", tn, mn)
        mark(ax, on_p, "pinn", tp, mp)
        T = max(tn[-1], tp[-1])
        step = 500 if T <= 2600 else 1000
        fixed_ticks(ax, "x", 0, step*np.ceil(T/step), step)
        fixed_ticks(ax, "y", 0, 0.12, 0.04)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        axis_quantity(ax, "y", r"$G_{\mathrm{in}}$", "кг/с", decimals=2)
        rb.corner(ax, i, rb.reg_text(c, both=True), "lower left")   # у нижнего края поля кривой нет
    legend_below(fig, handles(), LABELS, ncol=2)
    save(fig, "pinn_full_time")


def pinn_onset():
    """Расход на входе от момента за 50 с до более раннего возникновения колебаний до конца каждого расчёта в семи
    режимах, где колебания возникают в численном решении; восьмое поле — поясняющая часть."""
    fig, axes = plt.subplots(4, 2, figsize=(TEXT_W, H_ONSET*MM))
    for i, (ax, c) in enumerate(zip(axes.ravel(), rb.OSC)):
        tn, mn = rb.integ(c, 128)
        tp, mp = rb.pinn(c)
        on_n, on_p = onsets(c)
        a = 10*np.floor((min(on_n, on_p or on_n) - 50)/10)
        b = max(tn[-1], tp[-1])
        step = rb.nice_step(b - a)
        a = step*np.floor(a/step)
        for t, m, key in ((tn, mn, "num"), (tp, mp, "pinn")):
            k = (t >= a) & (t <= b)
            ax.plot(t[k], m[k], **dict(ENTITY[key], lw=1.0))
        mark(ax, on_n, "num", tn, mn, ms=6)
        mark(ax, on_p, "pinn", tp, mp, ms=6)
        fixed_ticks(ax, "x", a, step*np.ceil(b/step), step)
        fixed_ticks(ax, "y", 0, 0.12, 0.04)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        axis_quantity(ax, "y", r"$G_{\mathrm{in}}$", "кг/с", decimals=2)
        rb.corner(ax, i, rb.reg_text(c, both=True))
    ax = axes.ravel()[-1]
    ax.axis("off")
    ax.legend(handles(ms=6, lw=1.0), LABELS, loc="center", fontsize=11)
    save(fig, "pinn_onset")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["pinn_full_time", "pinn_onset"]:
        globals()[n]()
