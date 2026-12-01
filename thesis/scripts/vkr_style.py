"""Оформление графиков ВКР (06.10.2026). Подключение в scripts/fig_*.py:  from vkr_style import *

Основания (docs/formatting-requirements.md, строки «Графики: ...»):
  ГОСТ 7.32-2017, п. 6.5.2 — графики по ЕСКД; Р 50-77-88 «ЕСКД. Правила выполнения диаграмм» (заменили
  ГОСТ 2.319-81): обозначение величины у середины шкалы (п. 4.2) в форме «обозначение, единица» — «t, с»,
  «ṁ, кг/с» (решение автора 06.10.2026: как было и как в образце Баисова; вариант с единицей в конце шкалы,
  п. 5.1, не применяется), числа у начала и конца шкалы (п. 2.7), линии по ГОСТ 2.303-68 (пп. 3.1–3.6);
  ГОСТ 8.417-2024 — русские обозначения единиц, с⁻¹, кг/с.
Рисунок строится сразу в размер печати (ширина поля текста 165 мм) и вставляется в LaTeX без масштабирования,
поэтому кегль на бумаге равен заданному: обозначения 12 пт, числа и надписи 11 пт, индексы не меньше 8 пт.
Кривые различаются типом линии и знаком, цвет — дополнительный признак: рисунок читается в оттенках серого.
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.text import Text

MM = 1 / 25.4                       # дюймов в 1 мм
TEXT_W = 165 * MM                   # ширина поля текста: A4, поля 30 и 15 мм
LETTERS = "абвгдежиклмнпрстуфхцшщэюя"   # без ё, з, й, о, ч, ъ, ы, ь (по аналогии с ГОСТ 7.32-2017, п. 6.4.6)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "font.size": 11,                          # числа шкал, легенда, надписи на поле
    "axes.labelsize": 12,                     # обозначения величин; индексы mathtext 0,7 -> 8,4 пт
    "axes.titlesize": 11,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "axes.linewidth": 0.8,                    # оси (рамка поля) — сплошная основная
    "lines.linewidth": 1.5,                   # кривые около 2s (Р 50-77-88, п. 3.4)
    "lines.markersize": 5, "lines.markeredgewidth": 0.9,
    "lines.scale_dashes": False,              # шаг штриха задаётся в пунктах
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 4, "ytick.major.size": 4, "xtick.minor.size": 2, "ytick.minor.size": 2,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
    "axes.grid": False,
    "grid.color": "0.75", "grid.linewidth": 0.6, "grid.linestyle": "-",   # сетка — сплошная тонкая (п. 3.3)
    "axes.xmargin": 0, "axes.ymargin": 0,
    "axes.unicode_minus": True,
    "axes.formatter.use_locale": False,
    "legend.frameon": False, "legend.handlelength": 3.6, "legend.columnspacing": 1.4,
    "legend.handletextpad": 0.5, "legend.borderaxespad": 0.3,
    "figure.constrained_layout.use": True,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})

# Типы линий ГОСТ 2.303-68, табл. 1 (в пунктах; 1 мм = 2,835 пт)
SOLID = "-"
DASHED = (0, (8, 3.5))                       # штриховая: штрих 2,8 мм, промежуток 1,2 мм
DASHDOT = (0, (14, 4, 1.5, 4))               # штрихпунктирная: штрих 4,9 мм, промежуток 1,4 мм
DASHDOTDOT = (0, (14, 3, 1.5, 3, 1.5, 3))    # штрихпунктирная с двумя точками
DOTTED = (0, (1.5, 2.5))

# Одна сущность — один стиль во всех рисунках главы 3
ENTITY = {
    "num":   dict(color="#000000", ls=SOLID, lw=1.5),      # численное решение
    "pinn":  dict(color="#0072B2", ls=DASHED, lw=1.5),     # нейросетевое решение
    "tempa": dict(color="#D55E00", ls=DASHDOT, lw=1.3),    # расчёты по программе ТЕМПА-СК
}
SERIES = [                                   # серии одного рода, не более четырёх на одном поле
    dict(color="#0072B2", ls=SOLID,      marker="o", mfc="white"),
    dict(color="#D55E00", ls=DASHED,     marker="s", mfc="white"),
    dict(color="#009E73", ls=DASHDOT,    marker="^", mfc="white"),
    dict(color="#CC79A7", ls=DASHDOTDOT, marker="v", mfc="white"),
]
AUX = dict(color="0.35", ls=DASHED, lw=0.8)  # вспомогательные линии: моменты, границы, ноль
BAND = dict(color="0.82", lw=0)              # полоса (погрешность дискретизации и т. п.)


class CommaFormatter(ticker.Formatter):
    """Десятичная запятая и одинаковое число знаков у всех чисел шкалы; минус «−»."""

    def __init__(self, decimals=None):
        self.decimals = decimals

    def _dec(self):
        if self.decimals is not None:
            return self.decimals
        locs = [v for v in self.locs if np.isfinite(v)]
        if len(locs) < 2:
            return 0
        step = np.min(np.diff(sorted(locs)))
        d = 0
        while d < 8 and abs(round(step * 10 ** d) - step * 10 ** d) > 1e-6 * max(1.0, step * 10 ** d):
            d += 1
        return d

    def __call__(self, x, pos=None):
        s = f"{x:.{self._dec()}f}".replace(".", ",")
        if s.startswith("-"):
            s = "−" + s[1:]
        if s.lstrip("−").strip("0,") == "":
            s = s.lstrip("−")
        return s


class LogFormatterRu(ticker.LogFormatterSciNotation):
    """Подписи логарифмической шкалы вида 10ⁿ (только у целых степеней)."""

    def __call__(self, x, pos=None):
        if x <= 0:
            return ""
        e = np.log10(x)
        if abs(e - round(e)) > 1e-9:
            return ""
        e = int(round(e))
        return "$1$" if e == 0 else ("$10$" if e == 1 else f"$10^{{{e}}}$".replace("-", "−"))


class _UnitInsteadOf(ticker.Formatter):
    """Единица вместо одного числа шкалы (предпоследнего), остальные числа — базовым форматом."""

    def __init__(self, base, unit, at):
        self.base, self.unit, self.at = base, unit, at

    def set_locs(self, locs):
        super().set_locs(locs)
        self.base.set_locs(locs)

    def set_axis(self, axis):
        super().set_axis(axis)
        self.base.set_axis(axis)

    def __call__(self, x, pos=None):
        if abs(x - self.at) <= 1e-9 * (abs(self.at) + 1):
            return self.unit
        return self.base(x, pos)


def _visible_ticks(axis):
    lo, hi = sorted(axis.get_view_interval())
    locs = axis.get_majorticklocs()
    tol = 1e-9 * (abs(hi) + abs(lo) + 1)
    return [v for v in locs if lo - tol <= v <= hi + tol]


def _x_gap_ok(ax, a, b, unit, fmt):
    """Хватает ли места на оси абсцисс между двумя последними числами для единицы (оценка по ширине знаков)."""
    fig = ax.figure
    pos = ax.get_position()
    width_pt = pos.width * fig.get_figwidth() * 72
    lo, hi = sorted(ax.get_xlim())
    if ax.get_xscale() == "log":
        frac = (np.log(b) - np.log(a)) / (np.log(hi) - np.log(lo))
    else:
        frac = (b - a) / (hi - lo)
    gap = frac * width_pt
    cw = 0.5 * plt.rcParams["xtick.labelsize"]
    need = 0.5 * (len(fmt(a)) + len(fmt(b))) * cw + len(unit) * cw + 2 * cw
    return gap >= need


def axis_quantity(ax, which, symbol, unit=None, decimals=None, unit_mode="auto", log_format="pow10", style="comma"):
    """Обозначение величины на оси.
    style="comma" (принято в ВКР, решение автора 06.10.2026): «обозначение, единица» одной строкой у середины
        шкалы — «t, с» под осью абсцисс, «ṁ, кг/с» вдоль оси ординат, как было до 06.10.2026 и как в образце
        (Баисов); unit_mode при этом не используется.
    style="eskd": символ у середины шкалы горизонтально, единица в конце шкалы между последним и предпоследним
        числами (Р 50-77-88, пп. 4.2, 4.3, 5.1); unit_mode="replace" — единица вместо предпоследнего числа,
        "auto" — так же, если на оси абсцисс между двумя последними числами нет места. Не применяется.
    Вызывать после установки шкалы (log) и пределов."""
    axis = ax.xaxis if which == "x" else ax.yaxis
    if style == "comma":
        if axis.get_scale() == "log" and log_format == "plain":
            axis.set_major_formatter(ticker.FuncFormatter(lambda v, p: f"{v:.0f}"))
            axis.set_minor_formatter(ticker.NullFormatter())
        elif axis.get_scale() == "log":
            axis.set_major_formatter(LogFormatterRu())
            axis.set_minor_formatter(ticker.NullFormatter())
        else:
            axis.set_major_formatter(CommaFormatter(decimals))
        text = f"{symbol}, {unit}" if unit else symbol
        (ax.set_xlabel if which == "x" else ax.set_ylabel)(text)
        return
    log = axis.get_scale() == "log"
    if log and log_format == "plain":           # логарифмическая шкала с целыми числами (например, число объёмов)
        axis.set_major_formatter(ticker.FuncFormatter(lambda v, p: f"{v:.0f}"))
        axis.set_minor_formatter(ticker.NullFormatter())
    elif log:
        axis.set_major_formatter(LogFormatterRu())
        axis.set_minor_formatter(ticker.NullFormatter())
    else:
        axis.set_major_formatter(CommaFormatter(decimals))
    if which == "x":
        ax.set_xlabel(symbol, labelpad=2)
    else:
        ax.set_ylabel(symbol, rotation=0, ha="right", va="center", labelpad=4)
    if not unit:
        return
    vis = _visible_ticks(axis)
    if len(vis) < 2:
        return
    a, b = vis[-2], vis[-1]
    if unit_mode == "auto":
        f = axis.get_major_formatter()
        if hasattr(f, "set_locs"):
            f.set_locs(vis)
        fmt = lambda v: str(f(v)).replace("$", "").replace("^", "").replace("{", "").replace("}", "")
        unit_mode = "between" if (which == "y" or _x_gap_ok(ax, a, b, unit, fmt)) else "replace"
    if unit_mode == "replace" and len(vis) >= 3:
        axis.set_major_formatter(_UnitInsteadOf(axis.get_major_formatter(), unit, a))
        return
    mid = np.sqrt(a * b) if log else 0.5 * (a + b)
    tick = axis.get_major_ticks()[0]
    lab = tick.label1
    if which == "x":
        t = Text(mid, 0, unit, transform=lab.get_transform(), ha="center", va=lab.get_va(),
                 fontsize=lab.get_fontsize(), clip_on=False)
    else:
        t = Text(0, mid, unit, transform=lab.get_transform(), ha=lab.get_ha(), va="center_baseline",
                 fontsize=lab.get_fontsize(), clip_on=False)
    ax._add_text(t)


def panel_letter(ax, i, where="below"):
    """Буква поля «а)», «б)» …: below — строкой под обозначением абсциссы; inside — в углу поля."""
    if where == "below":
        ax.set_xlabel(ax.get_xlabel() + "\n" + LETTERS[i] + ")")
    else:
        ax.text(0.02, 0.97, LETTERS[i] + ")", transform=ax.transAxes, ha="left", va="top", fontsize=12)


def fixed_ticks(ax, which, lo, hi, step, minor=None):
    """Пределы шкалы, кратные шагу: числа у начала и конца шкалы (Р 50-77-88, п. 2.7)."""
    axis = ax.xaxis if which == "x" else ax.yaxis
    (ax.set_xlim if which == "x" else ax.set_ylim)(lo, hi)
    axis.set_major_locator(ticker.MultipleLocator(step))
    if minor:
        axis.set_minor_locator(ticker.MultipleLocator(minor))


def corner_ticks_apart(ax):
    """Числа у начала обеих шкал не сливаются в углу поля (замечание автора к рис. 1.1 от 11.10.2026):
    первое число оси абсцисс начинается от оси ординат (выравнивание по левому краю), а первое число
    оси ординат остаётся на уровне своего деления. Вызывать после установки пределов, шкал и форматов;
    рисует холст, чтобы надписи делений уже существовали."""
    ax.figure.canvas.draw()
    x0 = min(ax.get_xlim())
    for tick in ax.xaxis.get_major_ticks():
        if abs(tick.get_loc() - x0) <= 1e-9 * (abs(x0) + 1):
            tick.label1.set_horizontalalignment("left")


def log_ticks(ax, which, lo_exp, hi_exp, every=1):
    """Логарифмическая шкала от 10^lo_exp до 10^hi_exp, подписи через every декад."""
    axis = ax.xaxis if which == "x" else ax.yaxis
    (ax.set_xscale if which == "x" else ax.set_yscale)("log")
    (ax.set_xlim if which == "x" else ax.set_ylim)(10.0 ** lo_exp, 10.0 ** hi_exp)
    axis.set_major_locator(ticker.FixedLocator([10.0 ** e for e in range(lo_exp, hi_exp + 1, every)]))
    axis.set_minor_locator(ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=100)
                           if every == 1 else ticker.FixedLocator([10.0 ** e for e in range(lo_exp, hi_exp + 1)]))


def legend_below(fig, handles, labels, ncol=None):
    """Общая поясняющая часть рисунка под полями (Р 50-77-88, п. 6.1)."""
    return fig.legend(handles, labels, loc="outside lower center", ncol=ncol or len(labels))


def line(key, **kw):
    """Образец линии сущности для легенды."""
    d = dict(ENTITY[key])
    d.update(kw)
    return mpl.lines.Line2D([], [], **d)
