"""Слайды 4–14 презентации ВКР, первая версия (14.10.2026) по плану автора: методика (канал и карты устойчивости),
математическая модель, три слайда о PINN (основы по Raissi, длительные интервалы и окна, поточечные и
конечно-объёмные невязки), численное решение, нейросетевое решение на окнах, три слайда результатов, заключение.

Каждый слайд помечен именем заголовка «deck:<ключ>»: повторный запуск пересобирает слайды на их местах, а с ключом
--only — только перечисленные (остальные, в том числе правленные автором, не трогаются). Шаблонные слайды
(«Методика исследования» с инструкцией, «Результаты по выполненным задачам…», примеры графиков и таблицы,
«Заключение» с инструкцией) удаляются: их заменяют слайды этого скрипта. Слайды 1–3 и «Спасибо за внимание!» не
изменяются.

Ассеты: assets/ (tex_assets.py — формулы и схемы, plot_assets.py — карта, рисунки статей, результаты); размеры —
assets/sizes.json (дюймы при кегле 12 пт для формул). Тексты и числа — из отчёта по практике (версия 13.10.2026).

Запуск из каталога deck/ (презентация должна быть закрыта в PowerPoint):
    uv run --no-project --with python-pptx python build_deck.py [--only ключ,ключ] [--src файл] [--out файл]
"""
import argparse
import json
import re
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.lang import MSO_LANGUAGE_ID
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.packuri import PackURI
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
ASSETS = HERE/"assets"
SIZES = json.loads((ASSETS/"sizes.json").read_text())
PPTX = HERE.parent/"Prezentatsiya_VKR.pptx"
LAYOUT = "Шапка с логотипом без коня (белая)"
GRAY = RGBColor(0x40, 0x40, 0x40)
BLUE = RGBColor(0x00, 0x55, 0xBB)
FONT = "Montserrat"
GRID_STYLE = "{5940675A-B579-460E-94D1-54222C63F5DA}"   # «Нет стиля, сетка таблицы»: тонкие линии, как у Авдеева

TEMPLATE_TEXTS = ("Представляется используемая методика исследования",
                  "На этих слайдах указываются основные результаты работы",
                  "Пример представления графиков", "Пример представления таблицы",
                  "Основные выводы и полученные результаты (должны соответствовать задачам работы)")


# ================================================================================================ разметка текста
# {i:…} курсив, {sub:…} {sup:…} индексы, {isub:…} курсивный индекс, {b:…} синий акцент, {B:…} жирный,
# {bB:…} синий жирный; вложение не допускается
MARK = re.compile(r"\{(i|sub|sup|isub|b|B|bB):([^{}]*)\}")


def runs_of(text):
    pos, out = 0, []
    for m in MARK.finditer(text):
        if m.start() > pos:
            out.append((text[pos:m.start()], ""))
        out.append((m.group(2), m.group(1)))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], ""))
    return out


def add_runs(p, text, size, color=GRAY, bold=False):
    for part, kind in runs_of(text):
        r = p.add_run()
        r.text = part
        f = r.font
        f.size = Pt(size)
        f.name = FONT
        f.language_id = MSO_LANGUAGE_ID.RUSSIAN
        f.color.rgb = BLUE if kind in ("b", "bB") else color
        f.bold = bold or kind in ("B", "bB")
        f.italic = kind in ("i", "isub")
        rPr = r._r.get_or_add_rPr()
        if kind in ("sub", "isub"):
            rPr.set("baseline", "-25000")
        elif kind == "sup":
            rPr.set("baseline", "30000")


def set_bullet(p, char, indent=0.22):
    pPr = p._p.get_or_add_pPr()
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buClr", "a:buFont"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    if char is None:
        pPr.set("marL", "0")
        pPr.set("indent", "0")
        etree.SubElement(pPr, qn("a:buNone"))
        return
    pPr.set("marL", str(Inches(indent)))
    pPr.set("indent", str(-Inches(indent)))
    etree.SubElement(etree.SubElement(pPr, qn("a:buClr")), qn("a:srgbClr")).set("val", "0055BB")
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", char)


def text(slide, x, y, w, h, paras, size=14, align=PP_ALIGN.LEFT, bullet=None, after=4, anchor=MSO_ANCHOR.TOP,
         color=GRAY, line=1.0):
    """Надпись; paras — строка или список строк-абзацев в разметке runs_of."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    bodyPr = tf._txBody.find(qn("a:bodyPr"))
    for tag in ("a:spAutoFit", "a:normAutofit", "a:noAutofit"):
        for el in bodyPr.findall(qn(tag)):
            bodyPr.remove(el)
    etree.SubElement(bodyPr, qn("a:noAutofit"))
    for i, para in enumerate([paras] if isinstance(paras, str) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(after)
        p.line_spacing = line
        set_bullet(p, bullet)
        add_runs(p, para, size, color)
    return tb


def caption(slide, x, y, w, s, size=11, h=0.5):
    return text(slide, x, y, w, h, s, size=size, align=PP_ALIGN.CENTER, after=0)


def picture(slide, name, x, y, w=None, h=None):
    path = ASSETS/f"{name}.png"
    kw = {"width": Inches(w)} if w else {"height": Inches(h)}
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)
    pic.name = name
    return pic


def formula(slide, name, x, y, pt=16, center=None):
    """Формула с кеглем pt (исходник набран в 12 пт). center — центр по горизонтали вместо левого края."""
    w = SIZES[name][0]*pt/12
    if center is not None:
        x = center - w/2
    pic = picture(slide, name, x, y, w=w)
    return pic


def bottom(shape):
    return Emu(shape.top + shape.height).inches


def table(slide, x, y, w, rows, col_w, size=12, row_h=0.36, header=True):
    nr, nc = len(rows), len(rows[0])
    shp = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h*nr))
    tbl = shp.table
    tblPr = tbl._tbl.tblPr
    for k in ("firstRow", "bandRow"):
        tblPr.set(k, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = GRID_STYLE
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 and not (header and i == 0) else PP_ALIGN.CENTER
            add_runs(p, val, size, bold=header and i == 0)
    return shp


# ================================================================================================ слайды
def s_method(sl):
    """Методика: канал контрольной задачи МАГАТЭ, механизм колебаний и карты устойчивости ТВС ВВЭР СКД."""
    pic = picture(sl, "fig_channel", 0.55, 1.4, w=6.35)
    c = caption(sl, 0.5, bottom(pic) + 0.05, 6.45, "Рисунок 2 – Обогреваемый канал с заданным перепадом давления: "
                "а – расчётная схема; б – контур обратной связи, порождающей колебания волн плотности", h=0.45)
    text(sl, 0.55, Emu(c.top).inches + 0.6, 6.35, 1.75, [
        "Канал контрольной задачи МАГАТЭ (У. Амброзини): {i:L} = 4,27 м, {i:d} = 8,36 мм, вода при 25 МПа, "
        "{i:K}{sub:in} = 20, {i:K}{sub:out} = 2…20",
        "Перепад давления между камерами {b:задан}, расход {i:G} {b:изменяется свободно}",
        "Возмущение плотности переносится потоком к выходу и {b:с запаздыванием} меняет перепад давления — "
        "при заданном Δ{i:p} оно нарастает (рис. 2, б)",
    ], size=13, bullet="•", after=5)
    pic = picture(sl, "map_vver_skd", 7.45, 1.3, w=5.2)
    caption(sl, 7.2, bottom(pic) + 0.04, 5.7, "Рисунок 3 – Карта устойчивости течения в ТВС ВВЭР СКД по расчётам "
            "ОКБ «ГИДРОПРЕСС» (ТЕМПА-СК) [IAEA-TECDOC-1746]: а – исходный вариант; б – с дросселированием на входе ТВС",
            h=0.6)


def s_model(sl):
    """Математическая модель: уравнения У. Амброзини, граничные условия, числа N_SPC и N_TPC, закон мощности."""
    text(sl, 0.6, 1.25, 8.0, 0.6, "Одномерные уравнения сохранения массы, импульса и энергии, осреднённые по сечению "
         "канала (У. Амброзини, 2011):", size=14)
    f = formula(sl, "eq_ambrosini", 0.85, 1.85, pt=17)
    y = bottom(f) + 0.15
    text(sl, 0.6, y, 8.0, 0.35, "{b:Граничные условия}: перепад давления и энтальпия на входе заданы", size=14)
    f = formula(sl, "eq_bc", 0.85, y + 0.4, pt=15)
    y = bottom(f) + 0.15
    text(sl, 0.6, y, 8.0, 0.35, "{b:Безразмерные числа} — оси карты устойчивости (рис. 3):", size=14)
    f = formula(sl, "eq_numbers", 0.85, y + 0.4, pt=15)
    y = bottom(f) + 0.15
    text(sl, 0.6, y, 3.9, 0.75, "{b:Мощность} увеличивается с постоянной скоростью до возникновения колебаний:",
         size=13)
    formula(sl, "eq_power", 4.6, y - 0.05, pt=14)
    text(sl, 8.9, 1.3, 3.95, 4.5, [
        "{b:где}",
        "ρ, {i:w}, {i:h}, {i:p} — плотность, скорость, удельная энтальпия и давление",
        "ξ — коэффициент сопротивления трения",
        "{i:K}{sub:in}, {i:K}{sub:out} — коэффициенты местного сопротивления входа и выхода",
        "δ{sub:d} — дельта-функция Дирака",
        "{i:q}'' — плотность теплового потока, Π{sub:h}, {i:A} — обогреваемый периметр и площадь сечения",
        "{i:Q̇} — мощность, {i:G} — массовый расход",
        "индекс pc — псевдокритическая точка (384,9 °C при 25 МПа)",
    ], size=12, after=6)


def s_pinn(sl):
    """Основы PINN на примере уравнения Бюргерса из статьи M. Raissi и др. (2019)."""
    pic = picture(sl, "fig_pinn_scheme", 0.6, 1.3, w=7.4)
    caption(sl, 0.6, bottom(pic) + 0.02, 7.4, "Рисунок 4 – Схема обучения PINN", h=0.3)
    y = bottom(pic) + 0.38
    text(sl, 0.6, y, 7.4, 0.35, "{bB:1.} Решение ищется в виде нейронной сети {i:u}{isub:θ}({i:t}, {i:x}), "
         "θ — её веса", size=13)
    y += 0.38
    text(sl, 0.6, y, 7.4, 0.6, "{bB:2.} Уравнение записывается {b:в остаточной форме} — для точного решения "
         "невязка равна нулю. Пример — уравнение Бюргерса:", size=13)
    f = formula(sl, "eq_burgers_res", 0.85, y + 0.55, pt=14)
    y = bottom(f) + 0.08
    text(sl, 0.6, y, 7.4, 0.35, "{bB:3.} Веса находятся {b:минимизацией функционала} градиентными методами:",
         size=13)
    formula(sl, "eq_pinn_loss", 0.85, y + 0.36, pt=13)
    pic = picture(sl, "src_raissi_burgers", 8.3, 1.3, w=4.5)
    caption(sl, 8.1, bottom(pic) + 0.03, 4.9, "Рисунок 5 – Решение уравнения Бюргерса с помощью PINN: вверху – "
            "{i:u}({i:t}, {i:x}) и 100 точек начального и граничных условий (×); внизу – PINN (штриховая) и точное "
            "решение (M. Raissi и др., 2019)", h=0.8)
    text(sl, 8.2, bottom(pic) + 0.9, 4.7, 1.5, [
        "Производные — {b:автоматическим дифференцированием} сети, без разностной сетки",
        "Данные решения внутри области {b:не нужны}: только уравнение, начальное и граничные условия",
        "10 000 точек коллокации, погрешность 6,7·10{sup:−4}",
    ], size=12, bullet="•", after=4)


def s_pinn_time(sl):
    """Длительные интервалы: отказ PINN при обучении на всём интервале и последовательное обучение по окнам."""
    pic = picture(sl, "src_krishnapriyan_convection", 0.75, 1.3, w=5.8)
    c = caption(sl, 0.5, bottom(pic) + 0.03, 6.3, "Рисунок 6 – Перенос {i:u}{isub:t} + β{i:u}{isub:x} = 0 (β = 30): "
                "(b) точное решение; (c) PINN, обученная на всём интервале (A. Krishnapriyan и др., 2021)", h=0.45)
    y = Emu(c.top).inches + 0.55
    text(sl, 0.6, y, 6.1, 1.2, [
        "{b:Причина} — нарушение причинности: функционал минимизируется сразу по всему интервалу, и сеть "
        "подгоняет простое решение раньше верного начального участка (S. Wang и др., 2022)",
        "{b:Решение} — последовательное обучение по окнам: конечное состояние окна — начальное условие следующего",
    ], size=12, bullet="•", after=3)
    pic = picture(sl, "fig_windows", 0.8, y + 1.3, w=5.6)
    caption(sl, 0.6, bottom(pic) + 0.02, 6.1, "Рисунок 8 – Последовательное обучение по окнам времени", h=0.3)
    pic = picture(sl, "src_chen_collapse", 7.45, 1.3, w=4.9)
    c = caption(sl, 7.1, bottom(pic) + 0.03, 5.65, "Рисунок 7 – Автоколебания: (a) PINN на всём интервале затухает "
                "к нулю; (c) FT-PINN с последовательным обучением по отрезкам времени совпадает с эталонным "
                "решением (Chen и др., 2026)", h=0.6)
    f = formula(sl, "eq_window_simple", 0, Emu(c.top).inches + 0.68, pt=14, center=9.9)
    text(sl, 7.2, bottom(f) + 0.04, 5.45, 0.5, "при {i:t} = {i:t}{isub:k} второе слагаемое равно нулю при любых "
         "весах — начальное условие окна выполняется точно (И. Лагарис и др., 1998)", size=11,
         align=PP_ALIGN.CENTER)


def s_lsfvp(sl):
    """Поточечная и конечно-объёмная невязки; LSFVP-PINN и консервативная формулировка работы."""
    text(sl, 0.6, 1.25, 6.5, 0.6, "{bB:Поточечная невязка} (PINN) — в точке коллокации {i:z}{isub:i}:",
         size=14)
    f = formula(sl, "eq_res_point", 0.9, 1.72, pt=16)
    text(sl, 0.6, bottom(f) + 0.06, 6.5, 0.6, "малость {i:R} в точках не гарантирует, что энергия сохраняется "
         "в объёме между ними", size=12, color=GRAY)
    y = bottom(f) + 0.7
    text(sl, 0.6, y, 6.5, 0.6, "{bB:Конечно-объёмная невязка} — баланс объёма {i:j}:", size=14)
    f = formula(sl, "eq_res_fv", 0.9, y + 0.45, pt=15)
    y = bottom(f) + 0.2
    text(sl, 0.6, y, 6.5, 0.6, "Поток через общую грань {b:один для соседних объёмов}, поэтому внутренние потоки "
         "сокращаются:", size=14)
    f = formula(sl, "eq_res_sum", 0.9, y + 0.62, pt=15)
    text(sl, 0.6, bottom(f) + 0.06, 6.5, 0.6, "сумма невязок равна невязке баланса энергии всего канала — "
         "{b:масса и энергия сохраняются}", size=12)
    pic = picture(sl, "fig_fvm_lsfvp", 7.4, 1.3, w=5.3)
    c = caption(sl, 7.2, bottom(pic) + 0.03, 5.7, "Рисунок 9 – Контрольные объёмы и потоки через грани: а – метод "
                "конечных объёмов; б – LSFVP-PINN: частицы и виртуальные объёмы, потоки {i:F}{isub:f}{sup:(i)} и "
                "{i:F}{isub:f}{sup:(j)} находятся отдельно (Zhang и др., 2026)", h=0.6)
    y = Emu(c.top).inches + 0.72
    text(sl, 7.3, y, 5.5, 0.4, "{bB:LSFVP-PINN}: баланс объёма вокруг частицы", size=13)
    f = formula(sl, "eq_res_lsfvp", 0, y + 0.42, pt=14, center=10.05)
    text(sl, 7.3, bottom(f) + 0.08, 5.5, 1.0, [
        "потоки восстанавливаются методом наименьших квадратов для каждого объёма отдельно — потоки соседних "
        "объёмов не совпадают",
        "{b:в работе}: невязки — балансы объёмов с общими потоками, как в методе конечных объёмов",
    ], size=12, bullet="•", after=3)


def s_solver(sl):
    """Численное решение: разбиение на контрольные объёмы, балансы, уравнение импульса, допущения, система ОДУ."""
    pic = picture(sl, "fig_grid_fvm", 0.6, 1.35, w=6.6)
    c = caption(sl, 0.5, bottom(pic) + 0.03, 6.8, "Рисунок 10 – Контрольные объёмы канала и потоки через грани по "
                "схеме с разностями против потока", h=0.45)
    y = Emu(c.top).inches + 0.55
    text(sl, 0.6, y, 6.6, 0.35, "{b:Балансы массы и энергии} объёма {i:j} = 1…{i:N}:", size=14)
    f = formula(sl, "eq_fv", 0.9, y + 0.42, pt=16)
    y = bottom(f) + 0.18
    text(sl, 0.6, y, 6.6, 0.35, "{b:Уравнение импульса}, проинтегрированное по длине канала:", size=14)
    f = formula(sl, "eq_momentum", 0.9, y + 0.42, pt=14)
    text(sl, 0.6, bottom(f) + 0.06, 6.6, 0.6, "Δ{i:p}{sub:нив}, Δ{i:p}{sub:тр}, Δ{i:p}{sub:м}, Δ{i:p}{sub:уск} — "
         "нивелирная составляющая, потери на трение и местных сопротивлениях, ускорение потока", size=11)
    text(sl, 7.6, 1.3, 5.2, 0.35, "{b:Допущения}", size=14)
    text(sl, 7.6, 1.68, 5.2, 2.2, [
        "величины осреднены по сечению канала",
        "свойства воды зависят только от энтальпии (25 МПа)",
        "нет работы сил давления, диссипации и теплопроводности вдоль канала",
        "теплота подводится равномерно, стенка не моделируется",
        "давление по длине не вычисляется",
    ], size=12, bullet="•", after=2)
    text(sl, 7.6, 3.7, 5.2, 0.35, "{b:Трение} — Г. К. Филоненко с поправкой П. Л. Кириллова:", size=13)
    formula(sl, "eq_friction", 7.9, 4.25, pt=14)
    text(sl, 7.6, 4.95, 5.2, 0.35, "{b:Система в нормальной форме} — {i:N} + 1 ОДУ:", size=13)
    f = formula(sl, "eq_ode", 7.75, 5.32, pt=14)
    text(sl, 7.6, bottom(f) + 0.08, 5.2, 0.6, "неявный метод Рунге–Кутты (Радо IIA, 5-й порядок), относительная "
         "точность 10{sup:−10}", size=11)


def s_network(sl):
    """Нейросетевое решение на окне: схема (черно-белая, из отчёта) и главные формулы."""
    pic = picture(sl, "fig_network", 0.55, 1.35, w=6.75)
    caption(sl, 0.5, bottom(pic) + 0.04, 6.85, "Рисунок 11 – Нейросетевое решение на {i:k}-м временном окне", h=0.3)
    x, w = 7.5, 5.35
    text(sl, x, 1.3, w, 0.6, "{b:Решение на окне} — начальное условие выполняется точно:", size=13)
    f = formula(sl, "eq_win", x + 0.05, 1.9, pt=13.5)
    y = bottom(f) + 0.18
    text(sl, x, y, w, 0.6, "{b:Разделённая сеть} — сумма произведений функций координаты и времени "
         "(separable PINN, FT-PINN):", size=13)
    f = formula(sl, "eq_sep", x + 0.05, y + 0.62, pt=13.5)
    y = bottom(f) + 0.18
    text(sl, x, y, w, 0.6, "{b:Функционал} — невязки балансов и оценки погрешности, отнесённые к допустимым "
         "значениям:", size=13)
    f = formula(sl, "eq_loss", x + 0.05, y + 0.62, pt=13.5)
    text(sl, x, bottom(f) + 0.15, w, 1.6, [
        "оптимизация — метод Левенберга–Марквардта: второго порядка, учитывает кривизну функционала",
        "решение на окне проверяется в 99 моментах, не участвовавших в обучении; затем окно удлиняется",
        "816 параметров на окно, вычисления с двойной точностью (float64)",
    ], size=12, bullet="•", after=3)


def s_res_num(sl):
    """Результаты 1: верификация численного решения и сопоставление с расчётами по программе ТЕМПА-СК."""
    pic = picture(sl, "res_tempa", 0.5, 1.3, w=6.6)
    caption(sl, 0.4, bottom(pic) + 0.03, 6.8, "Рисунок 12 – Расход на входе при возникновении колебаний: численное "
            "решение на 61 объёме и расчёты по программе ТЕМПА-СК", h=0.45)
    text(sl, 7.4, 1.3, 5.45, 2.3, [
        "Метод специально подготовленных решений: порядок сходимости {b:1,00 ± 0,02} (теоретический — 1), "
        "балансы массы и энергии — до погрешностей округления",
        "Погрешность интегрирования по времени пренебрежимо мала: моменты возникновения колебаний — "
        "в пределах 0,01 с",
        "Погрешность дискретизации на 128 объёмах (GCI, РБ-166-20): {b:0,06 %} для расхода, "
        "{b:3,5 %} для {i:N}{sub:TPC}({i:t}{sub:on})",
    ], size=12, bullet="•", after=5)
    text(sl, 7.4, 3.75, 5.45, 0.5, "Таблица 1 – Отклонение от расчётов по программе ТЕМПА-СК (61 объём), "
         "среднее ± неопределённость", size=11)
    table(sl, 7.4, 4.3, 5.45, [
        ["Величина", "Ē ± {i:U}"],
        ["Средний расход до возникновения колебаний, %", "−0,65 ± 1,04"],
        ["{i:N}{sub:TPC}({i:t}{sub:on}), %", "+2,9 ± 4,2"],
        ["Момент возникновения {i:t}{sub:on}, с", "+14,5 ± 67,4"],
        ["Период колебаний {i:P}, %", "+2,4 ± 12,3"],
    ], [3.85, 1.6], size=11, row_h=0.37)
    text(sl, 7.4, 6.25, 5.45, 0.6, "Численное решение {b:согласуется с ТЕМПА-СК} при одинаковом числе объёмов",
         size=12)


def s_res_fixed(sl):
    """Результаты 2: нейросетевое решение при постоянной мощности."""
    pic = picture(sl, "res_fixed", 0.5, 1.3, w=6.6)
    caption(sl, 0.4, bottom(pic) + 0.03, 6.8, "Рисунок 13 – Отклонение расхода на входе от стационарного после "
            "импульса мощности: а – затухание ({i:K}{sub:out} = 2); б – развитые нелинейные колебания "
            "({i:K}{sub:out} = 20); в – малые возмущения; г – отклонения периода и DR", h=0.6)
    text(sl, 7.4, 1.3, 5.45, 0.8, "15 стационарных режимов по обе стороны границы устойчивости; колебания "
         "возбуждаются импульсом мощности 0,5 % длительностью 1 с", size=12)
    text(sl, 7.4, 2.15, 5.45, 0.35, "{b:Коэффициент затухания за период}:", size=13)
    formula(sl, "eq_dr", 0, 2.5, pt=16, center=10.1)
    text(sl, 7.4, 3.12, 5.45, 0.35, "DR < 1 — колебания затухают, DR > 1 — нарастают", size=12,
         align=PP_ALIGN.CENTER)
    text(sl, 7.4, 3.6, 5.45, 0.5, "Таблица 2 – Отклонение нейросетевого решения от численного, "
         "среднее ± неопределённость, %", size=11)
    table(sl, 7.4, 4.15, 5.45, [
        ["Колебания", "Период", "DR"],
        ["Нарастающие (до 11 %)", "−0,002 ± 0,003", "+0,06 ± 0,09"],
        ["Затухающие (до 1,2 %)", "+0,004 ± 0,063", "−0,3 ± 1,2"],
    ], [2.25, 1.6, 1.6], size=11, row_h=0.4)
    text(sl, 7.4, 5.5, 5.45, 1.3, [
        "Период — не больше {b:0,11 %}, DR — не больше {b:2,7 %}: меньше погрешности дискретизации",
        "Воспроизводятся и развитые нелинейные колебания (до 41 % расхода), и затухание возмущений 10{sup:−4}",
    ], size=12, bullet="•", after=4)


def s_res_ramp(sl):
    """Результаты 3: нейросетевое решение при увеличении мощности."""
    pic = picture(sl, "res_ramp", 0.5, 1.3, w=6.6)
    caption(sl, 0.4, bottom(pic) + 0.03, 6.8, "Рисунок 14 – Расход на входе при возникновении колебаний в численном "
            "и нейросетевом решениях при увеличении мощности", h=0.45)
    text(sl, 7.4, 1.3, 5.45, 0.5, "Таблица 3 – Отклонение нейросетевого решения от численного, "
         "среднее ± неопределённость", size=11)
    table(sl, 7.4, 1.85, 5.45, [
        ["Величина", "Ē ± {i:U}"],
        ["Расход до возникновения колебаний (СКО), 10{sup:−3} %", "1,2 ± 1,6"],
        ["{i:N}{sub:TPC}({i:t}{sub:on}), %", "−1,4 ± 0,8"],
        ["Момент возникновения {i:t}{sub:on}, с", "−25 ± 17"],
        ["Период при возникновении, %", "−1,1 ± 2,0"],
    ], [3.85, 1.6], size=11, row_h=0.37)
    text(sl, 7.4, 3.85, 5.45, 0.9, "Колебания в нейросетевом решении {b:возникают раньше}: начальный уровень "
         "малых отклонений выше в {i:K}{isub:A} раз (его задают допустимые значения функционала), а инкремент σ "
         "тот же:", size=12)
    formula(sl, "eq_shift", 0, 4.78, pt=15, center=10.1)
    text(sl, 7.4, 5.42, 5.45, 1.5, [
        "сдвиг по этому условию отличается от наблюдаемого не больше чем на 3 с",
        "период и скорость нарастания после возникновения совпадают (период — в пределах 0,15 %)",
        "при {i:K}{sub:out} = 20, {i:N}{sub:SPC} = 0,5 колебания в нейросетевом решении не возникли (рис. 14, г)",
    ], size=12, bullet="•", after=3)


def s_conclusion(sl):
    """Заключение: шесть выводов по шести задачам (кратко, по заключению отчёта)."""
    text(sl, 0.6, 1.25, 12.2, 5.6, [
        "{bB:1.} Колебания волн плотности возможны в области рабочих параметров ВВЭР СКД, а экспериментальных данных "
        "мало — новый метод расчёта требует верификации и оценки погрешности по нормативам атомной отрасли",
        "{bB:2.} Одномерная модель канала с заданным перепадом давления воспроизводит условия контрольной задачи "
        "МАГАТЭ; её численное решение служит опорным значением при оценке погрешности",
        "{bB:3.} Разработан нейросетевой метод: последовательное обучение на временных окнах, точное начальное "
        "условие окна, конечно-объёмные балансы и проверка решения на каждом окне — без обучающих данных",
        "{bB:4.} Численное решение верифицировано (порядок сходимости 1,00 ± 0,02) и согласуется с расчётами по "
        "программе ТЕМПА-СК при 61 объёме по расходу, условиям возникновения и периоду колебаний",
        "{bB:5.} Нейросетевое решение воспроизводит численное с погрешностью меньше погрешности дискретизации: "
        "расход — 10{sup:−3} %, период — до 0,11 %, DR — до 2,7 %; колебания возникают раньше на 25 ± 17 с "
        "из-за начального уровня малых отклонений",
        "{bB:6.} Обоснована сетка из 128 объёмов; метод дороже численного (до 35 ч против 13 мин на режим). "
        "Перспектива — {b:параметрический расчёт карт устойчивости} для выбора дросселирования ТВС ВВЭР СКД",
    ], size=14, after=9)


SLIDES = [   # ключ, заголовок, построитель
    ("method", "Методика исследования", s_method),
    ("model", "Математическая модель канала", s_model),
    ("pinn", "Физически информированные нейронные сети (PINN)", s_pinn),
    ("pinn_time", "PINN на длительных интервалах времени", s_pinn_time),
    ("lsfvp", "Невязки: поточечные и конечно-объёмные", s_lsfvp),
    ("solver", "Численное решение модели", s_solver),
    ("network", "Нейросетевое решение на временных окнах", s_network),
    ("res_num", "Верификация численного решения", s_res_num),
    ("res_fixed", "Нейросетевое решение при постоянной мощности", s_res_fixed),
    ("res_ramp", "Нейросетевое решение при увеличении мощности", s_res_ramp),
    ("conclusion", "Заключение", s_conclusion),
]


# ================================================================================================ сборка
def slide_key(slide):
    t = slide.shapes.title
    return t.name[5:] if t is not None and t.name.startswith("deck:") else None


def is_template(slide):
    return any(sh.has_text_frame and any(k in sh.text_frame.text for k in TEMPLATE_TEXTS) for sh in slide.shapes)


def remove_slide(prs, slide):
    lst = prs.slides._sldIdLst
    for sld in list(lst):
        if prs.part.related_part(sld.rId) is slide.part:
            prs.part.drop_rel(sld.rId)
            lst.remove(sld)
            return


def move_after(prs, slide, prev):
    lst = prs.slides._sldIdLst
    ids = list(lst)
    me = next(s for s in ids if prs.part.related_part(s.rId) is slide.part)
    lst.remove(me)
    if prev is None:
        lst.insert(0, me)
    else:
        ids = list(lst)
        pos = next(i for i, s in enumerate(ids) if prs.part.related_part(s.rId) is prev.part)
        lst.insert(pos + 1, me)


def new_slide(prs, key, title):
    layout = next(l for l in prs.slide_layouts if l.name == LAYOUT)
    sl = prs.slides.add_slide(layout)
    for sh in list(sl.placeholders):
        if sh.placeholder_format.idx != 0:
            sh._element.getparent().remove(sh._element)
    t = sl.shapes.title
    t.name = f"deck:{key}"
    t.left, t.top, t.width, t.height = Inches(0.57), Inches(0.06), Inches(10.36), Inches(1.18)
    t.text_frame.text = title
    t.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    return sl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(PPTX))
    ap.add_argument("--out")
    ap.add_argument("--only", help="ключи слайдов через запятую")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None

    prs = Presentation(args.src)
    for s in [s for s in prs.slides if is_template(s) and slide_key(s) is None]:
        remove_slide(prs, s)
    existing = {slide_key(s): s for s in prs.slides if slide_key(s)}
    goals = [s for s in prs.slides if s.shapes.title is not None
             and s.shapes.title.text_frame.text.startswith("Цель и задачи")]
    prev = goals[-1] if goals else list(prs.slides)[2]
    for key, title, build in SLIDES:
        if only and key not in only:
            prev = existing.get(key, prev)
            continue
        if key in existing:
            remove_slide(prs, existing[key])
        sl = new_slide(prs, key, title)
        build(sl)
        move_after(prs, sl, prev)
        prev = sl
    # имена частей слайдов — по порядку: python-pptx называет новый слайд по числу слайдов, и после удаления
    # шаблонных имя может совпасть с существующим (два slide9.xml в архиве — файл испорчен)
    for i, s in enumerate(prs.slides, 1):
        s.part.partname = PackURI(f"/ppt/slides/slide{i}.xml")
    out = Path(args.out or args.src)
    prs.save(out)
    titles = [(s.shapes.title.text_frame.text if s.shapes.title is not None else "—") for s in prs.slides]
    for i, t in enumerate(titles, 1):
        print(f"{i:2d}. {t}")


if __name__ == "__main__":
    main()
