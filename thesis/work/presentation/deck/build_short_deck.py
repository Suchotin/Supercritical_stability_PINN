"""Сокращение вводной части и новые слайды по отзыву научного руководителя (25.10.2026: выступление на 7 минут).

1) Слайд «Постановка задачи» — дубликат слайда «Методика исследования», сделанный автором (слайд 5): левая часть
   (канал и контур обратной связи) не меняется, справа вместо рисунка — математическая постановка: уравнения
   У. Амброзини с граничными условиями, закон мощности, числа N_SPC и N_TPC и допущения модели (те же формулировки,
   что на слайде численного решения). Правится сам слайд (по просьбе автора), заголовок — «Постановка задачи».
2) «PINN и законы сохранения» — новый слайд сразу после слайда LSFVP-PINN: cPINN и LSFVP-PINN кратко, только
   главное (рисунки со слайдов cPINN и LSFVP-PINN, по одной строке о каждом подходе, итог примера статьи Zhang и
   др. из таблицы и вывод для работы). Прежние слайды не меняются — автор выберет.
3) «Нейросетевое решение во всех режимах» — новый слайд после слайда «…при увеличении мощности»: расход на входе на
   всём интервале расчёта в восьми режимах (plot_assets.py res_all).
4) «Преимущества и недостатки PINN» — новый слайд перед заключением: по 4 пункта в сравнении с численным решением
   (числа — ВКР, пп. 5.3, 6.1–6.3: точность, затраты 35 ч / 180 ч против 4–13 мин, раннее возникновение колебаний) и
   вычислительный сервер (cvh100: 4 × NVIDIA H100 80 ГБ HBM3, Intel Xeon Platinum 8468, 50 ядер, 886 ГБ ОЗУ, Ubuntu
   22.04, Python 3.10, PyTorch 2.9.1, CUDA 12.8 — запрос nvidia-smi, lscpu, free 25.10.2026; float64 и три расчёта на
   одном ГПУ — ВКР, пп. 4.4, 5.3).
5) Слайд «Нейросетевое решение на временных окнах» (26.10.2026, просьба автора; только по --only train_points): под
   схемой сети — рисунок точек обучения в осях z*–t* в стиле рисунка cPINN (tex_assets.py: fig_train_points; центры
   КО и вход z* = 0 в моменты окна — по паспорту V5, work/chapter2/implementation-facts-v5.md). Фигуры «nw:points*»
   пересобираются, остальное на слайде не меняется; подпись, если уже есть, сохраняется (её правит автор).
6) Там же (26.10.2026; только по --only sep_where): под формулой разделённой сети — пояснение «где» к ξ и ζ
   (tex_assets.py: eq_sep_where) мельче формул; «Функционал» и пункты ниже сдвигаются вниз.

Новые слайды опознаются по именам заголовков deck:statement, deck:conservation_short, deck:res_all, deck:proscons;
повторный запуск пересобирает их. После запуска — renumber_captions.py.

Запуск из каталога deck/ (презентация закрыта в PowerPoint):
    uv run --no-project --with python-pptx --with pillow python build_short_deck.py [--src файл] [--out файл]
"""
import argparse
import io
import sys
from copy import deepcopy
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.enum.text import PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.opc.packuri import PackURI
from pptx.oxml.ns import qn
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
from build_conservation_slides import clear, new_like  # noqa: E402
from build_deck import SIZES, formula, move_after, remove_slide, text  # noqa: E402
from build_residual_slides import Column, by_name, fitted, frame_height  # noqa: E402

ASSUMPTIONS = [   # как на слайде численного решения (там же новое допущение — интегральное уравнение импульса)
    "величины осреднены по сечению канала",
    "свойства воды зависят только от энтальпии (25 МПа)",
    "нет работы сил давления, диссипации и теплопроводности вдоль канала",
    "равномерный нагрев, без учёта теплоёмкости стенки",
]


def statement(sl):
    """Справа на дубликате слайда методики — математическая постановка задачи."""
    sl.shapes.title.text_frame.text = "Постановка задачи"
    for sh in [sh for sh in sl.shapes if sh.name.startswith("st:")]:
        sh._element.getparent().remove(sh._element)
    c = Column(sl, 7.2, 5.65, 1.28)
    c.text("st:eq-head", "{b:Уравнения сохранения} (У. Амброзини, 2011):", 13)
    c.formula("st:eq", "eq_ambrosini", 12, indent=0.1)
    c.formula("st:bc", "eq_bc", 11, gap=0.1, indent=0.1)
    c.text("st:power-head", "{b:Мощность} растёт с постоянной скоростью:", 13, gap=0.1)
    c.formula("st:power", "eq_power", 11.5, indent=0.1)
    c.text("st:num-head", "{b:Безразмерные числа} – оси карты устойчивости (рис. 1):", 13, gap=0.1)
    c.formula("st:num", "eq_numbers", 12, indent=0.1)
    c.text("st:assume-head", "{b:Допущения}", 13, gap=0.1)
    c.text("st:assume", ASSUMPTIONS, 11, bullet="•", after=2)
    return c.y


def conservation_short(sl, lsfvp_blob, fig_h=2.55):
    """Вторая редакция (25.10.2026, просьба автора): рисунки остаются, под каждым — главная формула подхода
    (PINN — невязка в точках коллокации; cPINN — слагаемое равенства потоков на границах подобластей; LSFVP-PINN —
    невязка баланса контрольного объёма и функционал)."""
    clear(sl)
    sl.shapes.title.text_frame.text = "PINN и законы сохранения"
    t = text(sl, 0.6, 1.24, 3.3, 0.4, "Закон сохранения величины {i:u}:", size=13)
    t.name = "cs:law-text"
    f = formula(sl, "eq8_law", 3.85, 1.16, pt=13)
    f.name = "cs:law"
    t = text(sl, 7.3, 1.24, 5.5, 0.4, "{i:f}({i:u}) – поток, {i:q} – источник", size=12)
    t.name = "cs:law-note"
    top = (f.top + f.height)/914400 + 0.1
    # ---- слева: PINN и cPINN
    left = Column(sl, 0.45, 6.2, top)
    pic = sl.shapes.add_picture(str(HERE/"assets"/"fig_pinn_cpinn_v2.png"), 0, 0, height=Inches(fig_h))
    pic.left = Inches(0.45 + 6.2/2) - pic.width//2
    left.picture("cs:fig-a", pic, gap=0)
    left.text("cs:cap-a", "Рисунок 9 – Точки, в которых вычисляются слагаемые функционала: а – PINN (M. Raissi и др., "
              "2019); б – cPINN (A. Jagtap и др., 2020)", 11, gap=0.02, align=PP_ALIGN.CENTER, after=0)
    for key, label, asset in (("pinn", "{bB:PINN} – невязка в точках коллокации, баланс между ними не гарантирован",
                               "eq8_pinn"),
                              ("cpinn", "{bB:cPINN} – своя сеть в каждой подобласти, на границах – равенство потоков",
                               "eq11_flux")):
        y0 = left.y + 0.08                         # строка: пояснение слева, формула справа, по центру строки
        t = text(sl, 0.45, y0, 2.55, 1.0, label, size=11.5)
        t.name = f"cs:{key}"
        fitted(t)
        f = formula(sl, asset, 3.05, y0, pt=11)
        f.name = f"cs:{key}-eq"
        th, fh = t.height, f.height
        if fh < th:
            f.top = t.top + (th - fh)//2
        else:
            t.top = f.top + (fh - th)//2
        left.y = max(t.top + th, f.top + fh)/914400
    # ---- справа: LSFVP-PINN
    right = Column(sl, 6.95, 5.9, top)
    pic = sl.shapes.add_picture(io.BytesIO(lsfvp_blob), 0, 0, height=Inches(fig_h))
    pic.left = Inches(6.95 + 5.9/2) - pic.width//2
    right.picture("cs:fig-b", pic, gap=0)
    right.text("cs:cap-b", "Рисунок 10 – Локальные объёмы LSFVP-PINN (Zhang и др., 2026)", 11, gap=0.02,
               align=PP_ALIGN.CENTER, after=0)
    # третья редакция (25.10.2026, просьба автора): вместо примера диффузии и вывода внизу — метод словами:
    # реконструкция по МНК на грани и вычисление потоков (Zhang и др., 2026, разд. 2.3–2.4)
    right.text("cs:lsfvp", [
        "{bB:LSFVP-PINN} – балансы локальных контрольных объёмов:",
        "{bB:1.} у каждой точки сети – свой объём {i:V}{isub:i} с собственными гранями",
        "{bB:2.} на грани – многочлен 2-й степени по значениям сети в радиусе {i:r}{isub:e} (взвешенный МНК)",
        "{bB:3.} его значение на грани даёт поток {i:F}{isub:f} = {i:f}({i:u}{isub:f}), из потоков – невязка баланса:",
    ], 11, gap=0.06, after=2)
    right.formula("cs:lsfvp-eq", "eq9_res", 11, gap=0.02)
    right.text("cs:lsfvp-note", "{bB:4.} грани соседних объёмов не совпадают – потоки не сокращаются", 11, gap=0.02)
    return left.y, right.y


def duplicate(prs, src, key):
    """Копия слайда src со всеми фигурами и рисунками (новые id фигур, связи с теми же изображениями) сразу после src;
    если копия с именем заголовка key уже есть, она удаляется и создаётся заново."""
    old = by_name(prs, key)
    if old is not None:
        remove_slide(prs, old)
    dst = new_like(prs, src, key)
    move_after(prs, dst, src)
    dst.shapes.title.text_frame.text = src.shapes.title.text_frame.text
    tree = dst.shapes._spTree
    next_id = max(int(e.get("id")) for e in tree.iter() if e.tag.endswith("}cNvPr")) + 1
    for sh in src.shapes:
        if sh._element is src.shapes.title._element:
            continue
        el = deepcopy(sh._element)
        for c in el.iter():
            if c.tag.endswith("}cNvPr"):
                c.set("id", str(next_id))
                next_id += 1
            if c.tag.endswith("}blip"):
                rid = c.get(qn("r:embed"))
                part = src.part.related_part(rid)
                c.set(qn("r:embed"), dst.part.relate_to(part, RT.IMAGE))
        tree.insert_element_before(el, "p:extLst")
    return dst


def merge67(prs):
    """Копия-объединение слайдов «PINN на длительных интервалах времени» и «PINN и законы сохранения» (просьба автора
    28.10.2026; cPINN не упоминается — «просто про виртуальные объёмы»). Исходные слайды не меняются; копия ставится
    после слайда законов сохранения и опознаётся по имени заголовка deck:pinn_merged (повторный запуск пересоздаёт её).
    Слева — длительные интервалы: рисунок автоколебаний (Chen и др.) с пунктами автора, схема окон, формула окна; справа —
    закон сохранения, PINN, рисунок LSFVP-PINN, виртуальные объёмы, вывод работы. Номера рисунков 5–7 — как если бы
    копия заменила оба слайда (после выбора автора — renumber_captions.py)."""
    import re
    s6, s7, s15 = by_name(prs, "deck:pinn_time"), by_name(prs, "deck:conservation_short"), by_name(prs, "deck:proscons")
    old = by_name(prs, "deck:pinn_merged")
    if old is not None:
        remove_slide(prs, old)
    dst = new_like(prs, s7, "deck:pinn_merged")
    move_after(prs, dst, s7)
    dst.shapes.title.text_frame.text = "PINN: длительные процессы и законы сохранения"
    tree = dst.shapes._spTree
    ids = [max(int(e.get("id")) for e in tree.iter() if e.tag.endswith("}cNvPr")) + 1]
    E = 914400

    def copy(src, name):
        sh = next(x for x in src.shapes if x.name == name)
        el = deepcopy(sh._element)
        for c in el.iter():
            if c.tag.endswith("}cNvPr"):
                c.set("id", str(ids[0]))
                ids[0] += 1
            if c.tag.endswith("}blip"):
                c.set(qn("r:embed"), dst.part.relate_to(src.part.related_part(c.get(qn("r:embed"))), RT.IMAGE))
        tree.insert_element_before(el, "p:extLst")
        return next(x for x in dst.shapes if x._element is el)

    def place(sh, x, y, w=None, h=None):
        sh.left, sh.top = int(x*E), int(y*E)
        if w is not None:
            sh.width = int(w*E)
        if h is not None:
            sh.height = int(h*E)
        return sh

    def pt(sh, size):
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(size)
        return sh

    def renum(sh, n):
        r = sh.text_frame.paragraphs[0].runs[0]
        r.text = re.sub(r"^Рисунок(\s|\xa0)*\d+", "Рисунок\xa0%d" % n, r.text)
        return sh

    bot = lambda sh: (sh.top + sh.height)/E
    pic = lambda sh, x, y, w: place(sh, x, y, w, w*sh.height/sh.width)

    # ---- слева: длительные интервалы
    xl, wl = 0.61, 6.09
    head = place(copy(s15, "pc:pro-head"), xl, 1.22, wl)
    head.text_frame.paragraphs[0].runs[0].text = "Длительные интервалы времени"
    fig = pic(copy(s6, "src_chen_collapse"), xl + 0.05, bot(head) + 0.04, 2.85)
    bul = place(copy(s6, "TextBox 4"), xl + 3.0, fig.top/E, wl - 3.0)
    paras = bul.text_frame.paragraphs
    if len(paras) == 3 and not paras[1].text.strip():           # пустой абзац-разрядка между пунктами — убрать
        paras[1]._p.getparent().remove(paras[1]._p)
    for r in paras[-1].runs:                                      # опечатка автора: «начальным условие»
        r.text = r.text.replace("начальным условие\xa0", "начальным условием\xa0")
    fitted(pt(bul, 12))
    cap = place(renum(pt(copy(s6, "TextBox 8"), 10.5), 5), xl, max(bot(fig), bot(bul)) + 0.02, wl)
    fitted(cap)
    win = copy(s6, "fig_windows")
    pic(win, xl + (wl - 5.5)/2, bot(cap) + 0.08, 5.5)
    capw = fitted(place(pt(copy(s6, "TextBox 6"), 10.5), xl, bot(win), wl))
    eq = copy(s6, "eq_window_simple")
    place(eq, xl + (wl - eq.width/E)/2, bot(capw) + 0.08)
    lag = fitted(place(pt(copy(s6, "TextBox 10"), 10.5), xl, bot(eq) + 0.02, wl))
    # ---- справа: законы сохранения (без cPINN)
    xr, wr = 6.95, 5.9
    head = place(copy(s15, "pc:pro-head"), xr, 1.22, wr)
    head.text_frame.paragraphs[0].runs[0].text = "Законы сохранения"
    lawt = fitted(place(copy(s7, "cs:law-text"), xr, bot(head) + 0.04, 2.75))
    law = copy(s7, "cs:law")
    place(law, xr + 2.75, lawt.top/E + (lawt.height - law.height)/2/E)
    pinn = fitted(place(pt(copy(s7, "cs:pinn"), 12), xr, max(bot(lawt), bot(law)) + 0.06, wr))
    figl = pic(copy(s7, "cs:fig-b"), xr + (wr - 3.4)/2, bot(pinn) + 0.06, 3.4)
    capl = fitted(place(renum(pt(copy(s7, "cs:cap-b"), 10.5), 7), xr, bot(figl) + 0.02, wr))
    ls = place(pt(copy(s7, "cs:lsfvp"), 12), xr, bot(capl) + 0.08, wr)
    runs = ls.text_frame.paragraphs[0].runs                      # без формулы невязки и МНК (они в подписи) — вывод
    runs[1].text = ("\xa0– невязка балансов виртуальных контрольных объёмов с\xa0собственными гранями и\xa0потоками: "
                    "баланс между соседними объёмами выполняется лишь\xa0приближённо")
    for r in runs[2:]:
        r._r.getparent().remove(r._r)
    fitted(ls)
    ours = fitted(place(pt(copy(s7, "cs:ours"), 12), xr, bot(ls) + 0.08, wr))
    return dst, bot(lag), bot(ours)


def conservation_sentence(prs):
    """Дубль слайда «PINN и законы сохранения» (просьба автора 25.10.2026: «сохрани всё, что есть, сделай дубль и вместо
    списка всё в одно предложение кратко»): исходный слайд не меняется; в копии вместо строки о задаче диффузии и
    вывода внизу — одно предложение о методе LSFVP-PINN (МНК на грани, поток, невязка, несокращение потоков), под ним
    прежняя формула невязки."""
    src = by_name(prs, "deck:conservation_short")
    sl = duplicate(prs, src, "deck:conservation_short_v2")
    shapes = {sh.name: sh for sh in sl.shapes}
    for name in ("cs:diffusion", "cs:ours"):
        shapes[name]._element.getparent().remove(shapes[name]._element)
    lead = shapes["cs:lsfvp"]
    x, y, w = lead.left/914400, lead.top/914400, lead.width/914400
    lead._element.getparent().remove(lead._element)
    t = text(sl, x, y, w, 1.0, "{bB:LSFVP-PINN} – невязка баланса объёма, потоки через грани которого – значения "
             "многочлена, построенного взвешенным МНК по значениям сети в радиусе {i:r}{isub:e}, но у соседних "
             "объёмов свои грани, и их потоки не сокращаются:", size=12)
    t.name = "cs:lsfvp"
    fitted(t)
    eq = shapes["cs:lsfvp-eq"]
    eq.top = t.top + t.height + Inches(0.02)
    return sl, (eq.top + eq.height)/914400


def drop_shapes(sl, cond):
    """Убрать фигуры слайда по условию и картинки, на которые больше никто не ссылается (иначе остаются в файле)."""
    for sh in [sh for sh in sl.shapes if cond(sh)]:
        sh._element.getparent().remove(sh._element)
    xml = etree.tostring(sl._element).decode()
    for rId in [rId for rId, r in sl.part.rels.items() if r.reltype == RT.IMAGE and f'"{rId}"' not in xml]:
        sl.part.drop_rel(rId)


def train_points(prs):
    """Рисунок точек обучения в осях z–t (fig_train_points) под схемой сети на слайде «Нейросетевое решение на
    временных окнах» (просьба автора 26.10.2026). Прочие фигуры слайда, в том числе схема сети автора, не меняются.
    Подпись nw:points-caption, если уже есть, сохраняется — её текст автор правит сам (26.10: «Область обучения…»);
    при пересборке рисунок сохраняет высоту, верх и центр прежнего (автор их подправляет)."""
    sl = by_name(prs, "deck:network")
    old = next((sh for sh in sl.shapes if sh.name == "nw:points"), None)   # размер и место, заданные автором
    old = None if old is None else (old.left + old.width//2, old.top, old.height)   # центр, верх, высота
    drop_shapes(sl, lambda sh: sh.name == "nw:points")
    plain = lambda sh: sh.text_frame.text.replace("\xa0", " ")   # в подписях автора неразрывные пробелы
    cap17 = next(sh for sh in sl.shapes if sh.has_text_frame and not sh.name.startswith("nw:")
                 and plain(sh).startswith("Рисунок") and "временном окне" in plain(sh))
    x0, w0 = cap17.left/914400, cap17.width/914400
    top = (cap17.top + cap17.height)/914400 + 0.04
    cap = next((sh for sh in sl.shapes if sh.name == "nw:points-caption"), None)
    if cap is None:
        cap = text(sl, x0, top, w0, 0.3, "Рисунок\xa018\xa0– Точки обучения сети на\xa0{i:k}-м окне: центры КО и\xa0"
                   "вход канала", size=11, align=PP_ALIGN.CENTER, after=0)
        cap.name = "nw:points-caption"
        fitted(cap)
    if old is not None:                                   # пересборка: рисунок встаёт на место прежнего, подпись не трогаем
        pic = sl.shapes.add_picture(str(HERE/"assets"/"fig_train_points.png"), 0, old[1], height=old[2])
        pic.left = old[0] - pic.width//2
        pic.name = "nw:points"
        return old[2]/914400, (cap.top + cap.height)/914400
    fh = min(SIZES["fig_train_points"][1], 7.02 - cap.height/914400 - 0.02 - top)   # не крупнее натурального
    pic = sl.shapes.add_picture(str(HERE/"assets"/"fig_train_points.png"), 0, Inches(top), height=Inches(fh))
    pic.left = Inches(x0 + w0/2) - pic.width//2
    pic.name = "nw:points"
    cap.top = pic.top + pic.height + Inches(0.02)
    return fh, (cap.top + cap.height)/914400


def sep_where(prs):
    """Под формулой разделённой сети на том же слайде — пояснение «где» к ξ и ζ (eq_sep_where, формулировки ВКР,
    гл. 4; просьба автора 26.10.2026; слова — Montserrat) мельче формул: не больше 12 пт и не шире текста колонки.
    Заголовок
    «Функционал», его формула и пункты ниже сдвигаются вниз; зазор над «Функционалом» сокращён до 0,12 дюйма,
    чтобы низ пунктов остался не ниже 7,0 дюйма; остальные зазоры прежние. Повторный запуск пересобирает
    пояснение и ставит пункты так же."""
    sl = by_name(prs, "deck:network")
    eq_sep = next(sh for sh in sl.shapes if sh.name == "eq_sep")
    old = next((sh for sh in sl.shapes if sh.name == "nw:sep-where"), None)
    head = next(sh for sh in sl.shapes if sh.has_text_frame and sh.text_frame.text.startswith("Функционал"))
    eq_loss = next(sh for sh in sl.shapes if sh.name == "eq_loss")
    items = next(sh for sh in sl.shapes if sh.has_text_frame and sh.text_frame.text.startswith("оптимизация"))
    above = old if old is not None else eq_sep
    gap = min(head.top - (above.top + above.height), Inches(0.12))    # зазор над «Функционалом» — не больше 0,12
    d_loss, d_items = eq_loss.top - head.top, items.top - eq_loss.top
    drop_shapes(sl, lambda sh: sh.name == "nw:sep-where")
    w_max = (items.left + items.width - eq_sep.left)/914400 - 0.05    # до правого края текста колонки
    pt = min(12, 12*w_max/SIZES["eq_sep_where"][0])
    f = formula(sl, "eq_sep_where", eq_sep.left/914400, (eq_sep.top + eq_sep.height)/914400 + 0.02, pt=pt)
    f.name = "nw:sep-where"
    head.top = f.top + f.height + gap
    eq_loss.top = head.top + d_loss
    items.top = eq_loss.top + d_items
    tf = items.text_frame                                             # низ текста пунктов по метрикам Montserrat
    w = (items.width - (tf.margin_left or 91440) - (tf.margin_right or 91440))/12700
    return pt, items.top/914400 + frame_height(tf, w) + 0.1


# Пояснение «где» к формулам способа полуволн — обычным текстом (просьба автора 29.10.2026: «сделай текстовый блок
# реальным текстом»; вместо картинки eq_hw_where; черта поясняется явно — автору было непонятно, что такое t̄).
# Виды прогонов: W — слова (Montserrat), I — обозначение курсивом, U — прямо (скобки, знаки, ln, цифры), SI/SU — нижний
# индекс курсивом/прямо. Обозначения — Times New Roman, как в формуле над пояснением (в Montserrat нет σ, τ, δ).
HW_WHERE_TEXT = [
    [("W", "где\t"), ("I", "j"), ("W", " – номер полуволны: участка "), ("I", "δ"), ("SU", "ст"),
     ("W", " между переходами через нуль;")],
    [("I", "t"), ("SI", "j"), ("W", " – момент наибольшего "), ("U", "|"), ("I", "δ"), ("SU", "ст"), ("U", "|"),
     ("W", " в полуволне, "), ("I", "τ"), ("SI", "j"), ("W", " – её длительность;")],
    [("W", "черта – среднее по "), ("I", "n"), ("W", " полуволнам, например "), ("I", "t\u0304"),
     ("U", "\xa0=\xa0("), ("I", "t"), ("SU", "1"), ("U", "\xa0+\xa0…\xa0+\xa0"), ("I", "t"), ("SI", "n"), ("U", ")/"),
     ("I", "n"), ("W", ";")],
    [("I", "σ\u0302"), ("W", " – инкремент: наклон прямой, проведённой по точкам "), ("U", "("), ("I", "t"), ("SI", "j"),
     ("U", ", ln\xa0"), ("I", "a"), ("SI", "j"), ("U", ")"), ("W", " методом наименьших квадратов")],
]


# Пояснение «где» к формулам величин табл. 4 на копии слайда «Нейросетевое решение при увеличении мощности»
# (просьба автора 29.10.2026: вместо текста об опережении — формулы, по которым величины найдены; оформление — как
# пояснение на копии слайда постоянной мощности, которое автор поправил сам). B — слова синим.
RAMP_WHERE_TEXT = [   # 29.10: без слова «цикл» (автор: для колебаний так не пишут) — «период колебаний»
    [("W", "где\t"), ("I", "θ"), ("W", " – нейросетевое решение, без индекса – численное;")],
    [("W", "черта – среднее от 20 с до более раннего из двух "), ("I", "t"), ("SU", "on"), ("W", ";")],
    [("I", "t"), ("SU", "1"), ("U", "\xa0=\xa0"), ("I", "t"), ("SU", "on"), ("U", ", …, "), ("I", "t"), ("SU", "4"),
     ("W", " – моменты первых четырёх максимумов "), ("I", "N"), ("SU", "TPC"), ("W", " после 20 с;")],
    [("I", "k"), ("W", " – номер периода (от максимума расхода до следующего), "), ("I", "A"), ("SI", "k"),
     ("W", " – полуразмах расхода в нём относительно квазистационарного;")],
    [("I", "X"), ("W", " – "), ("I", "N"), ("SU", "TPC"), ("U", "("), ("I", "t"), ("SU", "on"), ("U", ")"), ("W", ", "), ("I", "P"),
     ("W", " или "), ("U", "DR"), ("SI", "k"), ("W", "; для "), ("U", "DR"), ("SI", "k"),
     ("W", " – в одни и те же моменты, среднее по периодам")],
]

# 29.10, 14:20: сокращённый вариант (автор убрал из формул СКО, E_t, E_X — «черта» и X больше не нужны) и короткое
# пояснение опережения перед формулой ∫σdt = ln K_A (eq_shift; ВКР, п. 6.2, формула ch3-shift)
RAMP_WHERE_SHORT = [
    [("W", "где\t"), ("I", "θ"), ("W", " – нейросетевое решение, без индекса – численное;")],
    [("I", "t"), ("SU", "1"), ("U", "\xa0=\xa0"), ("I", "t"), ("SU", "on"), ("U", ", …, "), ("I", "t"), ("SU", "4"),
     ("W", " – моменты первых четырёх максимумов "), ("I", "N"), ("SU", "TPC"), ("W", " после 20 с;")],
    [("I", "k"), ("W", " – номер периода (от максимума расхода до следующего), "), ("I", "A"), ("SI", "k"),
     ("W", " – полуразмах расхода в нём относительно квазистационарного")],
]
SHIFT_TEXT = [[("B", "Колебания в нейросетевом решении возникают раньше"), ("W", " на "), ("U", "Δ"), ("I", "t"),
               ("W", ": их амплитуда в "), ("I", "K"), ("SI", "A"), ("W", " раз больше, а инкремент "),
               ("I", "σ"), ("W", " тот же:")]]


def rich_text(sl, x, y, w, paras, size, hang=0.0, color="404040"):
    """Надпись из абзацев с прогонами разного вида (см. HW_WHERE_TEXT); hang — выступ первой строки первого абзаца
    («где» слева, пояснения выровнены по одной линии, после «где» — табуляция до левого поля)."""
    E = 914400
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(1))
    tf = tb.text_frame
    tf.word_wrap = True
    for k, segs in enumerate(paras):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(hang*E)))
        pPr.set("indent", str(-int(hang*E)) if k == 0 else "0")
        if k == 0 and hang:                                    # табуляция после «где» — ровно до левого поля
            etree.SubElement(etree.SubElement(pPr, qn("a:tabLst")), qn("a:tab"), pos=str(int(hang*E)), algn="l")
        p.line_spacing = 1.0
        p.space_after = Pt(0)
        for kind, t in segs:
            r = p.add_run()
            r.text = t
            r.font.size = Pt(size)
            r.font.name = "Montserrat" if kind in ("W", "B") else "Times New Roman"
            r.font.italic = kind in ("I", "SI")
            r.font.color.rgb = RGBColor.from_string("0055BB" if kind == "B" else color)
            rPr = r._r.get_or_add_rPr()
            rPr.set("lang", "ru-RU")
            if kind in ("SI", "SU"):
                rPr.set("baseline", "-25000")
    return fitted(tb)


def fixed_hw(prs, pt_eq=13, pt_where=10.5, hang=0.34):
    """Копия слайда «Нейросетевое решение при постоянной мощности» (deck:res_fixed) с формулами, по которым на самом
    деле найдены инкремент, период и DR (просьба автора 29.10.2026): вместо определения DR = A_{n+1}/A_n = e^{σP}
    (eq_dr) и строки «DR < 1 …» — способ полуволн (eq_hw: δ_ст, a_j, σ̂ методом наименьших квадратов, P = 2τ̄,
    DR = e^{σ̂P}; ВКР, п. 6.1; rb_lib.decay_by_halfwaves) и пояснение «где» обычным текстом (HW_WHERE_TEXT).
    Заголовок блока — «Период и коэффициент затухания (Decay Ratio) за период:». Рисунок, текст сверху, таблица и
    выводы — как у автора. Копия ставится сразу после исходного слайда (deck:res_fixed_hw; повторный запуск
    пересоздаёт её). Возвращает низ пояснения и верх подписи таблицы."""
    E = 914400
    src = by_name(prs, "deck:res_fixed")
    dst = duplicate(prs, src, "deck:res_fixed_hw")
    if src.has_notes_slide:                                  # заметки докладчика — те же (duplicate их не переносит)
        a, b = src.notes_slide.notes_placeholder, dst.notes_slide.notes_placeholder
        if a is not None and b is not None:
            b._element.replace(b._element.txBody, deepcopy(a._element.txBody))
    plain = lambda sh: sh.text_frame.text.replace("\xa0", " ") if sh.has_text_frame else ""
    head = next(sh for sh in dst.shapes if plain(sh).startswith("Коэффициент затухания"))
    cap = next(sh for sh in dst.shapes if plain(sh).startswith("Таблица"))
    drop_shapes(dst, lambda sh: sh.name == "eq_dr" or plain(sh).startswith("DR < 1"))
    r0 = head.text_frame.paragraphs[0].runs[0]
    r0.text = r0.text.replace("Коэффициент затухания", "Период и\xa0коэффициент затухания")
    fitted(head)
    x0, w0 = head.left/E, head.width/E
    f = formula(dst, "eq_hw", 0, (head.top + head.height)/E + 0.04, pt=pt_eq, center=x0 + w0/2)
    f.name = "fx:hw"
    g = rich_text(dst, x0, (f.top + f.height)/E + 0.02, w0 + 0.1, HW_WHERE_TEXT, pt_where, hang=hang)   # до 12,95
    g.name = "fx:hw-where"
    return (g.top + g.height)/E, cap.top/E


def fixed_hw_where(prs, pt_where=10.5, hang=0.34):
    """На готовой копии deck:res_fixed_hw — пояснение «где» обычным текстом (HW_WHERE_TEXT) вместо прежнего (картинки
    eq_hw_where или надписи) на том же месте под формулой fx:hw; остальные фигуры копии не трогаются (автор правит
    слайды сам; fixed_hw пересоздал бы копию с исходного слайда). Возвращает низ пояснения и верх подписи таблицы."""
    E = 914400
    sl = by_name(prs, "deck:res_fixed_hw")
    plain = lambda sh: sh.text_frame.text.replace("\xa0", " ") if sh.has_text_frame else ""
    f = next(sh for sh in sl.shapes if sh.name == "fx:hw")
    head = next(sh for sh in sl.shapes if plain(sh).startswith("Период и"))
    cap = next(sh for sh in sl.shapes if plain(sh).startswith("Таблица"))
    drop_shapes(sl, lambda sh: sh.name == "fx:hw-where")
    g = rich_text(sl, head.left/E, (f.top + f.height)/E + 0.02, head.width/E + 0.1, HW_WHERE_TEXT, pt_where, hang=hang)
    g.name = "fx:hw-where"
    return (g.top + g.height)/E, cap.top/E


def ramp_def(prs, pt_head=13, pt_eq=12, pt_where=10.5, hang=0.34):
    """Копия слайда «Нейросетевое решение при увеличении мощности» (deck:res_ramp) с формулами, по которым найдены
    величины табл. 4 (просьба автора 29.10.2026): вместо текста об опережении (надписи «Колебания в нейросетевом
    решении возникают раньше…», формула eq_shift, пункты под ней) — заголовок «Величины таблицы 4:», формулы eq_ramp_def
    и пояснение «где» обычным текстом (RAMP_WHERE_TEXT). Рисунок, подпись, таблица и заметки — как у автора. Копия
    ставится сразу после исходного слайда (deck:res_ramp_def; повторный запуск пересоздаёт её). Возвращает низ пояснения."""
    E = 914400
    src = by_name(prs, "deck:res_ramp")
    dst = duplicate(prs, src, "deck:res_ramp_def")
    if src.has_notes_slide:                                  # заметки докладчика — те же (duplicate их не переносит)
        a, b = src.notes_slide.notes_placeholder, dst.notes_slide.notes_placeholder
        if a is not None and b is not None:
            b._element.replace(b._element.txBody, deepcopy(a._element.txBody))
    plain = lambda sh: sh.text_frame.text.replace("\xa0", " ") if sh.has_text_frame else ""
    tbl = next(sh for sh in dst.shapes if sh.has_table)
    old = [sh for sh in dst.shapes if sh.name == "eq_shift" or plain(sh).startswith(("Колебания в нейросетевом",
                                                                                      "сдвиг по этому условию"))]
    x0, y0, w0 = min(sh.left for sh in old)/E, min(sh.top for sh in old)/E, max(sh.width for sh in old)/E
    drop_shapes(dst, lambda sh: any(sh._element is o._element for o in old))
    head = rich_text(dst, x0, y0, w0, [[("B", "Величины таблицы 4"), ("W", ":")]], pt_head)
    head.name = "fx:ramp-head"
    f = formula(dst, "eq_ramp_def", 0, (head.top + head.height)/E + 0.04, pt=pt_eq, center=x0 + w0/2)
    f.name = "fx:ramp"
    g = rich_text(dst, x0, (f.top + f.height)/E + 0.02, w0 + 0.1, RAMP_WHERE_TEXT, pt_where, hang=hang)
    g.name = "fx:ramp-where"
    return (tbl.top + tbl.height)/E, (g.top + g.height)/E


def ramp_where(prs, pt_where=10.5, hang=0.34):
    """На готовой копии deck:res_ramp_def — пояснение «где» заново по RAMP_WHERE_TEXT на том же месте под формулой
    fx:ramp; остальные фигуры копии не трогаются. Возвращает низ пояснения."""
    E = 914400
    sl = by_name(prs, "deck:res_ramp_def")
    f = next(sh for sh in sl.shapes if sh.name == "fx:ramp")
    old = next(sh for sh in sl.shapes if sh.name == "fx:ramp-where")
    x0, w0 = old.left/E, old.width/E
    drop_shapes(sl, lambda sh: sh.name == "fx:ramp-where")
    g = rich_text(sl, x0, (f.top + f.height)/E + 0.02, w0, RAMP_WHERE_TEXT, pt_where, hang=hang)
    g.name = "fx:ramp-where"
    return (g.top + g.height)/E


def ramp_short(prs, pt_eq=12, pt_where=10.5, pt_text=12, pt_shift=14, hang=0.34):
    """На копии deck:res_ramp_def (29.10, 14:20, автор): формулы без СКО, E_t, E_X (eq_ramp_short) на месте прежних
    (верх и центр — как у fx:ramp, автор их подвинул), под ними сокращённое «где» (RAMP_WHERE_SHORT), затем короткое
    пояснение опережения (SHIFT_TEXT) и формула ∫σdt = ln K_A (eq_shift). Заголовок «Величины таблицы 4:» автор удалил —
    не возвращается; рисунок, подпись и таблица не трогаются. Возвращает низ формулы опережения."""
    E = 914400
    sl = by_name(prs, "deck:res_ramp_def")
    old = next(sh for sh in sl.shapes if sh.name == "fx:ramp")
    top, cx = old.top/E, (old.left + old.width/2)/E
    wh = next(sh for sh in sl.shapes if sh.name == "fx:ramp-where")
    x0 = wh.left/E
    w0 = next(sh for sh in sl.shapes if sh.has_table).width/E + 0.27      # ширина текста колонки (5,45)
    drop_shapes(sl, lambda sh: sh.name in ("fx:ramp", "fx:ramp-where", "fx:shift-text", "fx:shift"))
    f = formula(sl, "eq_ramp_short", 0, top, pt=pt_eq, center=cx)
    f.name = "fx:ramp"
    g = rich_text(sl, x0, (f.top + f.height)/E + 0.02, w0 + 0.1, RAMP_WHERE_SHORT, pt_where, hang=hang)
    g.name = "fx:ramp-where"
    t = rich_text(sl, x0, (g.top + g.height)/E + 0.06, w0, SHIFT_TEXT, pt_text)
    t.name = "fx:shift-text"
    q = formula(sl, "eq_shift", 0, (t.top + t.height)/E + 0.02, pt=pt_shift, center=cx)
    q.name = "fx:shift"
    return (q.top + q.height)/E


# Итоговый слайд из двух половин (просьба автора 29.10.2026: «слева коротко тезисами преимущества и недостатки, справа
# выводы — что проанализировано, составлено численное решение и т. д., тоже коротко»): тексты сокращены по слайдам
# автора «Преимущества и недостатки PINN» и «Заключение» (их формулировки и числа), без блока о сервере.
NB = "\xa0"
FINAL_PRO = [
    ["Точность на уровне погрешности дискретизации: расход до колебаний – до 0,005" + NB + "%, период – до 0,2" + NB
     + "%, DR – до 2,7" + NB + "%"],
    ["Значения и производные в любой момент времени, начальное условие окна выполняется точно"],
    ["Параметры режима – входы сети: одна сеть на семейство режимов и карту устойчивости"],
    ["Прямые и обратные задачи с учётом экспериментальных данных"],
]
FINAL_CON = [
    ["Обучение до 35" + NB + "ч на режим против 4–13" + NB + "мин численного решения"],
    ["Колебания возникают раньше: уровень малых отклонений задаёт порог сходимости на окне (~10", ("sup", "−7"), ")"],
    ["Сложная оптимизация при развитых колебаниях"],
]
FINAL_CONCL = [
    ["Проанализированы колебания волн плотности в ВВЭР СКД: экспериментальных данных мало, новый метод требует "
     "верификации по нормативам"],
    ["Составлена одномерная модель канала с заданным перепадом давления в условиях контрольной задачи МАГАТЭ, её "
     "численное решение – опорное значение"],
    ["Разработан нейросетевой метод: обучение на временных окнах, точное начальное условие окна, конечно-объёмные "
     "балансы, без обучающих данных"],
    ["Численное решение верифицировано (порядок сходимости 1,00" + NB + "±" + NB + "0,02) и согласуется с расчётами "
     "ТЕМПА-СК при 61" + NB + "объёме"],
    ["Нейросетевое решение отклоняется от численного меньше погрешности дискретизации; колебания возникают раньше на 25"
     + NB + "±" + NB + "17" + NB + "с, период и инкремент совпадают"],
    ["Обоснован выбор сетки из 128" + NB + "объёмов; перспективы – карты устойчивости для выбора дросселирования ТВС "
     "ВВЭР" + NB + "СКД и обратные задачи"],
]


def final_two(prs, pt=13.5, gap=0.14):
    """Отдельный итоговый слайд «Заключение» из двух половин (deck:final_two, после слайда «Заключение»; исходные слайды
    не меняются): слева — «Преимущества» и «Недостатки» тезисами (оформление пунктов и заголовков — со слайда
    «Преимущества и недостатки PINN»), справа — «Выводы» с номерами (оформление — со слайда «Заключение»). Заметки —
    заметки обоих слайдов. Возвращает низ левой и правой половин."""
    E = 914400
    pc, cc = by_name(prs, "deck:proscons"), by_name(prs, "deck:conclusion")
    old = by_name(prs, "deck:final_two")
    if old is not None:
        remove_slide(prs, old)
    dst = new_like(prs, cc, "deck:final_two")
    move_after(prs, dst, cc)
    dst.shapes.title.text_frame.text = "Заключение"
    tree = dst.shapes._spTree
    ids = [max(int(e.get("id")) for e in tree.iter() if e.tag.endswith("}cNvPr")) + 1]

    def copy(src, name):
        el = deepcopy(next(x for x in src.shapes if x.name == name)._element)
        for c in el.iter():
            if c.tag.endswith("}cNvPr"):
                c.set("id", str(ids[0]))
                ids[0] += 1
        tree.insert_element_before(el, "p:extLst")
        return next(x for x in dst.shapes if x._element is el)

    def fill(sh, paras, size, numbered=False):
        """Абзацы по образцу первого абзаца надписи: прогон номера — как первый прогон образца, текст — как последний."""
        body = sh._element.txBody
        ps = body.findall(qn("a:p"))
        tpl = ps[0]
        runs = tpl.findall(qn("a:r"))
        r_num, r_txt = runs[0].find(qn("a:rPr")), runs[-1].find(qn("a:rPr"))
        for q in ps:
            body.remove(q)
        for k, segs in enumerate(paras):
            q = deepcopy(tpl)
            for c in [c for c in q if c.tag in (qn("a:r"), qn("a:br"), qn("a:fld"), qn("a:endParaRPr"))]:
                q.remove(c)
            items = ([("num", f"{k + 1}.")] if numbered else []) + [
                (sg if isinstance(sg, tuple) else ("txt", (" " if numbered and j == 0 else "") + sg))
                for j, sg in enumerate(segs)]
            for kind, t in items:
                r = etree.SubElement(q, qn("a:r"))
                rPr = deepcopy(r_num if kind == "num" else r_txt)
                rPr.set("sz", str(int(round(size*100))))
                if kind == "sup":
                    rPr.set("baseline", "30000")
                r.append(rPr)
                etree.SubElement(r, qn("a:t")).text = t
            body.append(q)
        return fitted(sh)

    def place(sh, x, y, w):
        sh.left, sh.top, sh.width = int(x*E), int(y*E), int(w*E)
        return sh

    bot = lambda sh: (sh.top + sh.height)/E
    xl, wl, xr, wr, y0 = 0.61, 5.99, 6.84, 5.94, 1.30
    h1 = place(copy(pc, "pc:pro-head"), xl, y0, wl)
    pro = fill(place(copy(pc, "pc:pro"), xl, bot(h1), wl), FINAL_PRO, pt)
    h2 = place(copy(pc, "pc:con-head"), xl, bot(pro) + gap, wl)
    con = fill(place(copy(pc, "pc:con"), xl, bot(h2), wl), FINAL_CON, pt)
    h3 = place(copy(pc, "pc:pro-head"), xr, y0, wr)
    h3.text_frame.paragraphs[0].runs[0].text = "Выводы"
    concl = fill(place(copy(cc, "TextBox 2"), xr, bot(h3), wr), FINAL_CONCL, pt, numbered=True)
    notes = [s.notes_slide.notes_text_frame.text for s in (pc, cc) if s.has_notes_slide]
    if notes:
        dst.notes_slide.notes_text_frame.text = "\n\n".join(notes)
    return bot(con), bot(concl)


def res_all(sl):
    sl.shapes.title.text_frame.text = "Нейросетевое решение во всех режимах"
    c = Column(sl, 0.45, 12.4, 1.22)
    pic = sl.shapes.add_picture(str(HERE/"assets"/"res_all.png"), Inches(0.45), 0, width=Inches(12.4))
    c.picture("ra:fig", pic, gap=0)
    c.text("ra:caption", "Рисунок 18 – Расход на входе на всём интервале расчёта при увеличении мощности: численное и "
           "нейросетевое решения", 11, gap=0.02, align=PP_ALIGN.CENTER, after=0)
    c.text("ra:note", "Расход убывает с ростом мощности, затем возникают колебания: при {i:K}{sub:out} = 2 их нет до "
           "3590 с, при {i:K}{sub:out} = 20, {i:N}{sub:SPC} = 0,5 они возникли только в численном решении", 12,
           gap=0.06)
    return c.y


def proscons(sl):
    sl.shapes.title.text_frame.text = "Преимущества и недостатки PINN"
    c = Column(sl, 0.45, 12.4, 1.2)
    c.text("pc:lead", "Нейросетевое решение в сравнении с численным решением той же модели", 13)
    top = c.y + 0.06
    left = Column(sl, 0.45, 6.05, top)
    left.text("pc:pro-head", "{bB:Преимущества}", 14)
    left.text("pc:pro", [
        "точность на уровне погрешности дискретизации: расход до колебаний – 0,005 %, период – 0,11 %, "
        "коэффициент затухания – 2,7 %",
        "решение – гладкая функция времени: значения и производные в любой момент, начальное условие окна "
        "выполняется точно",
        "параметры режима можно сделать входами сети: одна сеть на семейство режимов и карту устойчивости "
        "(перспектива)",
        "та же постановка решает обратные задачи: восстановление коэффициентов замыкающих соотношений по "
        "измерениям (перспектива)",
    ], 13.5, gap=0.06, bullet="•", after=5)
    right = Column(sl, 6.8, 6.05, top)
    right.text("pc:con-head", "{bB:Недостатки}", 14)
    right.text("pc:con", [
        "затраты: обучение до 35 ч на режим против 4–13 мин численного решения",
        "колебания возникают раньше на 11–43 с ({i:N}{sub:TPC}({i:t}{sub:on}) ниже на 1,4 ± 0,8 %): уровень малых "
        "отклонений задают допустимые значения функционала (~10{sup:−7} против 10{sup:−10} у Радо IIA)",
        "при {i:K}{sub:out} = 20, {i:N}{sub:SPC} = 0,5 колебания не воспроизведены, при развитых колебаниях "
        "расчёт может остановиться",
        "много параметров обучения: длина окна, веса и допустимые значения выбраны численными экспериментами",
    ], 13.5, gap=0.06, bullet="•", after=5)
    c = Column(sl, 0.45, 12.4, max(left.y, right.y) + 0.2)
    c.text("pc:hw-head", "{bB:Вычислительный сервер}", 14)
    c.text("pc:hw", [
        "4 × NVIDIA H100 80 ГБ HBM3, процессор Intel Xeon Platinum 8468 (50 ядер), ОЗУ 886 ГБ, Ubuntu 22.04",
        "Python 3.10, PyTorch 2.9.1 (CUDA 12.8), вычисления с двойной точностью (float64)",
        "по три расчёта одновременно на одном ГПУ, обучение 10–35 ч на режим, около 180 ч на восемь режимов",
    ], 12.5, gap=0.04, bullet="•", after=3)
    return left.y, right.y, c.y


def insert(prs, key, ref, after):
    """Слайд с именем заголовка key: найти и очистить или создать с макетом ref и поставить после after."""
    sl = by_name(prs, key)
    if sl is None:
        sl = new_like(prs, ref, key)
        move_after(prs, sl, after)
    else:
        clear(sl)
    return sl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE.parent/"Prezentatsiya_VKR.pptx"))
    ap.add_argument("--out")
    ap.add_argument("--only", default="statement,conservation,res_all,proscons",  # и conservation_sentence
                    help="какие слайды пересобрать (остальные, в том числе с правками автора, не трогаются)")
    args = ap.parse_args()
    only = set(args.only.split(","))

    prs = Presentation(args.src)
    slides = list(prs.slides)
    # 1) дубликат слайда методики (без рисунка справа) — постановка задачи
    st = by_name(prs, "deck:statement")
    if "statement" not in only:
        pass
    elif st is None:
        st = next(s for s in slides if s.shapes.title is not None and s.shapes.title.name == "deck:method"
                  and not any(sh.name == "significance_figure" for sh in s.shapes))
        st.shapes.title.name = "deck:statement"
        print("постановка задачи: низ правой колонки", f"{statement(st):.2f}")
    else:
        print("постановка задачи: низ правой колонки", f"{statement(st):.2f}")
    # 2) законы сохранения кратко — после слайда LSFVP-PINN
    sl = None
    if "conservation" in only:   # рисунок LSFVP — со слайда LSFVP-PINN (если автор его удалил — с самого слайда)
        lsfvp = by_name(prs, "deck:conservation_lsfvp") or by_name(prs, "deck:conservation_short")
        blob = next(sh for sh in lsfvp.shapes if sh.name in ("keep:lsfvp_figure", "cs:fig-b")).image.blob
        sl = insert(prs, "deck:conservation_short", lsfvp, lsfvp)
    for h in ([] if sl is None else (3.2, 3.1, 3.0, 2.9, 2.8, 2.7, 2.6, 2.5, 2.4, 2.3, 2.2)):   # рисунки уменьшаются, пока вывод помещается
        res = conservation_short(sl, blob, h)
        if max(res) <= 6.98:
            break
    if sl is not None:
        print(f"законы сохранения: рисунки {h:.2f} дюйма, низ", ", ".join(f"{v:.2f}" for v in res))
    if "conservation_sentence" in only:
        sl, low = conservation_sentence(prs)
        print(f"дубль законов сохранения: низ формулы LSFVP {low:.2f}")
    if "merge67" in only:
        sl, low_l, low_r = merge67(prs)
        print(f"объединённый слайд 6+7: низ левой колонки {low_l:.2f}, правой {low_r:.2f}")
    if "fixed_hw" in only:
        low, cap_top = fixed_hw(prs)
        print(f"постоянная мощность, способ полуволн: низ пояснения {low:.2f}, верх подписи таблицы {cap_top:.2f}")
    if "ramp_def" in only:
        tb, low = ramp_def(prs)
        print(f"увеличение мощности, формулы табл. 4: низ таблицы {tb:.2f}, низ пояснения {low:.2f}")
    if "final_two" in only:
        low_l, low_r = final_two(prs)
        print(f"итоговый слайд из двух половин: низ слева {low_l:.2f}, справа {low_r:.2f}")
    if "ramp_short" in only:
        print(f"увеличение мощности, сокращённые формулы и опережение: низ {ramp_short(prs):.2f}")
    if "ramp_where" in only:
        print(f"пояснение к формулам табл. 4: низ {ramp_where(prs):.2f}")
    if "fixed_hw_where" in only:
        low, cap_top = fixed_hw_where(prs)
        print(f"пояснение «где» текстом: низ {low:.2f}, верх подписи таблицы {cap_top:.2f}")
    if "train_points" in only:
        fh, low = train_points(prs)
        print(f"точки обучения: рисунок {fh:.2f} дюйма, низ подписи {low:.2f}")
    if "sep_where" in only:
        pt, low = sep_where(prs)
        print(f"пояснение к разделённой сети: {pt:.1f} пт, низ текста пунктов {low:.2f}")
    # 3) все режимы — после слайда «…при увеличении мощности»
    if "res_all" in only:
        ramp = by_name(prs, "deck:res_ramp")
        sl = insert(prs, "deck:res_all", ramp, ramp)
        print("все режимы: низ", f"{res_all(sl):.2f}")
    # 4) преимущества и недостатки — перед заключением
    if "proscons" in only:
        concl = by_name(prs, "deck:conclusion")
        order = list(prs.slides)
        prev = order[order.index(concl) - 1]
        if prev.shapes.title is not None and prev.shapes.title.name == "deck:proscons":
            prev = order[order.index(concl) - 2]
        sl = insert(prs, "deck:proscons", concl, prev)
        print("преимущества и недостатки: низ", ", ".join(f"{v:.2f}" for v in proscons(sl)))

    for i, s in enumerate(prs.slides, 1):   # имена частей по порядку (см. build_deck.py)
        s.part.partname = PackURI(f"/ppt/slides/slide{i}.xml")
    out = Path(args.out or args.src)
    prs.save(out)
    for i, s in enumerate(prs.slides, 1):
        t = s.shapes.title
        print(f"  {i:2d}. {t.text_frame.text if t is not None else '—'}")


if __name__ == "__main__":
    main()
