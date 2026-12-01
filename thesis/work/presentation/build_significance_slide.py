"""Слайд «Актуальность, научная и практическая значимость» по образцу Авдеева (13.10.2026): текст о том, что даёт
разработанный нейросетевой метод и какие перспективы он открывает, справа — рисунок результата метода.

Текст — по отчёту по практике (practice_report, версия 13.10.2026): введение («Научная новизна», «Практическая
ценность»), выводы 5 и 6 заключения, итоговая таблица шестой главы. Рисунок — significance/pinn_result.png
(significance/make_pinn_result_figure.py). Заменяет содержимое, которое собирал build_relevance_slide.py
(карта устойчивости ТВС ВВЭР СКД остаётся в relevance/).

Запуск из thesis/work/presentation:
    uv run --no-project --with python-pptx python build_significance_slide.py [--duplicate] [--src файл] [--out файл]
--duplicate — слайд автора «Актуальность…» не трогать, а вставить сразу после него его копию с новым содержимым
(так сделано 13.10.2026 по просьбе автора). Без флага заполняется сам слайд «Актуальность…». Повторный запуск
пересобирает уже собранный слайд (с рисунком significance_figure), а не добавляет новый.
По умолчанию изменяется Prezentatsiya_VKR.pptx; если он открыт в PowerPoint — закрыть его или указать --out.
"""
import argparse
import copy
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.lang import MSO_LANGUAGE_ID
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE/"significance"/"pinn_result.png"
BLUE = RGBColor(0x00, 0x55, 0xBB)
GRAY = RGBColor(0x40, 0x40, 0x40)
SIZE = 14             # кегль основного текста, пт
CAP_SIZE = 11         # кегль подписи рисунка (4 строки по метрикам Montserrat)
INDENT = Inches(0.4)  # абзацный отступ, как у Авдеева

# Абзацы: список фрагментов (текст, вид); вид: "" — обычный, "b" — синий акцент, "sup", "sub" — верхний и нижний
# индексы, "i" — курсив (обозначения величин, как на рисунке)
PARAGRAPHS = [
    [("Сопротивление дросселирования на входе ТВС ВВЭР СКД выбирают по рассчитанной границе устойчивости, "
      "а экспериментальных данных мало, поэтому нужны независимые методы расчёта колебаний волн плотности "
      "(DWO) с оценённой погрешностью.", "")],
    [("Разработанный физически информированный нейросетевой метод впервые позволил рассчитать возникновение "
      "и развитие DWO ", ""),
     ("только по уравнениям модели канала", "b"),
     (", без экспериментальных и расчётных данных при обучении. Последовательное обучение на временных окнах "
      "обеспечивает расчёт ", ""),
     ("переходных процессов длительностью в тысячи секунд", "b"),
     (". Погрешность нейросетевого решения, оценённая по РБ-166-20, ", ""),
     ("меньше погрешности дискретизации", "b"),
     (" численного решения той же модели: расход до возникновения колебаний — порядка 10", ""),
     ("\u22123", "sup"),
     ("\u00a0%, период и коэффициент затухания за период — не больше 0,11\u00a0и\u00a02,7\u00a0%.", "")],
    [("Непрерывное представление решения открывает перспективу ", ""),
     ("параметрического расчёта карт устойчивости", "b"),
     (" в области тепловых нагрузок, входных температур и гидравлических сопротивлений для выбора "
      "дросселирования ТВС ВВЭР СКД, а добавление измерений в функционал обучения — ", ""),
     ("восстановления неизвестных параметров", "b"),
     (".", "")],
]
# Подпись с расшифровкой обозначений рисунка; K_out и N_SPC — только «параметры режима»: полные термины по ВКР
# («коэффициент местного сопротивления выхода», «число недогрева до псевдофазового перехода») давали 6 строк
CAPTION = [
    ("Рисунок 1 – Массовый расход на входе в численном (числ) и нейросетевом (PINN) решениях: а\u00a0– при "
     "увеличении мощности; б\u00a0– при постоянной мощности после импульса длительностью ", ""),
    ("t", "i"), ("p", "sub"), ("; ", ""), ("t", "i"), ("on", "sub"),
    ("\u00a0– момент возникновения колебаний; ", ""), ("K", "i"), ("out", "sub"), (", ", ""), ("N", "i"),
    ("SPC", "sub"), ("\u00a0– параметры режима", ""),
]

# Геометрия, дюймы (слайд 13,33 × 7,5)
BODY = (0.55, 1.3, 6.75, 5.62)
FIG_LEFT, FIG_TOP, FIG_W = 7.45, 1.3, 5.35
CAP_W = 5.75

OLD = ("relevance_figure", "relevance_caption", "relevance_sources")
ADDED = ("significance_figure", "significance_caption")
R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
KEEP_RELS = (RT.SLIDE_LAYOUT, RT.NOTES_SLIDE)


def r_attrs(el):
    """Значения атрибутов r:* (ссылок на связи части) во всех элементах под el."""
    return [(node, k, v) for node in el.iter(tag=etree.Element) for k, v in node.attrib.items() if k.startswith(R_NS)]


def duplicate_after(prs, src):
    """Копия слайда src сразу после него: фигуры, рисунки и фон (заметки не копируются)."""
    new = prs.slides.add_slide(src.slide_layout)
    tree = new.shapes._spTree
    for sh in list(new.shapes):                       # заполнители макета, добавленные add_slide
        tree.remove(sh._element)
    rids = {}
    for rId, rel in src.part.rels.items():
        if rel.reltype not in KEEP_RELS:
            target = rel.target_ref if rel.is_external else rel.target_part
            rids[rId] = new.part.relate_to(target, rel.reltype, is_external=rel.is_external)
    for sh in src.shapes:
        el = copy.deepcopy(sh._element)
        for node, k, v in r_attrs(el):
            if v in rids:
                node.set(k, rids[v])
        tree.insert_element_before(el, "p:extLst")
    if src._element.cSld.bg is not None:
        new._element.cSld.insert(0, copy.deepcopy(src._element.cSld.bg))
    lst = prs.slides._sldIdLst
    ids = list(lst)
    pos = next(i for i, s in enumerate(ids) if prs.part.related_part(s.rId) is src.part)
    lst.remove(ids[-1])
    lst.insert(pos + 1, ids[-1])
    return new


def prune_rels(slide):
    """Убрать связи слайда, на которые в его XML больше нет ссылок (рисунок удалённой фигуры)."""
    used = {v for _, _, v in r_attrs(slide._element)}
    for rId, rel in list(slide.part.rels.items()):
        if rel.reltype not in KEEP_RELS and rId not in used:
            slide.part.rels.pop(rId)


def is_relevance(slide):
    t = slide.shapes.title
    return t is not None and t.text_frame.text.startswith("Актуальность")


def add_figure(slide, left, top, width, cap_w):
    """Рисунок и подпись под ним (по центру рисунка)."""
    pic = slide.shapes.add_picture(str(FIG), left, top, width=width)
    pic.name = ADDED[0]
    cap = slide.shapes.add_textbox(pic.left + (pic.width - cap_w)//2, pic.top + pic.height + Inches(0.03), cap_w,
                                   Inches(0.5))
    cap.name = ADDED[1]
    cap.text_frame.word_wrap = True
    p = cap.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_runs(p, CAPTION, CAP_SIZE)
    return pic, cap


def target_slide(prs, duplicate):
    built = [s for s in prs.slides if any(sh.name == ADDED[0] for sh in s.shapes)]
    if built:
        return built[0], "пересобран"
    src = next(s for s in prs.slides if is_relevance(s))
    return (duplicate_after(prs, src), "добавлен после слайда автора") if duplicate else (src, "заполнен")


def plain_paragraph(p):
    """Абзац без маркера, по ширине, с отступом первой строки."""
    pPr = p._p.get_or_add_pPr()
    for tag in ("a:buNone", "a:buChar", "a:buClr", "a:buFont", "a:buAutoNum", "a:lnSpc", "a:spcBef", "a:spcAft"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    pPr.set("marL", "0")
    pPr.set("indent", str(INDENT))
    p.alignment = PP_ALIGN.JUSTIFY
    p.line_spacing = 1.0
    p.space_before = Pt(0)
    p.space_after = Pt(6)
    etree.SubElement(pPr, qn("a:buNone"))


def add_runs(p, runs, size):
    for text, kind in runs:
        r = p.add_run()
        r.text = text
        r.font.size = Pt(size)
        r.font.bold = False
        r.font.color.rgb = BLUE if kind == "b" else GRAY
        r.font.language_id = MSO_LANGUAGE_ID.RUSSIAN   # иначе проверка орфографии подчёркивает русский текст
        if kind == "sup":
            r._r.get_or_add_rPr().set("baseline", "30000")
        elif kind == "sub":
            r._r.get_or_add_rPr().set("baseline", "-25000")
        elif kind == "i":
            r.font.italic = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE/"Prezentatsiya_VKR.pptx"))
    ap.add_argument("--out")
    ap.add_argument("--duplicate", action="store_true", help="вставить копию слайда автора и заполнить её")
    ap.add_argument("--figure-only", action="store_true",
                    help="на собранном слайде заменить только рисунок и подпись; текст, положение и размер не менять")
    args = ap.parse_args()

    prs = Presentation(args.src)
    out = Path(args.out or args.src)
    if args.figure_only:
        slide = next(s for s in prs.slides if any(sh.name == ADDED[0] for sh in s.shapes))
        pic, cap = (next(sh for sh in slide.shapes if sh.name == n) for n in ADDED)
        geom = (pic.left, pic.top, pic.width, cap.width)
        for sh in (pic, cap):
            sh._element.getparent().remove(sh._element)
        prune_rels(slide)
        pic, cap = add_figure(slide, *geom)
        prs.save(out)
        print(f"{out.name}: на слайде {list(prs.slides).index(slide) + 1} заменены рисунок и подпись, текст не изменён")
        return

    slide, how = target_slide(prs, args.duplicate)
    assert is_relevance(slide), slide.shapes.title.text_frame.text
    for sh in [sh for sh in slide.shapes if sh.name in OLD + ADDED]:   # прежнее содержимое и повторный запуск
        sh._element.getparent().remove(sh._element)
    prune_rels(slide)
    body = next(sh for sh in slide.placeholders if sh.placeholder_format.idx == 11)

    body.left, body.top, body.width, body.height = (Inches(v) for v in BODY)
    tf = body.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    bodyPr = tf._txBody.find(qn("a:bodyPr"))
    for tag in ("a:spAutoFit", "a:normAutofit", "a:noAutofit"):
        for el in bodyPr.findall(qn(tag)):
            bodyPr.remove(el)
    etree.SubElement(bodyPr, qn("a:noAutofit"))
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    first = tf.paragraphs[0]
    for r in list(first.runs):
        r._r.getparent().remove(r._r)
    for i, runs in enumerate(PARAGRAPHS):
        p = first if i == 0 else tf.add_paragraph()
        plain_paragraph(p)
        add_runs(p, runs, SIZE)

    pic, cap = add_figure(slide, Inches(FIG_LEFT), Inches(FIG_TOP), Inches(FIG_W), Inches(CAP_W))
    prs.save(out)
    num = list(prs.slides).index(slide) + 1
    print(f"{out.name}: слайд {num} {how}; рисунок {Emu(pic.top).inches:.2f}–{Emu(pic.top + pic.height).inches:.2f} "
          f"дюйма, подпись с {Emu(cap.top).inches:.2f}")


if __name__ == "__main__":
    main()
