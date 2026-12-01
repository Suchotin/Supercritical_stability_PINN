"""Заполняет слайд 2 «Актуальность, научная и практическая значимость» в копии шаблона.

УСТАРЕЛ 13.10.2026: по указанию автора слайд 2 строится по образцу Авдеева — о разработанном методе и
его перспективах; его собирает build_significance_slide.py. Повторный запуск этого скрипта вернёт
прежнее содержимое слайда (карта устойчивости ТВС ВВЭР СКД).

Запуск из thesis/work/presentation:  python build_relevance_slide.py
"""
import copy

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

PPTX = "Prezentatsiya_VKR.pptx"
FIG = "relevance/vver_skd_stability_map_ru_vertical.png"
BLUE = RGBColor(0x00, 0x55, 0xBB)
GRAY = RGBColor(0x40, 0x40, 0x40)
MUTED = RGBColor(0x6E, 0x6E, 0x6E)

# (текст, жирный, синий)
BULLETS = [
    [("ВВЭР СКД (SCWR)", True, False),
     (" — реактор IV поколения: 24–25 МПа, вода на выходе 500–600 °C, "
      "КПД 43–48 % против 32–35 % у легководных АЭС [1]", False, False)],
    [("Плотность воды в активной зоне падает более чем в 10 раз → ", False, False),
     ("колебания волн плотности (КВП)", True, False),
     (": пульсации температуры оболочек твэлов, ухудшение теплоотдачи. "
      "По [1] именно КВП заслуживают наибольшего внимания", False, False)],
    [("Расчёт ОКБ «Гидропресс»: ", False, False),
     ("рабочая область ТВС ВВЭР СКД пересекается с областью КВП", True, False),
     (" (рис. а); их исключают дросселированием на входе ТВС (рис. б), "
      "сопротивление дросселя выбирают по границе устойчивости [2]", False, False)],
    [("Экспериментальных данных мало, программы сверяют между собой "
      "на модельном канале [2] → ", False, False),
     ("нужны независимые методы расчёта границы устойчивости", True, False)],
]
SIGNIFICANCE = [
    [("Научная значимость: ", True, True),
     ("расчёт возникновения КВП в канале при СКД "
      "физически-информированными нейронными сетями", False, False)],
    [("Практическая значимость: ", True, True),
     ("дополнительная проверка границы устойчивости при выборе "
      "дросселирования ТВС", False, False)],
]
CAPTION = ("Рисунок 1 – Карта устойчивости ТВС ВВЭР СКД (расчёт ОКБ «Гидропресс», "
           "программа ТЕМПА-СК) [2]; штриховка – рабочие режимы в области КВП")
SOURCES = ("[1] Деев В. И. [и др.] Ядерные реакторы с водой сверхкритического давления. – М.: НИЯУ МИФИ, 2015.\n"
           "[2] IAEA-TECDOC-1746. – Vienna: IAEA, 2014. – Fig. 8.24, 8.25.")


def set_bullet(p, char):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(0.25)))
    pPr.set("indent", str(-Inches(0.25)))
    for tag in ("a:buNone", "a:buChar", "a:buClr", "a:buFont"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    if char is None:
        etree.SubElement(pPr, qn("a:buNone"))
        pPr.set("marL", "0")
        pPr.set("indent", "0")
        return
    clr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(clr, qn("a:srgbClr")).set("val", "0055BB")
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", char)


def add_runs(p, runs, size):
    for text, bold, blue in runs:
        r = p.add_run()
        r.text = text
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = BLUE if blue else GRAY


ADDED = ("relevance_figure", "relevance_caption", "relevance_sources")


def main():
    prs = Presentation(PPTX)
    slide = prs.slides[1]
    for sh in [sh for sh in slide.shapes if sh.name in ADDED]:  # повторный запуск
        sh._element.getparent().remove(sh._element)
    title, body = slide.shapes[0], slide.shapes[1]
    assert title.text_frame.text.startswith("Актуальность"), title.text_frame.text

    body.left, body.top, body.width, body.height = Inches(0.55), Inches(1.3), Inches(6.35), Inches(5.4)
    tf = body.text_frame
    tf.word_wrap = True
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    first = tf.paragraphs[0]
    for r in list(first.runs):
        r._r.getparent().remove(r._r)

    items = [(b, "•", 6) for b in BULLETS] + [(s, None, 4) for s in SIGNIFICANCE]
    for i, (runs, char, after) in enumerate(items):
        p = first if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(after)
        if i == len(BULLETS):
            p.space_before = Pt(8)
        set_bullet(p, char)
        add_runs(p, runs, 13)

    pic = slide.shapes.add_picture(FIG, Inches(7.05), Inches(1.2), width=Inches(5.35))
    pic.name = ADDED[0]

    cap = slide.shapes.add_textbox(Inches(6.85), pic.top + pic.height + Inches(0.02),
                                   Inches(5.75), Inches(0.45))
    cap.name = ADDED[1]
    cap.text_frame.word_wrap = True
    p = cap.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_runs(p, [(CAPTION, False, False)], 10)

    src = slide.shapes.add_textbox(Inches(0.55), Inches(6.78), Inches(6.35), Inches(0.4))
    src.name = ADDED[2]
    src.text_frame.word_wrap = True
    for i, line in enumerate(SOURCES.split("\n")):
        p = src.text_frame.paragraphs[0] if i == 0 else src.text_frame.add_paragraph()
        r = p.add_run()
        r.text = line
        r.font.size = Pt(8)
        r.font.color.rgb = MUTED

    prs.save(PPTX)
    print("picture:", round(pic.top / 914400, 2), "->", round((pic.top + pic.height) / 914400, 2), "in")


if __name__ == "__main__":
    main()
