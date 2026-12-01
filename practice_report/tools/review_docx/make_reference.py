"""Создать scripts/review_docx/reference.docx — стили рабочей копии ВКР для рецензирования.

Основа — стандартный reference.docx pandoc (в нём есть все стили, которые
понимает pandoc), поверх — оформление, близкое к PDF ВКР:
Times New Roman 12 пт, интервал 1,5, абзацный отступ 12,5 мм, выравнивание
по ширине, поля 30/15/20/20 мм, полужирные заголовки, номер страницы внизу
по центру. Это оформление копии для правок, а не требования к ВКР.

Запуск: /Users/suchotin/pinn/.venv/bin/python scripts/review_docx/make_reference.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pypandoc
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REFERENCE_DOCX  # noqa: E402

FONT = "Times New Roman"
INDENT = Mm(12.5)
WHERE_LABEL = Pt(25.2)          # 2,1em при 12 пт — как labelwidth окружения where
GREY = RGBColor(0x6E, 0x6E, 0x6E)


def _set_fonts(rpr, name: str):
    """Явные шрифты для всех наборов символов; ссылки на шрифты темы удаляются."""
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for att in list(rfonts.attrib):
        if att.endswith("Theme") or att.endswith("theme"):
            del rfonts.attrib[att]
    for att in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(att), name)


def _set_lang(rpr, lang: str):
    el = rpr.find(qn("w:lang"))
    if el is None:
        el = OxmlElement("w:lang")
        rpr.append(el)
    el.set(qn("w:val"), lang)
    el.set(qn("w:eastAsia"), lang)


def _style(doc, name: str, base: str | None = "Normal", kind=WD_STYLE_TYPE.PARAGRAPH):
    styles = doc.styles
    found = [st for st in styles if st.name == name or st.name == name.lower()]
    if found:
        st = found[0]
    else:
        st = styles.add_style(name, kind)
        st.quick_style = True
    if base is not None and kind == WD_STYLE_TYPE.PARAGRAPH:
        st.base_style = styles[base]
    return st


def _clear_color(st):
    rpr = st.element.get_or_add_rPr()
    col = rpr.find(qn("w:color"))
    if col is not None:
        rpr.remove(col)
    st.font.color.rgb = RGBColor(0, 0, 0)


def _plain_par(st, align, first=Mm(0), before=Pt(0), after=Pt(0), line=1.5, keep_next=False):
    pf = st.paragraph_format
    pf.alignment = align
    pf.first_line_indent = first
    pf.left_indent = Mm(0)
    pf.space_before = before
    pf.space_after = after
    pf.line_spacing = line
    pf.keep_with_next = keep_next


def build(out: Path = REFERENCE_DOCX) -> Path:
    from docx.enum.text import WD_ALIGN_PARAGRAPH as AL

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "pandoc-reference.docx"
        subprocess.run([pypandoc.get_pandoc_path(), "-o", str(base), "--print-default-data-file",
                        "reference.docx"], check=True)
        doc = Document(str(base))

    # -- пустое тело: образцы стилей pandoc не нужны ---------------------------
    body = doc.element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)

    # -- умолчания документа ----------------------------------------------------
    styles_el = doc.styles.element
    defaults = styles_el.find(qn("w:docDefaults"))
    rpr = defaults.find(qn("w:rPrDefault")).find(qn("w:rPr"))
    _set_fonts(rpr, FONT)
    _set_lang(rpr, "ru-RU")
    ppr = defaults.find(qn("w:pPrDefault")).find(qn("w:pPr"))
    sp = ppr.find(qn("w:spacing"))
    sp.set(qn("w:after"), "0")
    sp.set(qn("w:line"), "360")
    sp.set(qn("w:lineRule"), "auto")

    # Шрифты темы в любом стиле перекрыли бы Times New Roman.
    for st_el in styles_el.findall(qn("w:style")):
        st_rpr = st_el.find(qn("w:rPr"))
        if st_rpr is not None and st_rpr.find(qn("w:rFonts")) is not None:
            _set_fonts(st_rpr, FONT)

    normal = doc.styles["Normal"]
    _set_fonts(normal.element.get_or_add_rPr(), FONT)
    normal.font.size = Pt(12)
    _plain_par(normal, AL.JUSTIFY, first=INDENT)
    normal.paragraph_format.widow_control = True

    for name in ("Body Text", "First Paragraph", "Compact"):
        st = _style(doc, name, "Normal" if name == "Body Text" else "Body Text")
        _plain_par(st, AL.JUSTIFY, first=INDENT)

    # -- заголовки ----------------------------------------------------------------
    sizes = {1: 17, 2: 14, 3: 12, 4: 12}
    for lvl, size in sizes.items():
        st = doc.styles[f"Heading {lvl}"]
        st.base_style = doc.styles["Normal"]
        _set_fonts(st.element.get_or_add_rPr(), FONT)
        _clear_color(st)
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.italic = False
        align = AL.CENTER if lvl == 1 else AL.LEFT
        _plain_par(st, align, before=Pt(0 if lvl == 1 else 12), after=Pt(12 if lvl == 1 else 6),
                   keep_next=True)
        st.paragraph_format.page_break_before = lvl == 1
        st.paragraph_format.keep_together = True

    st = _style(doc, "Appendix Title")
    st.font.size = Pt(17)
    st.font.bold = True
    _plain_par(st, AL.CENTER, after=Pt(12), keep_next=True)

    # -- формулы, пояснения, рисунки, таблицы ---------------------------------
    st = _style(doc, "Equation")
    _plain_par(st, AL.CENTER, before=Pt(6), after=Pt(6))
    st.paragraph_format.keep_together = True

    st = _style(doc, "Where")
    _plain_par(st, AL.JUSTIFY)
    st.paragraph_format.left_indent = INDENT + WHERE_LABEL

    st = _style(doc, "Figure")
    _plain_par(st, AL.CENTER, before=Pt(6), after=Pt(3), line=1.0, keep_next=True)

    for name in ("Image Caption", "Caption"):
        st = _style(doc, name)
        st.font.italic = False
        st.font.size = Pt(12)
        _clear_color(st)
    st = doc.styles["Image Caption"]
    _plain_par(st, AL.CENTER, after=Pt(12))

    st = _style(doc, "Table Caption")
    st.base_style = doc.styles["Normal"]
    st.font.italic = False
    _clear_color(st)
    _plain_par(st, AL.LEFT, before=Pt(6), after=Pt(3), keep_next=True)

    st = _style(doc, "Table Text")
    _plain_par(st, AL.LEFT, line=1.0)

    st = _style(doc, "Worknote")
    st.font.italic = True
    st.font.color.rgb = GREY
    _plain_par(st, AL.LEFT, after=Pt(4))

    st = _style(doc, "Bibliography")
    _plain_par(st, AL.JUSTIFY)
    st.paragraph_format.left_indent = Mm(10)
    st.paragraph_format.first_line_indent = -Mm(10)

    st = _style(doc, "Code")
    st.font.size = Pt(10)
    _set_fonts(st.element.get_or_add_rPr(), "Courier New")
    _plain_par(st, AL.LEFT, line=1.0)

    for name in ("Header", "Footer"):
        st = _style(doc, name)
        _plain_par(st, AL.CENTER, line=1.0)
    doc.styles["Header"].font.size = Pt(9)
    doc.styles["Header"].font.color.rgb = GREY

    # -- страница -----------------------------------------------------------------
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.left_margin, sec.right_margin = Mm(30), Mm(15)
    sec.top_margin, sec.bottom_margin = Mm(20), Mm(20)
    sec.header_distance, sec.footer_distance = Mm(8), Mm(8)
    footer_p = sec.footer.paragraphs[0]
    footer_p.style = doc.styles["Footer"]
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    footer_p._p.append(fld)
    sec.header.paragraphs[0].style = doc.styles["Header"]

    # -- настройки: русская расстановка переносов -----------------------------
    settings = doc.settings.element
    if settings.find(qn("w:autoHyphenation")) is None:
        # По схеме w:autoHyphenation следует сразу за w:defaultTabStop.
        anchor = settings.find(qn("w:defaultTabStop"))
        el = OxmlElement("w:autoHyphenation")
        if anchor is not None:
            anchor.addnext(el)
        else:
            settings.append(el)
    lang = settings.find(qn("w:themeFontLang"))
    if lang is not None:
        lang.set(qn("w:val"), "ru-RU")
    for tag, val in (("w:decimalSymbol", ","), ("w:listSeparator", ";")):
        el = settings.find(qn(tag))
        if el is not None:
            el.set(qn("w:val"), val)

    # Связи из образца pandoc (гиперссылка example.com) не нужны.
    for rid, rel in list(doc.part.rels.items()):
        if rel.reltype.endswith("/hyperlink"):
            del doc.part.rels[rid]

    doc.core_properties.title = "Стили рабочей копии ВКР для рецензирования"
    doc.core_properties.author = "scripts/review_docx/make_reference.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return out


if __name__ == "__main__":
    path = build()
    print(f"reference.docx: {path}")
