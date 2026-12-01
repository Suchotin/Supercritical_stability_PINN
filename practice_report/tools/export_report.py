"""Выгрузка отчёта по практике из LaTeX в DOCX для правок.

Основа — инструмент выгрузки ВКР (копия thesis/scripts/review_docx в tools/review_docx от 12.10.2026): тот же разбор
LaTeX, формулы Word (OMML через pandoc), рисунки, таблицы, подрисуночный текст и примечания к таблицам, список
источников «как в PDF» и карта абзацев *.map.json, по которой правки из Word переносятся в LaTeX
(tools/review_docx/import_changes.py). Отличия от выгрузки ВКР: состав отчёта (титульный лист, «ВВЕДЕНИЕ»,
«СОДЕРЖАНИЕ ВКР», «ЗАКЛЮЧЕНИЕ», «СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ») и сквозная нумерация рисунков, таблиц и формул.

Запуск из каталога practice_report/ после сборки PDF (latexmk main.tex):
  /Users/suchotin/pinn/.venv/bin/python tools/export_report.py [--date ГГГГ-ММ-ДД] [--out путь.docx]
      [--comments review/replies-<дата>.json]
После переноса правок автора выгрузка — всегда с --comments: на каждое изменённое место ставится примечание Word от
«Claude» (что сделано по его примечанию), и автор видит изменения выделенными цветом примечаний.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "review_docx"))
import common as C  # noqa: E402
import texparse as T  # noqa: E402
import export as E  # noqa: E402

import pymupdf  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Mm, Pt  # noqa: E402

ROOT = C.ROOT                      # каталог practice_report/ (common.py: parents[2])
E.ROOT = ROOT
T.IGNORE_ARGS["needspace"] = 1     # \needspace{…} — только вёрстка PDF

_inline_cmd = T.TexParser.inline_cmd


def _inline_cmd_report(self, i, end, style, ctx):
    """\tabhead[линии]{заголовок графы} (includes/Report.cls) — в DOCX остаётся только текст заголовка."""
    name, j, k = self.read_cmd(i)
    if name == "tabhead":
        _, _, k2 = self.read_opt(k, end)
        a, b, nxt = self.read_group(k2, end)
        return self.parse_inline(a, b, style, ctx), nxt
    return _inline_cmd(self, i, end, style, ctx)


T.TexParser.inline_cmd = _inline_cmd_report

PARTS = [
    ("ВВЕДЕНИЕ", ["parts/intro.tex"]),
    ("СОДЕРЖАНИЕ ВКР", [f"parts/content-ch{i}.tex" for i in range(1, 7)]),
    ("ЗАКЛЮЧЕНИЕ", ["parts/conclusion.tex"]),
    ("СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ", None),
]


def main_line(text: str) -> int:
    """Строка main.tex с заголовком структурного элемента."""
    for k, line in enumerate((ROOT / "main.tex").read_text(encoding="utf-8").split("\n"), 1):
        if text in line:
            return k
    return 1


def apply_scale(blocks, raw: str):
    """\\includegraphics[scale=…]: ширина в DOCX — натуральная ширина PDF × scale, как в отчёте."""
    scales = {m.group(2).strip(): float(m.group(1))
              for m in re.finditer(r"\\includegraphics\[scale=([0-9.]+)\]\{([^}]*)\}", raw)}
    for b in blocks:
        if isinstance(b, T.Figure):
            for g in b.graphics:
                if g.kind == "graphics" and g.path in scales and (ROOT / g.path).suffix == ".pdf":
                    r = pymupdf.open(ROOT / g.path)[0].rect
                    g.width_mm = r.width * 25.4 / 72 * scales[g.path]


def number_blocks(files, parsed, aux: E.Aux, log: E.Log):
    """Сквозная нумерация рисунков, таблиц и формул, сверка с main.aux."""
    cnt = {"eq": 0, "fig": 0, "tab": 0}

    def check(label, number, what):
        if label and aux.labels.get(label, (None,))[0] != number:
            log.warn(f"{what} {label}: по разбору {number}, в main.aux {aux.labels.get(label, ('—',))[0]}")

    def walk(blocks):
        for b in blocks:
            if isinstance(b, T.Equation) and b.numbered:
                cnt["eq"] += 1
                b.number = str(cnt["eq"])
                check(b.label, b.number, "формула")
            elif isinstance(b, T.Figure):
                cnt["fig"] += 1
                b.number = str(cnt["fig"])
                check(b.label, b.number, "рисунок")
            elif isinstance(b, T.Table):
                cnt["tab"] += 1
                b.number = str(cnt["tab"])
                check(b.label, b.number, "таблица")
            elif isinstance(b, T.Heading):
                b.number = None
            elif isinstance(b, T.ListBlock):
                for it in b.items:
                    walk(it.blocks)
    for f in files:
        walk(parsed[f][0])
    return cnt


def title_lines():
    raw = (ROOT / "titlepage.tex").read_text(encoding="utf-8").split("\n")

    def ln(fragment):
        for k, line in enumerate(raw, 1):
            if fragment in line:
                return k
        return 1
    return ln


def render_title(b: E.Builder):
    """Титульный лист по образцу кафедры (parts/title.tex)."""
    ln = title_lines()
    b.part_title = b.section = b.section_title = "Титульный лист"
    b.file = "titlepage.tex"

    def par(text_lines, key, size=14, before=0, after=0, bold=False):
        p = b.new_par("Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = p.paragraph_format
        pf.first_line_indent = Mm(0)
        pf.space_before, pf.space_after = Pt(before), Pt(after)
        for k, t in enumerate(text_lines):
            if k:
                p.add_run().add_break()
            r = p.add_run(t)
            r.font.size = Pt(size)
            r.bold = bold
        line = ln(key)
        b.record(p._p, "title", [line, line], [[0, line]])
        return p

    # 26.10.2026: согласованный титульный лист — как titlepage.tex (14 пт, одинарный интервал, ГОСТ 7.32-2017, п. 6.10)
    def tpar(lines, key, before=0, after=0, align=WD_ALIGN_PARAGRAPH.CENTER):
        p = par(lines, key, size=14, before=before, after=after)
        p.alignment = align
        p.paragraph_format.line_spacing = 1.0
        return p
    tpar(["Министерство науки и высшего образования Российской Федерации"], "Министерство науки")
    tpar(["ФЕДЕРАЛЬНОЕ ГОСУДАРСТВЕННОЕ АВТОНОМНОЕ", "ОБРАЗОВАТЕЛЬНОЕ УЧРЕЖДЕНИЕ ВЫСШЕГО ОБРАЗОВАНИЯ",
          "«НАЦИОНАЛЬНЫЙ ИССЛЕДОВАТЕЛЬСКИЙ ЯДЕРНЫЙ", "УНИВЕРСИТЕТ «МИФИ»»", "(НИЯУ МИФИ)"], "ФЕДЕРАЛЬНОЕ", before=16)
    tpar(["Институт ядерной физики и технологий", "Кафедра теплофизики"], "Институт ядерной", before=16)
    tpar(["ОТЧЕТ", "ПО ПРОИЗВОДСТВЕННОЙ (ПРЕДДИПЛОМНОЙ) ПРАКТИКЕ"], "ОТЧЕТ", before=110)
    tpar(["по теме:"], "по теме:", before=16)
    tpar(["ИССЛЕДОВАНИЕ УСТОЙЧИВОСТИ ТЕЧЕНИЯ В НАГРЕВАЕМОМ", "КАНАЛЕ НА ОСНОВЕ ОДНОМЕРНОЙ МОДЕЛИ И ФИЗИЧЕСКИ",
          "ИНФОРМИРОВАННЫХ НЕЙРОННЫХ СЕТЕЙ"], "ИССЛЕДОВАНИЕ УСТОЙЧИВОСТИ", before=8, after=110)

    rows = [("Студент гр. С21-103", "О. Д. Сухотин", "Студент гр."),
            ("Руководитель ВКР,\nдоцент каф. № 13, к.т.н.", "А. М. Баисов", "Руководитель ВКР")]
    t = b.doc.add_table(rows=len(rows), cols=3)
    E.setup_table(t, [78, 45, 42])
    borders = t._tbl.tblPr.find(qn("w:tblBorders"))
    for e in list(borders):
        e.set(qn("w:val"), "nil")
    for r, (left, name, _key) in enumerate(rows):
        cells = t.rows[r].cells
        for c, text in enumerate([left, "_________________\n(подпись, дата)", name]):
            p = cells[c].paragraphs[0]
            p.paragraph_format.first_line_indent = Mm(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_after = Pt(18)
            p.alignment = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT][c]
            for k, piece in enumerate(text.split("\n")):
                if k:
                    p.add_run().add_break()
                run = p.add_run(piece)
                run.font.size = Pt(12 if (c == 1 and k == 1) else 14)
    for p_el, ctx in C.iter_paragraphs_in(t._tbl):
        line = ln(rows[ctx["row"]][2] if ctx["col"] == 0 else rows[ctx["row"]][1].split()[-1])
        b.record(p_el, "title", [line, line], [[0, line]], row=ctx["row"], col=ctx["col"])
    tpar(["Москва 2026"], "Москва", before=70)


PLAN = ["Введение.", "Содержание ВКР.", "Заключение.", "Список использованных источников.",
        "Планируемая структура ВКР."]


def render_plan(b: E.Builder):
    """Лист «ПЛАН ОТЧЕТА» после титульного (26.10.2026): без номера страницы; конец первого раздела документа."""
    b.part_title = b.section = b.section_title = "ПЛАН ОТЧЕТА"
    b.file, b.parser = "main.tex", None
    h = b.new_par("Heading 1")
    h.add_run("ПЛАН ОТЧЕТА")
    line = main_line("ПЛАН ОТЧЕТА")
    b.record(h._p, "heading", [line, line], [[0, line]], level=1)
    last = None
    for k, item in enumerate(PLAN, 1):
        p = b.new_par("Normal")
        p.paragraph_format.first_line_indent = Mm(12.5)
        p.add_run(f"{k}) {item}")
        ln = main_line(item.rstrip("."))
        b.record(p._p, "list-item", [ln, ln], [[0, ln]])
        last = p
    return last


def render_vkr_toc(b: E.Builder):
    """«ПЛАНИРУЕМАЯ СТРУКТУРА ВКР» — по parts/vkr-toc.tex (строки \\vkrtocline{отступ}{текст})."""
    raw = (ROOT / "parts/vkr-toc.tex").read_text(encoding="utf-8").split("\n")
    b.file, b.parser = "parts/vkr-toc.tex", None
    for k, line in enumerate(raw, 1):
        m = re.match(r"\\vkrtocline\{([\d.]+)mm\}\{(.*)\}$", line.strip())
        if not m:
            continue
        p = b.new_par("Normal")
        pf = p.paragraph_format
        pf.first_line_indent = Mm(0)
        pf.left_indent = Mm(float(m.group(1)))
        pf.line_spacing = 1.0
        pf.space_after = Pt(2)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.add_run(m.group(2).replace("\\%", "%"))
        b.record(p._p, "list-item", [k, k], [[0, k]])


def heading1(b: E.Builder, text: str):
    b.part_title = b.section = b.section_title = text
    b.file, b.parser = "main.tex", None
    p = b.new_par("Heading 1")
    p.add_run(text)
    line = main_line(text)
    b.record(p._p, "heading", [line, line], [[0, line]], level=1)


def tune_styles(doc):
    """Заголовки как в PDF отчёта: структурные элементы — 14 пт прописными по центру, подзаголовки введения —
    полужирные 12 пт с абзацного отступа."""
    h1 = doc.styles["Heading 1"]
    h1.font.size = Pt(14)
    h2 = doc.styles["Heading 2"]
    h2.font.size = Pt(12)
    h2.paragraph_format.first_line_indent = Mm(12.5)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Выгрузка отчёта по практике в DOCX для правок")
    ap.add_argument("--date", default=dt.date.today().isoformat())
    ap.add_argument("--out", type=Path)
    ap.add_argument("--final", action="store_true",
                    help="чистовая копия для печати: без верхнего колонтитула, номер страницы внизу по центру, "
                         "на титульном листе номера нет (ГОСТ 7.32-2017, п. 6.3)")
    ap.add_argument("--comments", type=Path,
                    help='JSON: [{"anchor": "фрагмент нового текста", "text": "что сделано", "author": "Claude"}] — '
                         "ответы на примечания автора: примечания Word на изменённых местах (автор их ждёт)")
    args = ap.parse_args(argv)
    log = E.Log()

    aux_path, pdf_path = ROOT / "main.aux", ROOT / "main.pdf"
    for p in (aux_path, pdf_path):
        if not p.exists():
            sys.exit(f"нет {p}: соберите отчёт (latexmk main.tex)")
    newest = max((ROOT / "parts").glob("*.tex"), key=lambda p: p.stat().st_mtime)
    if newest.stat().st_mtime > pdf_path.stat().st_mtime + 1:
        log.warn(f"{newest.relative_to(ROOT)} новее main.pdf — пересоберите PDF (latexmk main.tex)")

    out = args.out or ROOT / f"Отчет_по_практике_для_правок_{args.date}.docx"
    out = out if out.is_absolute() else Path.cwd() / out
    map_path = out.parent / (out.stem + ".map.json")

    aux = E.Aux(aux_path)
    resolver = E.Resolver(aux, log)
    files = [f for _, fs in PARTS if fs for f in fs]
    parsed = {}
    for f in files:
        blocks, parser = E.parse_part_file(f, resolver, log)
        apply_scale(blocks, (ROOT / f).read_text(encoding="utf-8"))
        parsed[f] = (blocks, parser)
    cnt = number_blocks(files, parsed, aux, log)
    print(f"Формул {cnt['eq']}, рисунков {cnt['fig']}, таблиц {cnt['tab']}")

    math_items = []
    for f in files:
        for obj, display in T.iter_math(parsed[f][0]):
            math_items.append((E.equation_tex(obj), True) if display else (obj.text, False))
    math = E.convert_math(math_items, log)

    bib_text = (ROOT / "refs.bib").read_text(encoding="utf-8")
    first = aux.toc.get("СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ")
    last = pymupdf.open(pdf_path).page_count
    raw_bib = E.extract_bibliography(pdf_path, first, last, bib_text, log)
    by_num = {n: k for k, n in aux.cites.items()}
    bib_lines = E.bib_entry_lines(bib_text)
    bib = []
    for num, text in raw_bib:
        key = by_num.get(num)
        bib.append((num, text, key, bib_lines.get(key, [1, 1])))
    if len(bib) != len(aux.cites):
        log.warn(f"в PDF {len(bib)} записей списка источников, в main.aux — {len(aux.cites)}")

    b = E.Builder(C.REFERENCE_DOCX, math, E.FigureRenderer(log), log, False)
    tune_styles(b.doc)
    render_title(b)
    plan_last = render_plan(b)
    for title, fs in PARTS:
        heading1(b, title)
        if fs is None:
            b.file = "refs.bib"
            b.render_bibliography(bib)
            continue
        for f in fs:
            b.file, b.parser = f, parsed[f][1]
            b.render_blocks(parsed[f][0])
    heading1(b, "ПЛАНИРУЕМАЯ СТРУКТУРА ВКР")
    render_vkr_toc(b)
    for e in b.entries:
        if e.get("kind") == "bib":
            e["file"] = "refs.bib"

    # 26.10.2026: титульный лист и «ПЛАН ОТЧЕТА» — отдельный раздел без номеров страниц; введение — страница 2,
    # как в PDF и в уже напечатанном экземпляре
    body_sect = b.doc.element.body.find(qn("w:sectPr"))
    first_sect = copy.deepcopy(body_sect)
    for el in list(first_sect):
        if el.tag in (qn("w:headerReference"), qn("w:footerReference"), qn("w:titlePg")):
            first_sect.remove(el)
    plan_last._p.get_or_add_pPr().append(first_sect)
    for el in body_sect.findall(qn("w:titlePg")):
        body_sect.remove(el)
    pg = OxmlElement("w:pgNumType")
    pg.set(qn("w:start"), "2")
    pgmar = body_sect.find(qn("w:pgMar"))
    pgmar.addnext(pg)   # порядок по схеме: … pgSz, pgMar, …, pgNumType
    sec = b.doc.sections[-1]
    if args.final:
        # 26.10.2026: чистовая копия — верхний колонтитул пуст, номер страницы по центру внизу, титульный лист без номера
        for p in sec.header.paragraphs:
            p.text = ""
        for p in sec.footer.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sec.header_distance = sec.footer_distance = Mm(10)
    else:
        sec.header.paragraphs[0].text = (f"Отчёт по практике — копия для правок, выгрузка {args.date}. "
                                         "Источник — LaTeX (practice_report/parts/*.tex).")

    if args.comments:
        replies = json.loads(args.comments.read_text(encoding="utf-8"))
        n = b.add_comments(replies)
        print(f"Ответы на примечания: добавлено {n} из {len(replies)}")
        if n != len(replies):
            log.warn("не все ответы добавлены: проверьте фрагменты anchor (текст абзаца DOCX без формул)")

    body_pars = [C.node_text(p) for p, _ in C.iter_paragraphs(b.doc.element.body)]
    if len(body_pars) != len(b.entries) or any(t != e["text"] for t, e in zip(body_pars, b.entries)):
        bad = next((k for k, (t, e) in enumerate(zip(body_pars, b.entries)) if t != e["text"]), None)
        raise SystemExit(f"внутренняя ошибка: карта абзацев не совпала с DOCX ({len(body_pars)} абзацев, "
                         f"{len(b.entries)} записей, первое расхождение {bad})")

    cp = b.doc.core_properties
    cp.title = ("Отчёт по производственной (преддипломной) практике" if args.final
                else f"Отчёт по преддипломной практике — копия для правок ({args.date})")
    cp.subject = "Копия из LaTeX для правок; источник — LaTeX"
    cp.keywords = f"review-map:{map_path.name}"
    cp.comments = ("Правки переносятся в LaTeX (parts/*.tex) сценарием tools/review_docx/import_changes.py; "
                   f"карта абзацев: {map_path.name}.")
    cp.author = cp.last_modified_by = "export_report.py"
    now = dt.datetime.now().replace(microsecond=0)
    cp.created = cp.modified = now
    cp.revision = 1
    out.parent.mkdir(parents=True, exist_ok=True)
    b.doc.save(str(out))

    sources = {}
    for rel in sorted({e["file"] for e in b.entries}):
        path = ROOT / rel
        if path.exists():
            sources[rel] = {"sha1": E.sha1_file(path), "lines": path.read_text(encoding="utf-8").count("\n") + 1}
    data = {"format": C.MAP_FORMAT, "docx": out.name, "created": now.isoformat(), "with_notes": False,
            "project_root": str(ROOT), "sources": sources, "counts": b.counts, "paragraphs": b.entries}
    map_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"DOCX: {out}\nКарта: {map_path}\nАбзацев в карте: {len(b.entries)}")
    for part, c in b.counts.items():
        extra = ", ".join(f"{k} {v}" for k, v in c.items() if k != "абзацы" and v)
        print(f"  {part[:60]}: абзацев {c['абзацы']}" + (f"; {extra}" if extra else ""))
    if log.warnings:
        print(f"Предупреждений: {len(log.warnings)} (см. выше)")


if __name__ == "__main__":
    main()
