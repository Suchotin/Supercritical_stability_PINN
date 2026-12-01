"""Общие функции выгрузки ВКР в DOCX и разбора правок.

Главное здесь — единое «каноническое» извлечение текста абзаца DOCX.
export.py записывает этот текст в map.json, import_changes.py извлекает его
из правленого файла тем же кодом; поэтому неизменённые абзацы совпадают
посимвольно, а смещения внутри абзаца можно переводить в строки LaTeX.
"""
from __future__ import annotations

import bisect
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # каталог thesis/
REVIEW_DIR = ROOT / "review"
SCRIPT_DIR = Path(__file__).resolve().parent
REFERENCE_DOCX = SCRIPT_DIR / "reference.docx"
MAP_FORMAT = "thesis-review-map/1"

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "w14": "http://schemas.microsoft.com/office/word/2010/wordml",
    "w15": "http://schemas.microsoft.com/office/word/2012/wordml",
}


def qn(tag: str) -> str:
    """'w:p' -> '{namespace}p'."""
    prefix, local = tag.split(":")
    return "{%s}%s" % (NS[prefix], local)


W_P, W_R, W_T, W_TBL, W_TR, W_TC = map(qn, ["w:p", "w:r", "w:t", "w:tbl", "w:tr", "w:tc"])
W_INS, W_DEL, W_MOVE_TO, W_MOVE_FROM = map(qn, ["w:ins", "w:del", "w:moveTo", "w:moveFrom"])
W_DEL_TEXT, W_TAB, W_BR, W_CR = map(qn, ["w:delText", "w:tab", "w:br", "w:cr"])
W_SDT, W_SDT_CONTENT, W_CUSTOM_XML = map(qn, ["w:sdt", "w:sdtContent", "w:customXml"])
W_PPR, W_RPR, W_BODY = map(qn, ["w:pPr", "w:rPr", "w:body"])
W_NB_HYPHEN, W_SOFT_HYPHEN, W_SYM = map(qn, ["w:noBreakHyphen", "w:softHyphen", "w:sym"])
W_DRAWING, W_PICT, W_OBJECT = map(qn, ["w:drawing", "w:pict", "w:object"])
W_INSTR, W_DEL_INSTR = qn("w:instrText"), qn("w:delInstrText")
M_T, M_RPR = qn("m:t"), qn("m:rPr")
MC_ALT, MC_CHOICE, MC_FALLBACK = qn("mc:AlternateContent"), qn("mc:Choice"), qn("mc:Fallback")

OBJECT_CHAR = "\ufffc"   # рисунок/объект в каноническом тексте

# Элементы, текст которых не показывается читателю.
_SKIP = {W_PPR, W_RPR, M_RPR, W_INSTR, W_DEL_INSTR, qn("w:fldData"),
         qn("w:footnoteReference"), qn("w:endnoteReference"),
         qn("w:annotationRef"), qn("w:lastRenderedPageBreak"), qn("w:bookmarkStart"),
         qn("w:bookmarkEnd"), qn("w:proofErr"), qn("w:permStart"), qn("w:permEnd"),
         qn("m:ctrlPr"), qn("m:oMathParaPr")}
W_CRS, W_CRE, W_CREF = qn("w:commentRangeStart"), qn("w:commentRangeEnd"), qn("w:commentReference")


class Rev:
    """Метка исправления (w:ins / w:del / w:moveFrom / w:moveTo)."""
    __slots__ = ("kind", "author", "date", "id", "move")

    def __init__(self, el, kind):
        self.kind = kind                                   # ins | del
        self.author = el.get(qn("w:author")) or ""
        self.date = el.get(qn("w:date")) or ""
        self.id = el.get(qn("w:id")) or ""
        self.move = el.tag in (W_MOVE_TO, W_MOVE_FROM)


def iter_segments(el, _ins=None, _del=None):
    """Поток абзаца: ('text', текст, Rev|None вставки, Rev|None удаления)
    и ('mark', 'start'|'end'|'ref', id) для примечаний.

    Это единственное место, где определяется, какой текст «видит» документ;
    node_text() и разбор правок строятся на нём.
    """
    tag = el.tag
    if not isinstance(tag, str) or tag in _SKIP:
        return
    if tag in (W_CRS, W_CRE, W_CREF):
        yield ("mark", {W_CRS: "start", W_CRE: "end", W_CREF: "ref"}[tag], el.get(qn("w:id")) or "")
        return
    leaf = None
    if tag in (W_INS, W_MOVE_TO):
        _ins = Rev(el, "ins")
    elif tag in (W_DEL, W_MOVE_FROM):
        _del = Rev(el, "del")
    elif tag in (W_T, M_T, W_DEL_TEXT):
        leaf = el.text or ""
    elif tag == W_TAB:
        leaf = "\t"
    elif tag in (W_BR, W_CR):
        leaf = "\n"
    elif tag == W_NB_HYPHEN:
        leaf = "-"
    elif tag == W_SOFT_HYPHEN:
        return
    elif tag == W_SYM:
        try:
            leaf = chr(int(el.get(qn("w:char")) or "", 16))
        except ValueError:
            return
    elif tag in (W_DRAWING, W_PICT, W_OBJECT):
        leaf = OBJECT_CHAR
    elif tag == MC_ALT:
        # Берём один вариант, иначе содержимое удвоится.
        choice = el.find(MC_CHOICE)
        if choice is None:
            choice = el.find(MC_FALLBACK)
        if choice is not None:
            yield from iter_segments(choice, _ins, _del)
        return
    if leaf is not None:
        if leaf:
            yield ("text", leaf, _ins, _del)
        return
    for child in el:
        yield from iter_segments(child, _ins, _del)


def node_text(el, view: str = "new") -> str:
    """Текст узла WordprocessingML/OMML.

    view='new'  — как видит читатель после принятия исправлений (без w:del);
    view='orig' — исходный текст до исправлений (без w:ins, с w:delText).
    Формулы входят в текст конкатенацией m:t, рисунки — символом U+FFFC.
    """
    out: list[str] = []
    for seg in iter_segments(el):
        if seg[0] != "text":
            continue
        _, text, ins, dele = seg
        if (view == "new" and dele) or (view == "orig" and ins):
            continue
        out.append(text)
    return "".join(out)


def iter_paragraphs(body):
    """Абзацы документа в каноническом порядке: абзацы тела и абзацы ячеек таблиц.

    Возвращает (w:p, ctx), где ctx = {'table': k, 'row': r, 'col': c} для ячеек
    (k — порядковый номер таблицы в документе) или {} для абзацев тела.
    """
    counter = {"table": 0}
    yield from _iter_block_container(body, counter, None)


def iter_paragraphs_in(el):
    """Абзацы одного элемента (например, w:tbl) в каноническом порядке."""
    yield from _iter_block_container([el], {"table": 0}, None)


def _iter_block_container(container, counter, cell_ctx):
    for child in container:
        tag = child.tag
        if tag == W_P:
            yield child, (dict(cell_ctx) if cell_ctx else {})
        elif tag == W_TBL:
            k = counter["table"]
            counter["table"] += 1
            for r, tr in enumerate(child.iter(W_TR)):
                if tr.getparent() is not child and tr.getparent().tag != W_SDT_CONTENT:
                    continue            # строки вложенных таблиц обходятся рекурсивно
                c = 0
                for tc in tr:
                    if tc.tag == W_SDT:
                        tcs = tc.findall(".//" + W_TC)
                    elif tc.tag == W_TC:
                        tcs = [tc]
                    else:
                        continue
                    for cell in tcs:
                        yield from _iter_block_container(cell, counter, {"table": k, "row": r, "col": c})
                        c += 1
        elif tag in (W_SDT, W_CUSTOM_XML):
            content = child.find(W_SDT_CONTENT) if tag == W_SDT else child
            if content is not None:
                yield from _iter_block_container(content, counter, cell_ctx)


_SPACE_CHARS = "\u00a0\u2002\u2003\u2004\u2005\u2006\u2007\u2009\u200a\u202f\u205f\u3000\t\n\r"
_SPACE_TABLE = {ord(ch): " " for ch in _SPACE_CHARS}
_SPACE_TABLE.update({0x200B: None, 0x00AD: None, 0x2060: None, 0xFEFF: None})


def norm_text(s: str) -> str:
    """Нормализация для сравнения: любые пробелы -> ' ', схлопывание, NFC."""
    s = unicodedata.normalize("NFC", s).translate(_SPACE_TABLE)
    return re.sub(r" {2,}", " ", s).strip()


_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(s: str):
    """Слова и отдельные знаки с позициями; пробелы при сравнении игнорируются."""
    s = s.translate(_SPACE_TABLE) if s else s
    return [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(s)]


def line_at(src_map, offset: int):
    """src_map: [[смещение, строка], ...] по возрастанию смещений."""
    if not src_map:
        return None
    offsets = [o for o, _ in src_map]
    k = bisect.bisect_right(offsets, max(offset, 0)) - 1
    return src_map[max(k, 0)][1]


def lines_between(src_map, a: int, b: int):
    """Диапазон строк LaTeX для фрагмента [a, b) канонического текста."""
    first = line_at(src_map, a)
    last = line_at(src_map, max(a, b - 1))
    if first is None:
        return None
    if last is None or last < first:
        last = first
    return [first, last]


def fmt_lines(file: str, lines) -> str:
    if not lines:
        return file
    a, b = lines
    return f"{file}:{a}" if a == b else f"{file}:{a}–{b}"
