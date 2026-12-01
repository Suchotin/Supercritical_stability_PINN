"""Выгрузка ВКР из LaTeX в DOCX — рабочая копия для рецензирования.

Источник истины — LaTeX (main.tex, parts/*.tex). DOCX нужен только для правок
в Word/Pages/LibreOffice/Google Docs; правки затем переносятся в LaTeX
(см. import_changes.py и review/README.md).

Результат:
  review/ВКР_для_правок_<дата>.docx      — документ;
  review/ВКР_для_правок_<дата>.map.json  — для каждого абзаца DOCX (по порядку)
      исходный файл, диапазон строк LaTeX, раздел, текст и карта «смещение -> строка».

Запуск (из каталога thesis/):
  /Users/suchotin/pinn/.venv/bin/python scripts/review_docx/export.py
      [--with-notes] [--comments replies.json] [--out review/имя.docx] [--date ГГГГ-ММ-ДД]

Перед выгрузкой main.aux и main.pdf должны быть актуальны
(cd thesis && /Library/TeX/texbin/latexmk main.tex): номера формул, рисунков,
таблиц и ссылок берутся из main.aux, список источников — из main.pdf.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import texparse as T  # noqa: E402

import pymupdf  # noqa: E402
import pypandoc  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Mm, Pt  # noqa: E402
from docx.text.run import Run  # noqa: E402
from lxml import etree  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = C.ROOT
TEXTWIDTH_MM = T.TEXTWIDTH_MM
MAX_FIG_HEIGHT_MM = 200
FIG_DPI = 200
CACHE_DIR = Path(tempfile.gettempdir()) / "thesis_review_docx_cache"
XELATEX = shutil.which("xelatex") or "/Library/TeX/texbin/xelatex"
WHERE_LABEL = Pt(25.2)
ALIGN = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
         "right": WD_ALIGN_PARAGRAPH.RIGHT, "justify": WD_ALIGN_PARAGRAPH.JUSTIFY}
ASBUK = "абвгдежзиклмнопрстуфхцчшщэюя"
APPENDIX_LETTERS = "АБВГДЕЖЗИКЛМНОПРСТУФХЦЧШЩЭЮЯ"
NOTE_LABEL = "Рабочее пояснение: "

# Как в work/tools/tikz-preview/t.tex (в PDF ВКР плавающие объекты набраны
# с одинарным интервалом, поэтому \onehalfspacing здесь не нужен).
TIKZ_PREAMBLE = r"""\documentclass[12pt]{article}
\usepackage{fontspec}\setmainfont{Times New Roman}
\usepackage[main=russian]{babel}
\usepackage{amsmath}
\usepackage{tikz}\usetikzlibrary{arrows.meta,decorations.pathreplacing}
\usepackage[a4paper,left=30mm,right=15mm]{geometry}
\pagestyle{empty}
"""


class Log:
    def __init__(self):
        self.warnings: list[str] = []

    def warn(self, msg: str):
        self.warnings.append(msg)
        print("  ! " + msg, file=sys.stderr)


# ============================================================================
# main.tex и main.aux
# ============================================================================

def _strip_comments_keep_offsets(text: str) -> str:
    out = []
    for line in text.split("\n"):
        pos = T._comment_pos(line)
        out.append(line if pos is None else line[:pos] + " " * (len(line) - pos))
    return "\n".join(out)


def read_groups(text: str, i: int, n: int):
    """n подряд идущих {...} начиная с позиции i: (список содержимого, конец)."""
    res = []
    for _ in range(n):
        while i < len(text) and text[i] in " \t\n":
            i += 1
        if i >= len(text) or text[i] != "{":
            raise ValueError(f"ожидалась '{{' в позиции {i}")
        depth = 0
        for k in range(i, len(text)):
            ch = text[k]
            if ch == "\\":
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    res.append(text[i + 1:k])
                    i = k + 1
                    break
        else:
            raise ValueError("несбалансированные скобки")
    return res, i


@dataclass
class PartSpec:
    kind: str                     # abstract-ru, abstract-en, terminology, intro, chapter, conclusion, references, appendix
    title: str
    file: str | None              # путь относительно thesis/, с .tex
    main_line: int
    number: str | None = None
    blocks: list = field(default_factory=list)
    parser: object = None
    notes_file: str | None = None
    notes_blocks: list = field(default_factory=list)
    notes_parser: object = None


def tex_rel(path: str) -> str:
    path = path.strip()
    return path if path.endswith(".tex") else path + ".tex"


def read_main(main_path: Path, log: Log) -> list[PartSpec]:
    raw = main_path.read_text(encoding="utf-8")
    text = _strip_comments_keep_offsets(raw)

    def line_of(i):
        return raw.count("\n", 0, i) + 1

    found: dict[str, list] = {}
    for m in re.finditer(r"\\(setAbstractResource|setTerminologyResource|setIntroResource|addChapter|"
                         r"setConclusionResource|addAppendix)\s*(?=\{)", text):
        n = 1 if m.group(1) in ("setTerminologyResource", "setIntroResource", "setConclusionResource") else 2
        args, _ = read_groups(text, m.end(), n)
        found.setdefault(m.group(1), []).append((args, line_of(m.start())))
    notes = None
    m = re.search(r"\\newcommand\s*\{\\referencesNoteResource\}\s*(?=\{)", text)
    if m:
        args, _ = read_groups(text, m.end(), 1)
        notes = (tex_rel(args[0]), line_of(m.start()))
    m_bib = re.search(r"\\end\{thesis\}", text)
    bib_line = line_of(m_bib.start()) if m_bib else 1

    parts: list[PartSpec] = []
    for args, ln in found.get("setAbstractResource", []):
        parts.append(PartSpec("abstract-ru", "Реферат", tex_rel(args[0]), ln))
        parts.append(PartSpec("abstract-en", "Abstract", tex_rel(args[1]), ln))
    for args, ln in found.get("setTerminologyResource", []):
        parts.append(PartSpec("terminology", "Перечень сокращений и условных обозначений", tex_rel(args[0]), ln))
    for args, ln in found.get("setIntroResource", []):
        parts.append(PartSpec("intro", "Введение", tex_rel(args[0]), ln))
    for args, ln in found.get("addChapter", []):
        parts.append(PartSpec("chapter", args[0], tex_rel(args[1]), ln))
    for args, ln in found.get("setConclusionResource", []):
        parts.append(PartSpec("conclusion", "Заключение", tex_rel(args[0]), ln))
    ref = PartSpec("references", "Список использованных источников", None, bib_line)
    if notes:
        ref.notes_file, ref.main_line = notes[0], notes[1]
    parts.append(ref)
    for args, ln in found.get("addAppendix", []):
        parts.append(PartSpec("appendix", args[0], tex_rel(args[1]), ln))
    for p in parts:
        if p.file and not (ROOT / p.file).exists():
            log.warn(f"{p.file} из main.tex не найден — часть пропущена")
            p.file = None
    return parts


class Aux:
    def __init__(self, path: Path):
        text = path.read_text(encoding="utf-8", errors="replace")
        self.labels: dict[str, tuple[str, str]] = {}
        for m in re.finditer(r"\\newlabel\{([^}]*)\}(?=\{)", text):
            try:
                (inner,), _ = read_groups(text, m.end(), 1)
                (num, page), _ = read_groups(inner, 0, 2)
            except ValueError:
                continue
            self.labels[m.group(1)] = (num.strip(), page.strip())
        self.cites: dict[str, int] = {}
        for m in re.finditer(r"\\abx@aux@number(?=\{)", text):
            try:
                args, _ = read_groups(text, m.end(), 5)
            except ValueError:
                continue
            key, num = args[1].strip(), args[4].strip()
            if num.isdigit():
                self.cites[key] = int(num)
        self.toc: dict[str, int] = {}
        for m in re.finditer(r"\\contentsline \{section\}\{([^{}]*)\}\{(\d+)\}", text):
            self.toc.setdefault(m.group(1), int(m.group(2)))
        # Счётчики объёма работы: totcount (\newtotcounter: главы, приложения, источники) и totalcount
        # (рисунки, таблицы, листинги основной части).
        self.totc: dict[str, int] = {m.group(1): int(m.group(2)) for m in
                                     re.finditer(r"\\setcounter\{(\w+)@totc\}\{(\d+)\}", text)}
        self.totalcount: dict[str, int] = {m.group(1): int(m.group(2)) for m in
                                           re.finditer(r"\\totalcount@set\{(\w+)\}\{(\d+)\}", text)}


def load_external_labels(main_tex: Path, aux: Aux, log: Log):
    """Метки внешних документов (пакет xr: \\externaldocument[префикс]{имя}) — из имя.aux с префиксом.
    Нужно для отдельных документов, ссылающихся на главы ВКР (например, main-rb166.tex)."""
    text = _strip_comments_keep_offsets(main_tex.read_text(encoding="utf-8"))
    for m in re.finditer(r"\\externaldocument\s*(?:\[([^\]]*)\])?\s*\{([^}]*)\}", text):
        prefix, name = m.group(1) or "", m.group(2).strip()
        path = ROOT / (name + ".aux")
        if not path.exists():
            log.warn(f"нет {path.name} для внешних ссылок {prefix}*")
            continue
        ext = Aux(path)
        for k, v in ext.labels.items():
            aux.labels.setdefault(prefix + k, v)


class Resolver:
    """\\cite, \\ref, \\eqref -> текст по main.aux (как в PDF)."""

    def __init__(self, aux: Aux, log: Log):
        self.aux, self.log = aux, log
        self.file = ""

    def cite(self, keys, pre, post, line):
        nums, unknown = [], []
        for k in keys:
            n = self.aux.cites.get(k)
            if n is None:
                unknown.append(k)
                self.log.warn(f"{self.file}:{line}: нет номера источника {k} в main.aux")
            else:
                nums.append(n)
        body = compress_numbers(sorted(set(nums)))
        if unknown:
            body = "; ".join([x for x in [body] if x] + ["?" + k for k in unknown])
        text = "["
        if pre:
            text += pre + " "
        text += body
        if post:
            text += ", " + post
        return text + "]"

    def ref(self, key, cmd, line):
        v = self.aux.labels.get(key)
        if v is None:
            self.log.warn(f"{self.file}:{line}: нет метки {key} в main.aux")
            return "??"
        num, page = v
        if cmd == "pageref":
            return page
        if cmd == "eqref":
            return f"({num})"
        return num

    def total_counts_ru(self, line):
        """\\thesisTotalCountsRu -> фраза об объёме работы, как \\@abstractTotalCountsRu в Thesis.cls."""
        def qty(n, one, many):  # \@quantityToLiteralRu: «из 21 страницы», «из 103 страниц»
            return many if n // 10 % 10 == 1 else (one if n % 10 == 1 else many)
        try:
            pages = int(self.aux.labels["LastPage"][1])
            chapters, appendices, refs = (self.aux.totc[k] for k in ("chaptersnum", "appendicesnum", "refsnum"))
        except (KeyError, ValueError):
            self.log.warn(f"{self.file}:{line}: нет счётчиков объёма работы в main.aux")
            return "??"
        nb = "\u00a0"
        items = [f"{pages}{nb}{qty(pages, 'страницы', 'страниц')}", f"{chapters}{nb}{qty(chapters, 'главы', 'глав')}"]
        for key, one, many in (("figure", "рисунка", "рисунков"), ("lstlisting", "листинга", "листингов"),
                               ("table", "таблицы", "таблиц")):
            n = self.aux.totalcount.get(key, 0)
            if n > 0:
                items.append(f"{n}{nb}{qty(n, one, many)}")
        if appendices > 0:
            items.append(f"{appendices}{nb}{qty(appendices, 'приложения', 'приложений')}")
        if refs // 10 % 10 == 1 or refs % 10 in (0, 5, 6, 7, 8, 9):
            used = f"Использовано {refs}{nb}источников"
        elif refs % 10 == 1:
            used = f"Использован {refs}{nb}источник"
        else:
            used = f"Использовано {refs}{nb}источника"
        return "Данная работа состоит из " + ", ".join(items) + ". " + used + "."


def compress_numbers(nums: list[int]) -> str:
    """Как numeric-comp в biblatex-gost: 1; 2 и 3–5 (диапазон от трёх номеров)."""
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            out.append(f"{nums[i]}\u2013{nums[j]}")
        else:
            out.extend(str(n) for n in nums[i:j + 1])
        i = j + 1
    return "; ".join(out)


# ============================================================================
# Нумерация (как в PDF; сверка с main.aux)
# ============================================================================

def assign_numbers(parts: list[PartSpec], aux: Aux, log: Log, first_chapter: int = 1):
    chap = first_chapter - 1
    app = 0
    for part in parts:
        prefix = None
        if part.kind == "chapter":
            chap += 1
            part.number = prefix = str(chap)
        elif part.kind == "appendix":
            app += 1
            aux_letter = aux.labels.get(f"appendix:{app}", (None,))[0]
            part.number = prefix = aux_letter or APPENDIX_LETTERS[app - 1]
        cnt = {"sub": 0, "subsub": 0, "para": 0, "eq": 0, "fig": 0, "tab": 0}

        def check(label, number, what):
            if not label:
                return
            v = aux.labels.get(label)
            if v is None:
                log.warn(f"{part.file}: метки {label} нет в main.aux (пересоберите PDF)")
            elif v[0] != number:
                log.warn(f"{part.file}: {what} {label}: по разбору {number}, в main.aux {v[0]}")

        def walk(blocks):
            for b in blocks:
                if isinstance(b, T.Heading):
                    if not b.numbered or prefix is None:
                        continue
                    if b.level <= 2:
                        cnt["sub"] += 1
                        cnt["subsub"] = cnt["para"] = 0
                        b.number = f"{prefix}.{cnt['sub']}"
                    elif b.level == 3:
                        cnt["subsub"] += 1
                        cnt["para"] = 0
                        b.number = f"{prefix}.{cnt['sub']}.{cnt['subsub']}"
                    else:
                        cnt["para"] += 1
                        b.number = f"{prefix}.{cnt['sub']}.{cnt['subsub']}.{cnt['para']}"
                    check(b.label, b.number, "заголовок")
                elif isinstance(b, T.Equation) and b.numbered:
                    cnt["eq"] += 1
                    b.number = f"{prefix or 0}.{cnt['eq']}"
                    check(b.label, b.number, "формула")
                elif isinstance(b, T.Figure):
                    cnt["fig"] += 1
                    b.number = f"{prefix or 0}.{cnt['fig']}"
                    check(b.label, b.number, "рисунок")
                elif isinstance(b, T.Table):
                    cnt["tab"] += 1
                    b.number = f"{prefix or 0}.{cnt['tab']}"
                    check(b.label, b.number, "таблица")
                elif isinstance(b, T.Worknote):
                    walk(b.blocks)     # PDF собран с \worknotestrue
                elif isinstance(b, T.ListBlock):
                    for it in b.items:
                        walk(it.blocks)

        walk(part.blocks)


# ============================================================================
# Формулы: LaTeX -> OMML одним вызовом pandoc (texmath)
# ============================================================================

def equation_tex(eq: T.Equation) -> str:
    if eq.numbered and eq.number:
        return eq.tex + r"\qquad\text{(" + eq.number + ")}"
    return eq.tex


def convert_math(items: list[tuple[str, bool]], log: Log) -> dict:
    """{(tex, display): элемент m:oMath или m:oMathPara}."""
    uniq = list(dict.fromkeys(items))
    if not uniq:
        return {}
    blocks = []
    for k, (tex, display) in enumerate(uniq):
        blocks.append({"t": "Para", "c": [
            {"t": "Str", "c": f"@@M{k}@@"},
            {"t": "Math", "c": [{"t": "DisplayMath" if display else "InlineMath"}, tex]}]})
    ast = {"pandoc-api-version": [1, 23, 1, 1], "meta": {}, "blocks": blocks}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "math.docx"
        res = subprocess.run([pypandoc.get_pandoc_path(), "-f", "json", "-t", "docx", "-o", str(out)],
                             input=json.dumps(ast).encode(), capture_output=True)
        if res.returncode != 0:
            raise RuntimeError("pandoc: " + res.stderr.decode(errors="replace"))
        for line in res.stderr.decode(errors="replace").splitlines():
            if line.strip():
                log.warn("pandoc: " + line.strip())
        xml = zipfile.ZipFile(out).read("word/document.xml")
    root = etree.fromstring(xml)
    marker = re.compile(r"@@M(\d+)@@")
    result: dict = {}
    current = None
    skip_inside = None
    for el in root.iter():
        if skip_inside is not None:
            if _is_descendant(el, skip_inside):
                continue
            skip_inside = None
        if el.tag == C.W_T and el.text:
            m = marker.search(el.text)
            if m:
                current = int(m.group(1))
        elif el.tag in (C.qn("m:oMathPara"), C.qn("m:oMath")) and current is not None:
            result[uniq[current]] = el
            skip_inside = el
            current = None
    missing = [tex for tex in uniq if tex not in result]
    for tex, _ in missing:
        log.warn(f"формула не преобразована: {tex[:60]}")
    return result


def _is_descendant(el, anc) -> bool:
    p = el.getparent()
    while p is not None:
        if p is anc:
            return True
        p = p.getparent()
    return False


# ============================================================================
# Рисунки
# ============================================================================

class FigureRenderer:
    def __init__(self, log: Log):
        self.log = log
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def prepare(self, g: T.Graphic):
        """(png, ширина_мм, высота_мм) или None."""
        if g.kind == "graphics":
            path = self._resolve(g.path)
            if path is None:
                self.log.warn(f"рисунок {g.path} не найден")
                return None
            if path.suffix.lower() == ".pdf":
                png, nat_w, nat_h = self._render_pdf(path)
            else:
                png = path
                with Image.open(path) as im:
                    dpi = im.info.get("dpi", (FIG_DPI, FIG_DPI))[0] or FIG_DPI
                    nat_w = im.width / dpi * 25.4
                    nat_h = im.height / dpi * 25.4
            if g.width_frac:
                w = g.width_frac * TEXTWIDTH_MM
            elif g.width_mm:
                w = g.width_mm
            else:
                w = min(nat_w, TEXTWIDTH_MM)
            h = w * nat_h / nat_w
        else:
            code = (ROOT / g.path).read_text(encoding="utf-8") if g.kind == "tikz" else g.path
            res = self._render_tikz(code, g.path if g.kind == "tikz" else "tikzpicture")
            if res is None:
                return None
            png, w, h = res
            if w > TEXTWIDTH_MM:
                h, w = h * TEXTWIDTH_MM / w, TEXTWIDTH_MM
        if h > MAX_FIG_HEIGHT_MM:
            w, h = w * MAX_FIG_HEIGHT_MM / h, MAX_FIG_HEIGHT_MM
        return png, w, h

    def _resolve(self, rel: str):
        p = ROOT / rel
        if p.suffix:
            return p if p.exists() else None
        for ext in (".pdf", ".png", ".jpg", ".jpeg"):
            if p.with_suffix(ext).exists():
                return p.with_suffix(ext)
        return None

    def _render_pdf(self, path: Path):
        data = path.read_bytes()
        key = hashlib.sha1(data + b"pdf200").hexdigest()[:16]
        png = CACHE_DIR / f"pdf_{key}.png"
        doc = pymupdf.open(path)
        page = doc[0]
        nat_w, nat_h = page.rect.width * 25.4 / 72, page.rect.height * 25.4 / 72
        if not png.exists():
            pix = page.get_pixmap(dpi=FIG_DPI)
            pix.set_dpi(FIG_DPI, FIG_DPI)
            pix.save(str(png))
        return png, nat_w, nat_h

    def _render_tikz(self, code: str, name: str):
        tex = TIKZ_PREAMBLE + "\\begin{document}\n\\begin{figure}[t]\\centering\n" + code + \
            "\n\\end{figure}\n\\end{document}\n"
        key = hashlib.sha1(tex.encode()).hexdigest()[:16]
        png = CACHE_DIR / f"tikz_{key}.png"
        meta = CACHE_DIR / f"tikz_{key}.json"
        if png.exists() and meta.exists():
            m = json.loads(meta.read_text())
            return png, m["w"], m["h"]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "fig.tex"
            src.write_text(tex, encoding="utf-8")
            res = subprocess.run([XELATEX, "-interaction=nonstopmode", "-halt-on-error", "fig.tex"],
                                 cwd=tmp, capture_output=True, timeout=300)
            pdf = Path(tmp) / "fig.pdf"
            if res.returncode != 0 or not pdf.exists():
                tail = res.stdout.decode(errors="replace")[-800:]
                self.log.warn(f"TikZ {name} не скомпилирован: {tail}")
                return None
            doc = pymupdf.open(pdf)
            page = doc[0]
            r = pymupdf.Rect()
            for d in page.get_drawings():
                r |= d["rect"]
            for b in page.get_text("blocks"):
                r |= pymupdf.Rect(b[:4])
            r = (r + (-4, -4, 4, 4)) & page.rect
            pix = page.get_pixmap(dpi=FIG_DPI, clip=r)
            pix.set_dpi(FIG_DPI, FIG_DPI)
            pix.save(str(png))
            w, h = r.width * 25.4 / 72, r.height * 25.4 / 72
            meta.write_text(json.dumps({"w": w, "h": h, "source": name}))
        return png, w, h


# ============================================================================
# Список источников из main.pdf
# ============================================================================

def _bib_plain(bib_text: str) -> str:
    t = re.sub(r"\\[A-Za-z]+\s*", " ", bib_text)
    t = t.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", t).lower()


def extract_bibliography(pdf_path: Path, first: int, last: int, bib_text: str, log: Log):
    """Записи ГОСТ «как в PDF»: [(номер, текст)] со страниц first..last (нумерация PDF с 1)."""
    doc = pymupdf.open(pdf_path)
    bib_plain = _bib_plain(bib_text)
    entries: list[list] = []
    for pno in range(first - 1, min(last, doc.page_count)):
        page = doc[pno]
        height = page.rect.height
        lines = []
        for b in page.get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                # NFC: шрифт PDF отдаёт «;» как U+037E и т. п.
                text = unicodedata.normalize("NFC", "".join(s["text"] for s in ln["spans"]))
                if not text.strip():
                    continue
                x0, y0, x1, y1 = ln["bbox"]
                lines.append([x0, x1, (y0 + y1) / 2, text])
        rows: list[list] = []
        for ln in sorted(lines, key=lambda v: (v[2], v[0])):
            if rows and abs(rows[-1][0] - ln[2]) < 2.5:
                rows[-1][1].append(ln)
            else:
                rows.append([ln[2], [ln]])
        for y, parts in rows:
            parts.sort(key=lambda v: v[0])
            if y > height - 60 and "".join(p[3] for p in parts).strip().isdigit():
                continue                                   # номер страницы
            first_txt = parts[0][3].strip()
            if re.fullmatch(r"\d{1,3}\.", first_txt) and len(parts) > 1 and parts[1][0] - parts[0][1] > 4:
                entries.append([int(first_txt[:-1]), parts[1][0], [" ".join(p[3].strip() for p in parts[1:])]])
            elif entries and parts[0][0] >= entries[-1][1] - 3:
                entries[-1][2].append(" ".join(p[3].strip() for p in parts))
            # иначе — текст до первой записи (рабочие пояснения), он не нужен
    out = []
    for num, _, rows in entries:
        text = rows[0]
        for nxt in rows[1:]:
            m = re.search(r"(\w+)-$", text)
            n = re.match(r"(\w+)", nxt)
            if m and n:
                joined, hyph = (m.group(1) + n.group(1)).lower(), (m.group(1) + "-" + n.group(1)).lower()
                if hyph in bib_plain and joined not in bib_plain:
                    text = text + nxt
                else:
                    text = text[:-1] + nxt
            elif re.search(r"(https?:|www\.)\S*$", text):
                text = text + nxt                          # перенос внутри URL
            else:
                text = text + " " + nxt
        text = re.sub(r"(URL:\s*)(h\s*t\s*t\s*p\s*s?\s*:\s*/\s*/.*?)(?=\s+;|\s*$)",
                      lambda mm: mm.group(1) + re.sub(r"\s+", "", mm.group(2)), text)
        out.append((num, re.sub(r"\s{2,}", " ", text).strip()))
    nums = [n for n, _ in out]
    if nums != list(range(1, len(nums) + 1)):
        log.warn(f"номера записей списка источников в PDF идут не подряд: {nums}")
    return out


def bib_entry_lines(bib_text: str) -> dict[str, list[int]]:
    """ключ -> [первая, последняя строка] записи в refs.bib."""
    res = {}
    for m in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text):
        start = m.start()
        depth, k = 0, m.end() - 1
        brace = bib_text.index("{", m.start())
        for k in range(brace, len(bib_text)):
            if bib_text[k] == "{":
                depth += 1
            elif bib_text[k] == "}":
                depth -= 1
                if depth == 0:
                    break
        res[m.group(1)] = [bib_text.count("\n", 0, start) + 1, bib_text.count("\n", 0, k) + 1]
    return res


# ============================================================================
# Построение DOCX
# ============================================================================

class Builder:
    def __init__(self, template: Path, math: dict, figs: FigureRenderer, log: Log, with_notes: bool):
        self.doc = Document(str(template))
        body = self.doc.element.body
        for child in list(body):
            if child.tag != qn("w:sectPr"):
                body.remove(child)
        self.math, self.figs, self.log, self.with_notes = math, figs, log, with_notes
        self.entries: list[dict] = []
        self.part_title = self.section = self.section_title = ""
        self.file = ""
        self.parser = None
        self.note_prefix = False
        self.counts: dict[str, dict] = {}
        self._bib_num_id = None

    # -- служебное -----------------------------------------------------------

    def line(self, pos: int) -> int:
        return self.parser.line_of(pos) if self.parser else 1

    def count(self, what: str):
        c = self.counts.setdefault(self.part_title, {"абзацы": 0, "формулы": 0, "рисунки": 0, "таблицы": 0})
        c[what] += 1

    def new_par(self, style: str):
        self.count("абзацы")
        return self.doc.add_paragraph(style=style)

    def record(self, p_el, kind: str, lines, src, file=None, **extra):
        text = C.node_text(p_el)
        e = {"i": len(self.entries), "kind": kind, "file": file or self.file,
             "lines": lines, "part": self.part_title, "section": self.section,
             "section_title": self.section_title, "start": text[:80], "text": text, "src": src}
        e.update({k: v for k, v in extra.items() if v is not None})
        self.entries.append(e)
        return e

    def piece_lines(self, pieces, fallback):
        ls = [self.line(p.pos) for p in pieces]
        return [min(ls), max(ls)] if ls else fallback

    def fill(self, p, pieces, size_pt=None):
        """Добавить куски в абзац; вернуть карту [[смещение, строка], ...]."""
        offset = len(C.node_text(p._p))
        src: list[list[int]] = []
        run, run_style = None, None
        for pc in pieces:
            line = self.line(pc.pos)
            if not src or src[-1][1] != line:
                if src and src[-1][0] == offset:
                    src[-1][1] = line
                else:
                    src.append([offset, line])
            if pc.kind == "text":
                if run is not None and run_style == pc.style:
                    run.text = run.text + pc.text
                else:
                    run = p.add_run(pc.text)
                    run_style = pc.style
                    self.style_run(run, pc.style, size_pt)
                offset += len(pc.text)
            elif pc.kind == "math":
                el = self.math.get((pc.text, False))
                if el is None:
                    r = p.add_run(pc.text)
                    offset += len(pc.text)
                else:
                    el = copy.deepcopy(el)
                    if size_pt:
                        set_math_size(el, size_pt)
                    p._p.append(el)
                    offset += len(C.node_text(el))
                run = None
            elif pc.kind == "br":
                r = p.add_run()
                r.add_break()
                offset += 1
                run = None
            elif pc.kind == "tab":
                r = p.add_run()
                r.add_tab()
                offset += 1
                run = None
        return src

    def style_run(self, run, st: T.Style, size_pt=None):
        if st.bold:
            run.bold = True
        if st.italic:
            run.italic = True
        if st.sup:
            run.font.superscript = True
        if st.sub:
            run.font.subscript = True
        if st.mono:
            set_run_font(run, "Courier New")
            run.font.size = Pt(min(size_pt or 12, 11))
        elif size_pt:
            run.font.size = Pt(size_pt)
        if st.lang == "en":
            rpr = run._r.get_or_add_rPr()
            lang = OxmlElement("w:lang")
            lang.set(qn("w:val"), "en-US")
            rpr.append(lang)

    def prefix_piece(self, text: str, pos: int, bold=False):
        return T.Piece("text", text, pos, T.Style(bold=bold))

    def take_note_prefix(self, pos: int):
        if self.note_prefix:
            self.note_prefix = False
            return [self.prefix_piece(NOTE_LABEL, pos, bold=True)]
        return []

    # -- части ВКР -------------------------------------------------------------

    def render_part(self, part: PartSpec, bib_entries):
        if part.kind == "chapter":
            title = f"Глава {part.number}. {tex_title(part.title)}"
            self.part_title, self.section, self.section_title = title, f"Глава {part.number}", title
        elif part.kind == "appendix":
            title = f"Приложение {part.number}. {tex_title(part.title)}"
            self.part_title, self.section, self.section_title = title, f"Приложение {part.number}", title
        else:
            title = part.title
            self.part_title = self.section = self.section_title = title
        self.file = "main.tex"
        self.parser = None
        if part.kind == "appendix":
            p = self.new_par("Heading 1")
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            p.add_run(f"Приложение {part.number}")
            self.record(p._p, "heading", [part.main_line] * 2, [[0, part.main_line]], level=1)
            p = self.new_par("Appendix Title")
            p.add_run(tex_title(part.title))
            self.record(p._p, "heading", [part.main_line] * 2, [[0, part.main_line]], level=1)
        else:
            p = self.new_par("Heading 1")
            p.add_run(title)
            self.record(p._p, "heading", [part.main_line] * 2, [[0, part.main_line]], level=1)

        if part.kind == "references":
            if part.notes_file and self.with_notes:
                self.file, self.parser = part.notes_file, part.notes_parser
                self.render_blocks(part.notes_blocks)
            self.render_bibliography(bib_entries)
            return
        if part.file:
            self.file, self.parser = part.file, part.parser
            self.render_blocks(part.blocks)

    def render_blocks(self, blocks, note=False):
        for b in blocks:
            if isinstance(b, T.Heading):
                self.render_heading(b)
            elif isinstance(b, T.Para):
                self.render_para(b, note)
            elif isinstance(b, T.Equation):
                self.render_equation(b)
            elif isinstance(b, T.Where):
                self.render_where(b)
            elif isinstance(b, T.ListBlock):
                self.render_list(b, note)
            elif isinstance(b, T.Figure):
                self.render_figure(b)
            elif isinstance(b, T.Table):
                self.render_table(b)
            elif isinstance(b, T.Worknote):
                if self.with_notes:
                    self.note_prefix = True
                    self.render_blocks(b.blocks, note=True)
                    self.note_prefix = False
            elif isinstance(b, T.Code):
                self.render_code(b)

    def render_heading(self, h: T.Heading):
        level = min(max(h.level, 2), 4)
        p = self.new_par(f"Heading {level}")
        pieces = list(h.pieces)
        if h.number:
            pieces = [self.prefix_piece(h.number + ". ", h.start)] + pieces
        title = T.plain_text(pieces) if all(x.kind == "text" for x in pieces) else None
        src = self.fill(p, pieces)
        text = C.node_text(p._p)
        if level == 2:
            self.section, self.section_title = h.number or text, text
        elif level == 3:
            self.section, self.section_title = h.number or text, text
        self.record(p._p, "heading", [self.line(h.start), self.line(h.end)], src, level=level,
                    label=h.label, number=h.number)
        return title

    def render_para(self, b: T.Para, note=False):
        p = self.new_par("Worknote" if note else "Normal")
        if b.continuation and not note:
            p.paragraph_format.first_line_indent = Mm(0)
        if b.align:
            p.alignment = ALIGN[b.align]
        pieces = self.take_note_prefix(b.start) + list(b.pieces) if note else b.pieces
        src = self.fill(p, pieces)
        self.record(p._p, "worknote" if note else "text", self.piece_lines(b.pieces, [self.line(b.start)] * 2),
                    src, note=True if note else None)

    def render_equation(self, eq: T.Equation):
        p = self.new_par("Equation")
        self.count("формулы")
        el = self.math.get((equation_tex(eq), True))
        if el is None:
            p.add_run(eq.tex)
        else:
            p._p.append(copy.deepcopy(el))
        lines = [self.line(eq.start), self.line(eq.end)]
        self.record(p._p, "equation", lines, [[0, lines[0]]], number=eq.number, label=eq.label)

    def render_where(self, w: T.Where):
        for it in w.items:
            p = self.new_par("Where")
            pieces = list(it.pieces)
            if it.label:
                p.paragraph_format.first_line_indent = -WHERE_LABEL
                pieces = [self.prefix_piece(it.label, it.start), T.Piece("tab", "", it.start)] + pieces
            src = self.fill(p, pieces)
            self.record(p._p, "where", self.piece_lines(it.pieces, [self.line(it.start)] * 2), src)

    def render_list(self, lb: T.ListBlock, note=False):
        for n, it in enumerate(lb.items, 1):
            label = it.label if it.label is not None else auto_label(lb.env, lb.level, n)
            first = True
            for sub in it.blocks:
                if isinstance(sub, T.Para):
                    p = self.new_par("Worknote" if note else "Normal")
                    p.paragraph_format.first_line_indent = Mm(12.5 * lb.level) if not note \
                        else Mm(6 * lb.level)
                    pieces = list(sub.pieces)
                    if first and label:
                        pieces = [self.prefix_piece(label + " ", sub.start)] + pieces
                    if note:
                        pieces = self.take_note_prefix(sub.start) + pieces
                    src = self.fill(p, pieces)
                    self.record(p._p, "worknote" if note else "list-item",
                                self.piece_lines(sub.pieces, [self.line(it.start)] * 2), src,
                                note=True if note else None)
                    first = False
                elif isinstance(sub, T.ListBlock):
                    self.render_list(sub, note)
                else:
                    self.render_blocks([sub], note)

    def render_figure(self, fig: T.Figure):
        self.count("рисунки")
        p = self.new_par("Figure")
        prepared = [(g, self.figs.prepare(g)) for g in fig.graphics]
        prepared = [(g, r) for g, r in prepared if r is not None]
        total_w = sum(r[1] for _, r in prepared) or 1
        scale = min(1.0, TEXTWIDTH_MM / total_w)
        for g, (png, w, h) in prepared:
            run = p.add_run()
            run.add_picture(str(png), width=Mm(w * scale))
            for dp in run._r.iter(C.qn("wp:docPr")):
                dp.set("descr", Path(g.path).name if g.kind == "tikz" else Path(g.path).name)
        if not prepared:
            p.add_run(f"[рисунок {', '.join(g.path for g in fig.graphics)} не выгружен]")
        lines = [self.line(fig.start), self.line(fig.end)]
        self.record(p._p, "figure", lines, [[0, lines[0]]], number=fig.number, label=fig.label,
                    images=[g.path for g in fig.graphics])
        if fig.explain:
            # 12.10.2026: подрисуночный текст выгружается, как в PDF, — между рисунком и строкой «Рисунок N — …»
            # (ГОСТ 7.32-2017, п. 6.5.7); раньше \figexplain при выгрузке пропускался.
            ex = self.new_par("Image Caption")
            ex.paragraph_format.line_spacing = 1.0
            src = self.fill(ex, list(fig.explain))
            self.record(ex._p, "figure-explain", self.piece_lines(fig.explain, lines), src,
                        number=fig.number, label=fig.label)
        cap = self.new_par("Image Caption")
        pieces = [self.prefix_piece(f"Рисунок {fig.number} \u2014 ", fig.caption_span[0])] + list(fig.caption)
        src = self.fill(cap, pieces)
        self.record(cap._p, "figure-caption", self.piece_lines(fig.caption, lines), src,
                    number=fig.number, label=fig.label)

    def render_table(self, tbl: T.Table):
        self.count("таблицы")
        tlines = [self.line(tbl.start), self.line(tbl.end)]
        if tbl.caption or tbl.number:
            cap = self.new_par("Table Caption")
            pieces = [self.prefix_piece(f"Таблица {tbl.number} \u2014 ", tbl.caption_span[0])] + list(tbl.caption)
            src = self.fill(cap, pieces)
            self.record(cap._p, "table-caption", self.piece_lines(tbl.caption, tlines), src,
                        number=tbl.number, label=tbl.label)
        ncols = max([len(tbl.columns)] + [sum(c.span for c in row) for row in tbl.rows])
        cols = list(tbl.columns) + [T.Column("auto", "left")] * (ncols - len(tbl.columns))
        widths = column_widths(tbl, cols)
        t = self.doc.add_table(rows=len(tbl.rows), cols=ncols)
        setup_table(t, widths)
        meta = {}
        covered = set()          # позиции сетки (строка, столбец) под \multirow вышележащей ячейки
        vmerges = []             # (r, c, r2, c2): прямоугольники \multirow, объединяются после заполнения
        for r, row in enumerate(tbl.rows):
            c = 0
            for k, cell in enumerate(row):
                if c >= ncols:
                    self.log.warn(f"{self.file}:{self.line(cell.start)}: лишняя ячейка таблицы {tbl.number}")
                    break
                if (r, c) in covered:
                    # в LaTeX ячейка под \multirow пуста; в DOCX — продолжение вертикального объединения
                    if cell.pieces:
                        self.log.warn(f"{self.file}:{self.line(cell.start)}: непустая ячейка под \\multirow "
                                      f"в таблице {tbl.number}")
                    c += cell.span
                    continue
                tc = t.cell(r, c)
                if cell.span > 1:
                    tc = tc.merge(t.cell(r, min(c + cell.span - 1, ncols - 1)))
                if cell.rowspan > 1:
                    r2 = min(r + cell.rowspan - 1, len(tbl.rows) - 1)
                    c2 = min(c + cell.span - 1, ncols - 1)
                    covered.update((rr, cc) for rr in range(r + 1, r2 + 1) for cc in range(c, c2 + 1))
                    if r2 > r:
                        vmerges.append((r, c, r2, c2))
                p = tc.paragraphs[0]
                p.style = self.doc.styles["Table Text"]
                align = cell.align or cols[c].align
                p.alignment = ALIGN["left" if align == "justify" else align]
                src = self.fill(p, cell.pieces, size_pt=tbl.font_pt)
                if tbl.font_pt and not cell.pieces:
                    p.paragraph_format.line_spacing = 1.0
                meta[(r, k)] = (src, self.piece_lines(cell.pieces, [self.line(cell.start)] * 2))
                c += cell.span
        for r, c, r2, c2 in vmerges:
            merged = t.cell(r, c).merge(t.cell(r2, c2))
            merged.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        if len(t.rows):
            tr_pr = t.rows[0]._tr.get_or_add_trPr()
            hdr = OxmlElement("w:tblHeader")
            tr_pr.append(hdr)
        for p_el, ctx in C.iter_paragraphs_in(t._tbl):
            src, lines = meta.get((ctx["row"], ctx["col"]), ([], tlines))
            self.record(p_el, "table-cell", lines, src, table=tbl.number, row=ctx["row"], col=ctx["col"])
        if tbl.note:
            # 12.10.2026: примечание к таблице (\tablenote) выгружается, как в PDF: «Примечание — …» с абзацного отступа;
            # раньше при выгрузке пропускалось.
            nt = self.new_par("Normal")
            nt.paragraph_format.first_line_indent = Mm(12.5)
            pieces = [self.prefix_piece("Примечание \u2014 ", tbl.note_span[0])] + list(tbl.note)
            src = self.fill(nt, pieces)
            self.record(nt._p, "table-note", self.piece_lines(tbl.note, tlines), src, table=tbl.number)

    def render_code(self, code: T.Code):
        p = self.new_par("Code")
        lines = code.text.split("\n")
        for k, ln in enumerate(lines):
            if k:
                p.add_run().add_break()
            p.add_run(ln)
        l1 = self.line(code.start)
        src = []
        off = 0
        for k, ln in enumerate(lines):
            src.append([off, l1 + 1 + k])
            off += len(ln) + 1
        self.record(p._p, "code", [l1, self.line(code.end)], src)

    def render_bibliography(self, entries):
        for num, text, key, lines in entries:
            p = self.new_par("Bibliography")
            self.set_bib_numbering(p)
            p.add_run(text)
            self.record(p._p, "bib", lines, [[0, lines[0]]], file="parts/refs.bib", number=num, key=key)

    def set_bib_numbering(self, p):
        if self._bib_num_id is None:
            numbering = self.doc.part.numbering_part.element
            abs_id = "7301"
            absn = etree.fromstring(
                f'<w:abstractNum xmlns:w="{C.NS["w"]}" w:abstractNumId="{abs_id}">'
                '<w:multiLevelType w:val="singleLevel"/>'
                '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/>'
                '<w:lvlText w:val="%1."/><w:lvlJc w:val="left"/>'
                '<w:pPr><w:tabs><w:tab w:val="num" w:pos="567"/></w:tabs>'
                '<w:ind w:left="567" w:hanging="567"/></w:pPr></w:lvl></w:abstractNum>')
            first_num = numbering.find(qn("w:num"))
            if first_num is not None:
                first_num.addprevious(absn)
            else:
                numbering.append(absn)
            num = etree.fromstring(f'<w:num xmlns:w="{C.NS["w"]}" w:numId="7301">'
                                   f'<w:abstractNumId w:val="{abs_id}"/></w:num>')
            numbering.append(num)
            self._bib_num_id = "7301"
        ppr = p._p.get_or_add_pPr()
        numpr = OxmlElement("w:numPr")
        ilvl = OxmlElement("w:ilvl")
        ilvl.set(qn("w:val"), "0")
        nid = OxmlElement("w:numId")
        nid.set(qn("w:val"), self._bib_num_id)
        numpr.append(ilvl)
        numpr.append(nid)
        pstyle = ppr.find(qn("w:pStyle"))
        if pstyle is not None:
            pstyle.addnext(numpr)
        else:
            ppr.insert(0, numpr)

    # -- примечания (--comments) ----------------------------------------------

    def add_comments(self, replies: list[dict]):
        added = 0
        paras = [p_el for p_el, _ in C.iter_paragraphs(self.doc.element.body)]
        for item in replies:
            anchor = (item.get("anchor") or "").strip()
            text = item.get("text") or ""
            author = item.get("author") or "Claude"
            initials = item.get("initials") or "".join(w[0] for w in author.split())[:3]
            found = None
            na = one_to_one(anchor)
            for p_el in paras:
                t = one_to_one(C.node_text(p_el))
                idx = t.find(na)
                if idx < 0:
                    idx = t.lower().find(na.lower())
                if idx >= 0 and na:
                    found = (p_el, idx, idx + len(na))
                    break
            if not found:
                self.log.warn(f"примечание не добавлено: фрагмент «{anchor[:60]}» не найден")
                continue
            first, last = isolate_range(*found)
            paragraph = self.doc.paragraphs[0]  # родитель для Run не важен для разметки
            lines = text.split("\n")
            comment = self.doc.add_comment([Run(first, paragraph), Run(last, paragraph)],
                                           text=lines[0], author=author, initials=initials)
            for extra in lines[1:]:
                comment.add_paragraph(extra)
            added += 1
        return added


def tex_title(title: str) -> str:
    """Название из main.tex (\\addChapter) -> текст."""
    class _R:
        def cite(self, keys, pre, post, line):
            return "[" + ", ".join(keys) + "]"

        def ref(self, key, cmd, line):
            return key
    p = T.TexParser(title, _R())
    return T.plain_text(p.parse_inline(0, len(p.s), T.Style(), T.Ctx()))


def auto_label(env: str, level: int, n: int) -> str:
    if env == "enumerate":
        if level == 1:
            return f"{n})"
        if level == 2:
            return "\u2013"
        return f"{ASBUK[(n - 1) % len(ASBUK)]})"
    if env == "itemize":
        return {1: "\u2022", 2: "\u2013"}.get(level, "*")
    return ""


def set_run_font(run, name: str):
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for att in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(att), name)


def set_math_size(el, size_pt: float):
    half = str(int(round(size_pt * 2)))
    for mr in el.iter(C.qn("m:r")):
        rpr = mr.find(qn("w:rPr"))
        if rpr is None:
            rpr = OxmlElement("w:rPr")
            mt = mr.find(C.qn("m:t"))
            if mt is not None:
                mt.addprevious(rpr)
            else:
                mr.append(rpr)
        for tag in ("w:sz", "w:szCs"):
            e = rpr.find(qn(tag))
            if e is None:
                e = OxmlElement(tag)
                rpr.append(e)
            e.set(qn("w:val"), half)


def column_widths(tbl: T.Table, cols) -> list[float]:
    font = tbl.font_pt or 12
    char_mm = font * 0.5 * 25.4 / 72
    widths: list[float | None] = []
    for ci, col in enumerate(cols):
        if col.kind == "fixed" and col.width_mm:
            widths.append(col.width_mm + 2.5)
        elif col.kind == "auto":
            longest = 0
            for row in tbl.rows:
                c = 0
                for cell in row:
                    if c == ci and cell.span == 1:
                        text = "".join(p.text if p.kind == "text" else ("x" * 6 if p.kind == "math" else "\n")
                                       for p in cell.pieces)
                        longest = max([longest] + [len(s) for s in text.split("\n")])
                    c += cell.span
            widths.append(min(max(longest * char_mm + 4, 12), 70))
        else:
            widths.append(None)
    n_x = sum(1 for w in widths if w is None)
    fixed = sum(w for w in widths if w is not None)
    if n_x:
        rest = max(TEXTWIDTH_MM - fixed, 15 * n_x)
        widths = [w if w is not None else rest / n_x for w in widths]
    total = sum(widths)
    if total > TEXTWIDTH_MM:
        widths = [w * TEXTWIDTH_MM / total for w in widths]
    return widths


def setup_table(t, widths_mm):
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl = t._tbl
    tblpr = tbl.tblPr
    for tag in ("w:tblStyle", "w:tblBorders", "w:tblLayout"):
        for e in tblpr.findall(qn(tag)):
            tblpr.remove(e)
    twips = [int(round(w / 25.4 * 1440)) for w in widths_mm]
    tblw = tblpr.find(qn("w:tblW"))
    if tblw is None:
        tblw = OxmlElement("w:tblW")
        tblpr.insert(0, tblw)
    tblw.set(qn("w:w"), str(sum(twips)))
    tblw.set(qn("w:type"), "dxa")
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), "000000")
        borders.append(e)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    # Порядок по схеме: tblW, jc, tblCellSpacing, tblInd, tblBorders, shd, tblLayout, tblCellMar, tblLook.
    after = [qn(x) for x in ("w:shd", "w:tblCellMar", "w:tblLook", "w:tblCaption", "w:tblDescription")]
    anchor = next((c for c in tblpr if c.tag in after), None)
    if anchor is not None:
        anchor.addprevious(borders)
    else:
        tblpr.append(borders)
    after = [qn(x) for x in ("w:tblCellMar", "w:tblLook", "w:tblCaption", "w:tblDescription")]
    anchor = next((c for c in tblpr if c.tag in after), None)
    if anchor is not None:
        anchor.addprevious(layout)
    else:
        tblpr.append(layout)
    grid = tbl.tblGrid
    for gc, tw in zip(grid.findall(qn("w:gridCol")), twips):
        gc.set(qn("w:w"), str(tw))
    for row in t.rows:
        for ci, cell in enumerate(row.cells):
            if ci < len(widths_mm):
                cell.width = Mm(widths_mm[ci])


_ONE_TO_ONE = {ord(ch): " " for ch in "\u00a0\u2002\u2003\u2004\u2005\u2006\u2007\u2009\u200a\u202f\u205f\u3000\t\n"}


def one_to_one(s: str) -> str:
    return s.translate(_ONE_TO_ONE)


def _children_spans(p_el):
    out, off = [], 0
    for ch in p_el:
        if ch.tag == C.W_PPR:
            continue
        n = len(C.node_text(ch))
        out.append((ch, off, off + n))
        off += n
    return out


def split_runs(p_el, a: int, b: int) -> list:
    """Разрезать runs абзаца по границам a и b текста; вернуть дочерние элементы внутри [a, b)."""
    for pos in (a, b):
        for ch, s, e in _children_spans(p_el):
            if s < pos < e and ch.tag == C.W_R:
                ts = ch.findall(C.W_T)
                if len(ts) == 1 and all(c.tag in (C.W_T, C.W_RPR) for c in ch):
                    k = pos - s
                    right = copy.deepcopy(ch)
                    ts[0].text, right.find(C.W_T).text = ts[0].text[:k], ts[0].text[k:]
                    for t_el in (ts[0], right.find(C.W_T)):
                        t_el.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                    ch.addnext(right)
                break
    inside = [ch for ch, s, e in _children_spans(p_el) if s < b and e > a]
    if not inside:
        inside = [ch for ch, s, e in _children_spans(p_el) if s <= a <= e][:1]
    return inside


def isolate_range(p_el, a: int, b: int):
    """Пустые runs-метки до и после фрагмента [a, b) — границы примечания."""
    inside = split_runs(p_el, a, b)
    start = OxmlElement("w:r")
    end = OxmlElement("w:r")
    inside[0].addprevious(start)
    inside[-1].addnext(end)
    return start, end


# ============================================================================
# Главная функция
# ============================================================================

def sha1_file(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def parse_part_file(rel: str, resolver: Resolver, log: Log):
    raw = (ROOT / rel).read_text(encoding="utf-8")
    resolver.file = rel
    parser = T.TexParser(raw, resolver, lambda msg: log.warn(f"{rel}: {msg}"))
    return parser.parse(), parser


def main(argv=None):
    ap = argparse.ArgumentParser(description="Выгрузка ВКР из LaTeX в DOCX для рецензирования")
    ap.add_argument("--with-notes", action="store_true",
                    help="включить рабочие пояснения (worknote) серым курсивом")
    ap.add_argument("--comments", type=Path,
                    help='JSON: [{"anchor": "фрагмент", "text": "…", "author": "Claude"}] — примечания Word')
    ap.add_argument("--out", type=Path, help="путь DOCX (map.json кладётся рядом)")
    ap.add_argument("--date", default=dt.date.today().isoformat(), help="дата в имени файла")
    ap.add_argument("--reference", type=Path, default=C.REFERENCE_DOCX, help="reference.docx со стилями")
    ap.add_argument("--main", default="main.tex",
                    help="главный файл документа в thesis/ (по умолчанию main.tex; рядом должны быть .aux и .pdf)")
    ap.add_argument("--first-chapter", type=int, default=1,
                    help="номер первой главы документа (для отдельно собранной главы)")
    args = ap.parse_args(argv)

    log = Log()
    stem = Path(args.main).stem
    main_tex, aux_path, pdf_path = ROOT / f"{stem}.tex", ROOT / f"{stem}.aux", ROOT / f"{stem}.pdf"
    for p in (main_tex, aux_path, pdf_path):
        if not p.exists():
            sys.exit(f"нет {p}: соберите ВКР (cd thesis && latexmk main.tex)")
    newest = max((ROOT / "parts").glob("*.tex"), key=lambda p: p.stat().st_mtime)
    stale = newest.stat().st_mtime > aux_path.stat().st_mtime + 1

    if not args.reference.exists():
        import make_reference
        make_reference.build(args.reference)

    out = args.out or (C.REVIEW_DIR / (f"ВКР_для_правок_{args.date}" + ("_с_пояснениями" if args.with_notes else "")
                                        + ".docx"))
    out = out if out.is_absolute() else (Path.cwd() / out)
    map_path = out.parent / (out.stem + ".map.json")

    print(f"Разбор {main_tex.relative_to(ROOT)} и частей ВКР…")
    parts = read_main(main_tex, log)
    aux = Aux(aux_path)
    load_external_labels(main_tex, aux, log)
    resolver = Resolver(aux, log)
    for part in parts:
        if part.file:
            part.blocks, part.parser = parse_part_file(part.file, resolver, log)
        if part.notes_file and (ROOT / part.notes_file).exists():
            part.notes_blocks, part.notes_parser = parse_part_file(part.notes_file, resolver, log)
    n_warn = len(log.warnings)
    assign_numbers(parts, aux, log, args.first_chapter)
    if stale:
        if len(log.warnings) == n_warn and not any("main.aux" in w for w in log.warnings):
            print(f"  {newest.relative_to(ROOT)} новее main.aux, но все метки, номера и ссылки "
                  "с main.aux сошлись")
        else:
            log.warn(f"{newest.relative_to(ROOT)} новее main.aux — пересоберите PDF "
                     "(cd thesis && latexmk main.tex) и повторите выгрузку")

    math_items = []
    for part in parts:
        for blocks in (part.blocks, part.notes_blocks):
            for obj, display in T.iter_math(blocks):
                if display:
                    math_items.append((equation_tex(obj), True))
                else:
                    math_items.append((obj.text, False))
    print(f"Формулы: {len(set(math_items))} уникальных -> OMML (pandoc {pypandoc.get_pandoc_version()})…")
    math = convert_math(math_items, log)

    bib_text = (ROOT / "parts/refs.bib").read_text(encoding="utf-8") if (ROOT / "parts/refs.bib").exists() else ""
    first = aux.toc.get("Список использованных источников")
    last = int(aux.labels.get("LastPage", ("", "0"))[1] or 0)
    if not last:
        appx = [int(v[1]) for k, v in aux.labels.items() if k.startswith("appendix:") and v[1].isdigit()]
        last = (min(appx) - 1) if appx else pymupdf.open(pdf_path).page_count
    bib = []
    if first:
        raw_bib = extract_bibliography(pdf_path, first, last, bib_text, log)
        by_num = {n: k for k, n in aux.cites.items()}
        bib_lines = bib_entry_lines(bib_text)
        for num, text in raw_bib:
            key = by_num.get(num)
            lines = bib_lines.get(key, [1, 1])
            bib.append((num, text, key, lines))
        if len(bib) != len(aux.cites):
            log.warn(f"в PDF найдено {len(bib)} записей списка источников, в main.aux — {len(aux.cites)}")
    else:
        log.warn("в main.aux нет страницы списка источников")

    print("Сборка DOCX…")
    figs = FigureRenderer(log)
    b = Builder(args.reference, math, figs, log, args.with_notes)
    for part in parts:
        b.render_part(part, bib)

    header = b.doc.sections[0].header.paragraphs[0]
    header.text = (f"Рабочая копия для рецензирования, выгрузка {args.date}. "
                   "Источник истины — LaTeX; это не оформление ВКР.")

    if args.comments:
        replies = json.loads(args.comments.read_text(encoding="utf-8"))
        n = b.add_comments(replies)
        print(f"Примечания: добавлено {n} из {len(replies)}")

    # Проверка: канонический обход DOCX совпадает с картой.
    body_pars = [C.node_text(p) for p, _ in C.iter_paragraphs(b.doc.element.body)]
    if len(body_pars) != len(b.entries) or any(t != e["text"] for t, e in zip(body_pars, b.entries)):
        bad = next((k for k, (t, e) in enumerate(zip(body_pars, b.entries)) if t != e["text"]), None)
        raise SystemExit(f"внутренняя ошибка: карта абзацев не совпала с DOCX "
                         f"({len(body_pars)} абзацев, {len(b.entries)} записей, первое расхождение {bad})")

    cp = b.doc.core_properties
    cp.title = f"ВКР — рабочая копия для рецензирования ({args.date})"
    cp.subject = "Копия из LaTeX для правок; источник истины — LaTeX"
    cp.keywords = f"review-map:{map_path.name}"
    cp.comments = ("Рабочая копия ВКР. Правки переносятся в LaTeX (parts/*.tex) скриптом "
                   f"scripts/review_docx/import_changes.py; карта абзацев: {map_path.name}.")
    cp.author = "export.py"
    cp.last_modified_by = "export.py"
    now = dt.datetime.now().replace(microsecond=0)
    cp.created = cp.modified = now
    cp.revision = 1

    out.parent.mkdir(parents=True, exist_ok=True)
    b.doc.save(str(out))

    sources = {}
    for rel in sorted({e["file"] for e in b.entries}):
        path = ROOT / rel
        if path.exists():
            sources[rel] = {"sha1": sha1_file(path), "lines": path.read_text(encoding="utf-8").count("\n") + 1}
    data = {
        "format": C.MAP_FORMAT,
        "docx": out.name,
        "created": now.isoformat(),
        "with_notes": args.with_notes,
        "project_root": str(ROOT),
        "sources": sources,
        "counts": b.counts,
        "paragraphs": b.entries,
    }
    map_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\nDOCX: {out}\nКарта: {map_path}")
    print(f"Абзацев в карте: {len(b.entries)}")
    for part, c in b.counts.items():
        extra = ", ".join(f"{k} {v}" for k, v in c.items() if k != "абзацы" and v)
        print(f"  {part[:70]}: абзацев {c['абзацы']}" + (f"; {extra}" if extra else ""))
    if log.warnings:
        print(f"Предупреждений: {len(log.warnings)} (см. выше)")
    return out, map_path


if __name__ == "__main__":
    main()
