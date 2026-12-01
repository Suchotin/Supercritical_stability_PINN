"""Разбор подмножества LaTeX из parts/*.tex в блоки для выгрузки в DOCX.

Поддерживается то, что реально используется в проекте: заголовки, абзацы,
встроенные и выключные формулы, окружение where, списки, рисунки, таблицы
(tabular/tabularx), рабочие блоки worknote, \\cite/\\ref/\\eqref.
Для каждого фрагмента запоминается смещение в исходном файле, чтобы
map.json связывал абзацы DOCX со строками LaTeX.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field, replace

PAR = "\x00"          # маркер пустой строки (конец абзаца) в очищенном тексте
NBSP = "\u00a0"
NNBSP = "\u202f"      # узкий неразрывный пробел (\\, в тексте)
MINUS = "\u2212"


# ----------------------------------------------------------------------------
# Модель данных
# ----------------------------------------------------------------------------

@dataclass
class Style:
    bold: bool = False
    italic: bool = False
    mono: bool = False
    sup: bool = False
    sub: bool = False
    lang: str | None = None


@dataclass
class Piece:
    kind: str                 # text | math | br | tab
    text: str = ""            # текст или TeX-код формулы
    pos: int = 0              # смещение в исходном файле
    style: Style = field(default_factory=Style)


@dataclass
class Block:
    start: int                # смещение начала блока в исходном файле
    end: int                  # смещение конца


@dataclass
class Heading(Block):
    level: int = 2            # 1 — глава, 2 — 1.1, 3 — 1.1.1, 4 — paragraph
    pieces: list = field(default_factory=list)
    numbered: bool = True
    label: str | None = None
    number: str | None = None          # назначается при нумерации


@dataclass
class Para(Block):
    pieces: list = field(default_factory=list)
    continuation: bool = False         # продолжение абзаца после формулы/списка
    align: str | None = None


@dataclass
class Equation(Block):
    tex: str = ""
    numbered: bool = True
    label: str | None = None
    number: str | None = None


@dataclass
class WhereItem:
    label: str | None
    pieces: list
    start: int
    end: int


@dataclass
class Where(Block):
    items: list = field(default_factory=list)


@dataclass
class ListItem:
    label: str | None            # явная метка \item[...]
    blocks: list
    start: int
    end: int


@dataclass
class ListBlock(Block):
    env: str = "enumerate"
    items: list = field(default_factory=list)
    level: int = 1


@dataclass
class Graphic:
    kind: str                   # graphics | tikz
    path: str
    width_frac: float | None    # доля \textwidth
    width_mm: float | None
    pos: int


@dataclass
class Figure(Block):
    graphics: list = field(default_factory=list)
    caption: list = field(default_factory=list)
    caption_span: tuple = (0, 0)
    explain: list = field(default_factory=list)     # \figexplain{…}: подрисуночный текст (ГОСТ 7.32-2017, п. 6.5.7)
    explain_span: tuple = (0, 0)
    label: str | None = None
    number: str | None = None


@dataclass
class Column:
    kind: str                   # auto | fixed | X
    align: str                  # left | center | right | justify
    width_mm: float | None = None


@dataclass
class Cell:
    pieces: list
    span: int
    start: int
    end: int
    align: str | None = None
    rowspan: int = 1            # \multirow{n}{...}{...}: ячейка объединяется с n−1 строками ниже


@dataclass
class Table(Block):
    caption: list = field(default_factory=list)
    caption_span: tuple = (0, 0)
    note: list = field(default_factory=list)        # \tablenote{…}: «Примечание — …» под таблицей
    note_span: tuple = (0, 0)
    label: str | None = None
    number: str | None = None
    columns: list = field(default_factory=list)
    rows: list = field(default_factory=list)      # list[list[Cell]]
    font_pt: float | None = None
    full_width: bool = False


@dataclass
class Worknote(Block):
    blocks: list = field(default_factory=list)


@dataclass
class Code(Block):
    text: str = ""


@dataclass
class Ctx:
    note: bool = False
    lang: str | None = None
    list_level: int = 0


class TexError(Exception):
    pass


# ----------------------------------------------------------------------------
# Предобработка: комментарии, пустые строки, ведущие пробелы
# ----------------------------------------------------------------------------

_VERB_BEGIN = re.compile(r"\\begin\{(lstlisting|verbatim|minted)\}")
_VERB_END = re.compile(r"\\end\{(lstlisting|verbatim|minted)\}")


def _comment_pos(line: str) -> int | None:
    """Позиция неэкранированного % или None."""
    i = 0
    while i < len(line):
        c = line[i]
        if c == "\\":
            i += 2
            continue
        if c == "%":
            return i
        i += 1
    return None


def preprocess(raw: str):
    """Очищенный текст и массив смещений каждого символа в исходнике.

    Как в TeX: комментарий съедает конец строки, ведущие пробелы строки
    пропускаются, строка из одних пробелов даёт конец абзаца (PAR).
    Содержимое verbatim-окружений копируется без изменений.
    """
    out: list[str] = []
    origin: list[int] = []
    offset = 0
    in_verb = False
    for line in raw.split("\n"):
        if in_verb:
            for k, ch in enumerate(line + "\n"):
                out.append(ch)
                origin.append(offset + k)
            if _VERB_END.search(line):
                in_verb = False
            offset += len(line) + 1
            continue
        cpos = _comment_pos(line)
        content = line if cpos is None else line[:cpos]
        if line.strip() == "":
            out.append(PAR)
            origin.append(offset)
        elif not (cpos is not None and content.strip() == ""):
            lead = len(content) - len(content.lstrip(" \t"))
            for k in range(lead, len(content)):
                out.append(content[k])
                origin.append(offset + k)
            if cpos is None:
                out.append(" ")
                origin.append(offset + len(line))
            if _VERB_BEGIN.search(content):
                in_verb = True
                out.append("\n")
                origin.append(offset + len(line))
        offset += len(line) + 1
    origin.append(len(raw))           # позиция «после конца»
    return "".join(out), origin


# ----------------------------------------------------------------------------
# Простые формулы -> текст (единицы измерения, числа)
# ----------------------------------------------------------------------------

_SM_DEG = re.compile(r"\^\s*(?:\{\s*\\circ\s*\}|\\circ(?![A-Za-z]))")
_SM_SUP = re.compile(r"\^\s*(?:\{\s*(-?\s*\d+)\s*\}|(\d))")
_SM_CMD = re.compile(r"\\(cdot|times|pm|mp|%|,)(?![A-Za-z])")
_SM_SYM = {"cdot": "\u00b7", "times": "\u00d7", "pm": "\u00b1", "mp": "\u2213", "%": "%", ",": NNBSP}


def simple_math(tex: str):
    """Список (текст, верхний_индекс) для «формул» вида м$^3$, $\\cdot$, $1{,}5$.

    Возвращает None, если формула содержит буквы или структуры: тогда она
    выгружается как формула Word.
    """
    t = tex.strip()
    if not t:
        return None
    res: list[list] = []

    def add(txt, sup):
        if res and res[-1][1] == sup:
            res[-1][0] += txt
        else:
            res.append([txt, sup])

    i = 0
    while i < len(t):
        c = t[i]
        if c.isspace():
            i += 1
            continue
        m = _SM_DEG.match(t, i)
        if m:
            add("\u00b0", False)
            i = m.end()
            continue
        m = _SM_SUP.match(t, i)
        if m:
            add((m.group(1) or m.group(2)).replace(" ", "").replace("-", MINUS), True)
            i = m.end()
            continue
        m = _SM_CMD.match(t, i)
        if m:
            add(_SM_SYM[m.group(1)], False)
            i = m.end()
            continue
        if t.startswith("{,}", i):
            add(",", False)
            i += 3
            continue
        if c.isdigit() or c in ".,":
            add(c, False)
            i += 1
            continue
        if c == "-":
            add(MINUS, False)
            i += 1
            continue
        return None
    return [(a, b) for a, b in res]


# ----------------------------------------------------------------------------
# Разборщик
# ----------------------------------------------------------------------------

BLOCK_ENVS = {
    "equation", "equation*", "align", "align*", "gather", "gather*", "multline", "multline*",
    "displaymath", "where", "enumerate", "itemize", "description", "figure", "figure*",
    "table", "table*", "tabular", "tabularx", "tabular*", "longtable", "worknote",
    "otherlanguage", "center", "flushleft", "flushright", "lstlisting", "verbatim", "minted",
    "minipage", "quote", "quotation", "titlepage",
}
INLINE_ENVS = {"math"}
MATH_ENVS = {"equation", "equation*", "align", "align*", "gather", "gather*",
             "multline", "multline*", "displaymath"}
HEADING_CMDS = {"section": 1, "subsection": 2, "subsubsection": 3, "paragraph": 4}

TEXT_SYMBOLS = {
    "%": "%", "&": "&", "_": "_", "#": "#", "$": "$", "{": "{", "}": "}", " ": " ",
    ",": NNBSP, ";": "\u2005", ":": "\u2005", ">": " ", "!": "", "-": "", "@": "", "/": "",
    "S": "\u00a7", "dots": "\u2026", "ldots": "\u2026", "textellipsis": "\u2026",
    "textendash": "\u2013", "textemdash": "\u2014", "textdegree": "\u00b0", "No": "\u2116",
    "LaTeX": "LaTeX", "TeX": "TeX", "slash": "/", "textbackslash": "\\",
    "textasciitilde": "~", "guillemotleft": "\u00ab", "guillemotright": "\u00bb",
    "quad": "\u2003", "qquad": "\u2003\u2003", "enspace": "\u2002", "thinspace": NNBSP,
    "nobreakspace": NBSP, "textbar": "|", "textless": "<", "textgreater": ">",
    "copyright": "\u00a9", "textregistered": "\u00ae", "textasciicircum": "^",
    "textquotedblleft": "\u201c", "textquotedblright": "\u201d", "textperthousand": "\u2030",
}
IGNORE_0 = {
    "centering", "raggedright", "RaggedRight", "raggedleft", "RaggedLeft", "Centering",
    "noindent", "indent", "relax", "protect", "phantomsection", "hfill", "vfill", "hfil",
    "smallskip", "medskip", "bigskip", "clearpage", "newpage", "cleardoublepage",
    "footnotesize", "small", "normalsize", "large", "Large", "LARGE", "huge", "Huge",
    "scriptsize", "tiny", "mdseries", "upshape", "normalfont", "rmfamily", "sffamily",
    "allowbreak", "nobreak", "ignorespaces", "unskip", "strut", "arraybackslash",
    "hline", "toprule", "midrule", "bottomrule", "makeatletter", "makeatother",
    "sloppy", "fussy", "maketitle", "tableofcontents", "printbibliography", "null",
    "leavevmode", "break", "pagebreak", "nopagebreak", "frenchspacing", "selectfont",
}
IGNORE_ARGS = {   # команда -> число обязательных аргументов (игнорируются вместе с ними)
    "hspace": 1, "vspace": 1, "addvspace": 1, "hyphenation": 1, "pagestyle": 1,
    "thispagestyle": 1, "setcounter": 2, "addtocounter": 2, "phantom": 1, "vphantom": 1,
    "hphantom": 1, "addcontentsline": 3, "captionsetup": 1, "setlength": 2, "color": 1,
    "selectlanguage": 1, "plansourceurl": 2, "plansourcefile": 2, "bibliographystyle": 1,
    "addbibresource": 1, "cline": 1, "fontsize": 2, "linespread": 1, "rule": 2,
    "enlargethispage": 1, "newcommand": 2, "renewcommand": 2,
}


class TexParser:
    def __init__(self, raw: str, resolver, warn=None):
        self.raw = raw
        self.s, self.origin = preprocess(raw)
        self.resolver = resolver
        self.warn = warn or (lambda msg: None)
        starts = [0]
        for m in re.finditer("\n", raw):
            starts.append(m.end())
        self.line_starts = starts
        self.labels: list[tuple[str, int]] = []
        self._unknown: set[str] = set()

    # -- позиции ---------------------------------------------------------------

    def pos(self, i: int) -> int:
        return self.origin[min(max(i, 0), len(self.origin) - 1)]

    def line_of(self, raw_offset: int) -> int:
        return bisect.bisect_right(self.line_starts, raw_offset)

    # -- низкоуровневое чтение -------------------------------------------------

    def read_cmd(self, i: int):
        """s[i] == '\\'. Возвращает (имя, конец_имени, позиция_после_пробелов)."""
        s = self.s
        j = i + 1
        if j < len(s) and (s[j].isascii() and s[j].isalpha() or s[j] == "@"):
            while j < len(s) and (s[j].isascii() and s[j].isalpha() or s[j] == "@"):
                j += 1
            k = j
            while k < len(s) and s[k] in " \t\n":
                k += 1
            return s[i + 1:j], j, k
        if j < len(s):
            return s[j], j + 1, j + 1
        return "", j, j

    def match_brace(self, i: int) -> int:
        s = self.s
        depth = 0
        k = i
        while k < len(s):
            c = s[k]
            if c == "\\":
                k += 2
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return k
            k += 1
        raise TexError(f"несбалансированная скобка около строки {self.line_of(self.pos(i))}")

    def skip_ws(self, i: int, end: int, par: bool = False) -> int:
        s = self.s
        while i < end and (s[i] in " \t\n" or (par and s[i] == PAR)):
            i += 1
        return i

    def read_group(self, i: int, end: int):
        """Обязательный аргумент: (начало, конец, следующая_позиция)."""
        s = self.s
        j = self.skip_ws(i, end, par=True)
        if j < end and s[j] == "{":
            k = self.match_brace(j)
            return j + 1, k, k + 1
        if j < end and s[j] == "\\":
            _, e, _ = self.read_cmd(j)
            return j, e, e
        return j, min(j + 1, end), min(j + 1, end)

    def read_opt(self, i: int, end: int):
        """Необязательный аргумент [...]: (начало, конец, следующая) или (None, None, i)."""
        s = self.s
        j = self.skip_ws(i, end)
        if j < end and s[j] == "[":
            depth = 0
            k = j + 1
            while k < end:
                c = s[k]
                if c == "\\":
                    k += 2
                    continue
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                elif c == "]" and depth == 0:
                    return j + 1, k, k + 1
                k += 1
        return None, None, i

    def star(self, i: int):
        return (True, i + 1) if i < len(self.s) and self.s[i] == "*" else (False, i)

    def find_env_end(self, i: int, env: str):
        pat = re.compile(r"\\(begin|end)\s*\{" + re.escape(env) + r"\}")
        depth = 1
        for m in pat.finditer(self.s, i):
            depth += 1 if m.group(1) == "begin" else -1
            if depth == 0:
                return i, m.start(), m.end()
        raise TexError(f"нет \\end{{{env}}} для окружения со строки {self.line_of(self.pos(i))}")

    def raw_text(self, a: int, b: int) -> str:
        return self.s[a:b]

    def warn_unknown(self, name: str, i: int):
        if name not in self._unknown:
            self._unknown.add(name)
            self.warn(f"неизвестная команда \\{name} (строка {self.line_of(self.pos(i))}); оставлен её аргумент")

    # -- блоки -----------------------------------------------------------------

    def parse(self) -> list:
        return self.parse_blocks(0, len(self.s), Ctx())

    def parse_blocks(self, i: int, end: int, ctx: Ctx) -> list:
        s = self.s
        blocks: list = []
        cur: list[Piece] = []
        state = {"cont": False, "cur_cont": False, "cur_start": None, "cur_end": None}
        style = Style(lang=ctx.lang)

        def flush(next_cont: bool):
            pieces = normalize_pieces(cur)
            if pieces:
                blocks.append(Para(start=state["cur_start"], end=state["cur_end"], pieces=pieces,
                                   continuation=state["cur_cont"]))
            cur.clear()
            state["cur_start"] = None
            state["cont"] = next_cont

        while i < end:
            c = s[i]
            if c == PAR:
                flush(False)
                i += 1
                continue
            if c == "\\":
                name, j, k = self.read_cmd(i)
                if name == "begin":
                    a, b, nxt = self.read_group(j, end)
                    env = s[a:b].strip()
                    if env in BLOCK_ENVS or env not in INLINE_ENVS:
                        flush(False)
                        body_a, body_b, after = self.find_env_end(nxt, env)
                        new = self.parse_env(env, i, body_a, body_b, after, ctx)
                        blocks.extend(new)
                        state["cont"] = env not in ("worknote", "otherlanguage", "titlepage")
                        i = after
                        continue
                if name in HEADING_CMDS or name == "chapterconclusions":
                    flush(False)
                    blk, i = self.parse_heading(name, i, k, end)
                    blocks.append(blk)
                    continue
                if name == "label":
                    a, b, nxt = self.read_group(k, end)
                    key = s[a:b].strip()
                    self.labels.append((key, self.pos(i)))
                    target = blocks[-1] if blocks and not cur else None
                    if isinstance(target, (Heading, Equation, Figure, Table)) and not target.label:
                        target.label = key
                    i = nxt
                    continue
                if name == "par":
                    flush(False)
                    i = k
                    continue
                if name in ("[", "("):
                    close = "\\]" if name == "[" else "\\)"
                    e = s.find(close, j)
                    if e < 0:
                        raise TexError("нет закрывающего " + close)
                    if name == "[":
                        flush(False)
                        blocks.append(Equation(start=self.pos(i), end=self.pos(e + 2),
                                               tex=s[j:e].strip(), numbered=False))
                        state["cont"] = True
                        i = e + 2
                        continue
            pieces, i = self.inline_token(i, end, style, ctx)
            if pieces:
                if not cur:
                    state["cur_start"] = pieces[0].pos
                    state["cur_cont"] = state["cont"]
                cur.extend(pieces)
                state["cur_end"] = self.pos(i)
        flush(False)
        return blocks

    def parse_heading(self, name: str, i: int, k: int, end: int):
        s = self.s
        if name == "chapterconclusions":
            a, b, nxt = self.read_group(k, end)
            num = s[a:b].strip()
            pieces = [Piece("text", f"Выводы по главе {num}", self.pos(i))]
            return Heading(start=self.pos(i), end=self.pos(nxt), level=2, pieces=pieces, numbered=False), nxt
        starred, k2 = self.star(k)
        _, _, k3 = self.read_opt(k2, end)
        a, b, nxt = self.read_group(k3, end)
        pieces = normalize_pieces(self.parse_inline(a, b, Style(), Ctx()))
        return Heading(start=self.pos(i), end=self.pos(nxt), level=HEADING_CMDS[name],
                       pieces=pieces, numbered=not starred), nxt

    # -- окружения ---------------------------------------------------------------

    def parse_env(self, env: str, begin_i: int, a: int, b: int, after: int, ctx: Ctx) -> list:
        s = self.s
        start, end = self.pos(begin_i), self.pos(after)
        if env == "worknote":
            inner = self.parse_blocks(a, b, replace(ctx, note=True))
            return [Worknote(start=start, end=end, blocks=inner)]
        if env == "otherlanguage":
            la, lb, nxt = self.read_group(a, b)
            lang = "en" if "english" in s[la:lb] else None
            return self.parse_blocks(nxt, b, replace(ctx, lang=lang))
        if env in ("center", "flushleft", "flushright", "quote", "quotation", "minipage", "titlepage"):
            if env == "minipage":
                _, _, a = self.read_opt(a, b)
                _, _, a = self.read_group(a, b)
            inner = self.parse_blocks(a, b, ctx)
            align = {"center": "center", "flushleft": "left", "flushright": "right"}.get(env)
            for blk in inner:
                if isinstance(blk, Para) and align:
                    blk.align = align
            return inner
        if env in MATH_ENVS:
            return [self.parse_math_env(env, a, b, start, end)]
        if env == "where":
            items = []
            for (ia, ib, la, lb) in self.split_items(a, b):
                label = None if la is None else plain_text(self.parse_inline(la, lb, Style(), ctx))
                pieces = normalize_pieces(self.parse_inline(ia, ib, Style(lang=ctx.lang), ctx))
                items.append(WhereItem(label=label, pieces=pieces, start=self.pos(ia), end=self.pos(ib)))
            return [Where(start=start, end=end, items=items)]
        if env in ("enumerate", "itemize", "description"):
            level = ctx.list_level + 1
            items = []
            for (ia, ib, la, lb) in self.split_items(a, b):
                label = None if la is None else plain_text(self.parse_inline(la, lb, Style(), ctx))
                inner = self.parse_blocks(ia, ib, replace(ctx, list_level=level))
                items.append(ListItem(label=label, blocks=inner, start=self.pos(ia), end=self.pos(ib)))
            return [ListBlock(start=start, end=end, env=env, items=items, level=level)]
        if env in ("figure", "figure*"):
            return [self.parse_figure(a, b, start, end)]
        if env in ("table", "table*"):
            return [self.parse_table_float(a, b, start, end)]
        if env in ("tabular", "tabularx", "tabular*", "longtable"):
            tbl = Table(start=start, end=end)
            self.parse_tabular(env, a, b, tbl)
            return [tbl]
        if env in ("lstlisting", "verbatim", "minted"):
            if env == "lstlisting":
                _, _, a = self.read_opt(a, b)
            if env == "minted":
                _, _, a = self.read_opt(a, b)
                _, _, a = self.read_group(a, b)
            text = s[a:b].strip("\n")
            return [Code(start=start, end=end, text=text)]
        self.warn(f"окружение {env} выгружено как обычный текст")
        return self.parse_blocks(a, b, ctx)

    def parse_math_env(self, env, a, b, start, end) -> Equation:
        body = self.s[a:b]
        label = None
        m = re.search(r"\\label\s*\{([^}]*)\}", body)
        if m:
            label = m.group(1).strip()
            self.labels.append((label, self.pos(a + m.start())))
        body = re.sub(r"\\label\s*\{[^}]*\}", "", body)
        numbered = not env.endswith("*") and env != "displaymath"
        if re.search(r"\\(nonumber|notag)\b", body):
            numbered = False
            body = re.sub(r"\\(nonumber|notag)\b", "", body)
        base = env.rstrip("*")
        if base in ("align", "gather", "multline"):
            inner = {"align": "aligned", "gather": "gathered", "multline": "gathered"}[base]
            body = "\\begin{%s}%s\\end{%s}" % (inner, body.strip(), inner)
        return Equation(start=start, end=end, tex=body.strip(), numbered=numbered, label=label)

    def split_items(self, a: int, b: int):
        """Пункты \\item верхнего уровня: (начало, конец, начало_метки, конец_метки)."""
        s = self.s
        marks = []
        depth = 0
        env_depth = 0
        i = a
        while i < b:
            c = s[i]
            if c == "\\":
                name, j, k = self.read_cmd(i)
                if name == "begin":
                    env_depth += 1
                elif name == "end":
                    env_depth -= 1
                elif name == "item" and depth == 0 and env_depth == 0:
                    marks.append((i, j))
                i = j
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            i += 1
        items = []
        for n, (ipos, after_name) in enumerate(marks):
            stop = marks[n + 1][0] if n + 1 < len(marks) else b
            la, lb, content = self.read_opt(after_name, stop)
            items.append((content, stop, la, lb))
        return items

    def parse_figure(self, a: int, b: int, start: int, end: int) -> Figure:
        s = self.s
        fig = Figure(start=start, end=end)
        _, _, i = self.read_opt(a, b)
        while i < b:
            if s[i] != "\\":
                i += 1
                continue
            name, j, k = self.read_cmd(i)
            if name == "includegraphics":
                _, k2 = self.star(j)
                oa, ob, k3 = self.read_opt(k2, b)
                ga, gb, nxt = self.read_group(k3, b)
                frac, mm = parse_width_option(s[oa:ob] if oa is not None else "")
                fig.graphics.append(Graphic("graphics", s[ga:gb].strip(), frac, mm, self.pos(i)))
                i = nxt
            elif name == "input":
                ga, gb, nxt = self.read_group(k, b)
                fig.graphics.append(Graphic("tikz", s[ga:gb].strip(), None, None, self.pos(i)))
                i = nxt
            elif name == "caption":
                _, _, k3 = self.read_opt(k, b)
                ca, cb, nxt = self.read_group(k3, b)
                fig.caption = normalize_pieces(self.parse_inline(ca, cb, Style(), Ctx()))
                fig.caption_span = (self.pos(ca), self.pos(cb))
                i = nxt
            elif name == "figexplain":
                ea, eb, nxt = self.read_group(k, b)
                fig.explain = normalize_pieces(self.parse_inline(ea, eb, Style(), Ctx()))
                fig.explain_span = (self.pos(ea), self.pos(eb))
                i = nxt
            elif name == "label":
                la, lb, nxt = self.read_group(k, b)
                fig.label = s[la:lb].strip()
                self.labels.append((fig.label, self.pos(i)))
                i = nxt
            elif name == "begin":
                ea, eb, nxt = self.read_group(j, b)
                env = s[ea:eb].strip()
                if env == "tikzpicture":
                    _, eb2, after = self.find_env_end(nxt, env)
                    fig.graphics.append(Graphic("tikz-inline", s[i:after], None, None, self.pos(i)))
                    i = after
                else:
                    i = nxt
            else:
                i = j
        return fig

    def parse_table_float(self, a: int, b: int, start: int, end: int) -> Table:
        s = self.s
        tbl = Table(start=start, end=end)
        _, _, i = self.read_opt(a, b)
        while i < b:
            if s[i] != "\\":
                i += 1
                continue
            name, j, k = self.read_cmd(i)
            if name == "caption":
                _, _, k3 = self.read_opt(k, b)
                ca, cb, nxt = self.read_group(k3, b)
                tbl.caption = normalize_pieces(self.parse_inline(ca, cb, Style(), Ctx()))
                tbl.caption_span = (self.pos(ca), self.pos(cb))
                i = nxt
            elif name == "tablenote":
                na, nb, nxt = self.read_group(k, b)
                tbl.note = normalize_pieces(self.parse_inline(na, nb, Style(), Ctx()))
                tbl.note_span = (self.pos(na), self.pos(nb))
                i = nxt
            elif name == "label":
                la, lb, nxt = self.read_group(k, b)
                tbl.label = s[la:lb].strip()
                self.labels.append((tbl.label, self.pos(i)))
                i = nxt
            elif name in ("footnotesize", "small", "scriptsize", "normalsize", "tiny"):
                tbl.font_pt = {"footnotesize": 10, "small": 10.95, "scriptsize": 8,
                               "normalsize": None, "tiny": 6}[name]
                i = j
            elif name == "begin":
                ea, eb, nxt = self.read_group(j, b)
                env = s[ea:eb].strip()
                if env in ("tabular", "tabularx", "tabular*", "longtable"):
                    body_a, body_b, after = self.find_env_end(nxt, env)
                    self.parse_tabular(env, body_a, body_b, tbl)
                    i = after
                else:
                    i = nxt
            else:
                i = j
        return tbl

    def parse_tabular(self, env: str, a: int, b: int, tbl: Table):
        s = self.s
        i = a
        if env in ("tabularx", "tabular*"):
            wa, wb, i = self.read_group(i, b)
            tbl.full_width = "\\textwidth" in s[wa:wb] or "\\linewidth" in s[wa:wb]
        if env == "longtable":
            _, _, i = self.read_opt(i, b)
        sa, sb, i = self.read_group(i, b)
        tbl.columns = parse_colspec(s[sa:sb])
        # строки по \\ верхнего уровня
        rows_ranges = []
        depth = 0
        row_start = i
        k = i
        while k < b:
            c = s[k]
            if c == "\\":
                if k + 1 < b and s[k + 1] == "\\" and depth == 0:
                    rows_ranges.append((row_start, k))
                    _, _, nxt = self.read_opt(k + 2, b)
                    row_start = nxt
                    k = nxt
                    continue
                k += 2
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            k += 1
        rows_ranges.append((row_start, b))
        for (ra, rb) in rows_ranges:
            cells_ranges = self.split_cells(ra, rb)
            if all(self.is_empty_cell(ca, cb) for ca, cb in cells_ranges):
                continue
            row = []
            for n, (ca, cb) in enumerate(cells_ranges):
                ca = self.skip_rules(ca, cb)
                span, align = 1, None
                j = self.skip_ws(ca, cb)
                if s.startswith("\\multicolumn", j):
                    _, _, k2 = self.read_cmd(j)
                    na, nb, k3 = self.read_group(k2, cb)
                    pa, pb, k4 = self.read_group(k3, cb)
                    xa, xb, _ = self.read_group(k4, cb)
                    span = int(s[na:nb].strip() or 1)
                    cols = parse_colspec(s[pa:pb])
                    align = cols[0].align if cols else None
                    ca, cb = xa, xb
                rowspan = 1
                j = self.skip_ws(ca, cb)
                if s.startswith("\\multirow", j):
                    # \multirow[vpos]{n}{ширина}[сдвиг]{текст}; n < 0 (объединение вверх) не поддерживается
                    _, _, k2 = self.read_cmd(j)
                    _, _, k2 = self.read_opt(k2, cb)
                    na, nb, k3 = self.read_group(k2, cb)
                    _, _, k4 = self.read_group(k3, cb)
                    _, _, k4 = self.read_opt(k4, cb)
                    xa, xb, _ = self.read_group(k4, cb)
                    try:
                        rowspan = max(1, int(s[na:nb].strip()))
                    except ValueError:
                        rowspan = 1
                    ca, cb = xa, xb
                pieces = normalize_pieces(self.parse_inline(ca, cb, Style(), Ctx()))
                row.append(Cell(pieces=pieces, span=span, start=self.pos(ca), end=self.pos(cb), align=align,
                                rowspan=rowspan))
            tbl.rows.append(row)

    def split_cells(self, a: int, b: int):
        s = self.s
        cells = []
        depth = 0
        start = a
        k = a
        in_math = False
        while k < b:
            c = s[k]
            if c == "\\":
                k += 2
                continue
            if c == "$":
                in_math = not in_math
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == "&" and depth == 0 and not in_math:
                cells.append((start, k))
                start = k + 1
            k += 1
        cells.append((start, b))
        return cells

    def skip_rules(self, a: int, b: int) -> int:
        s = self.s
        while True:
            j = self.skip_ws(a, b, par=True)
            m = re.match(r"\\(hline|toprule|midrule|bottomrule|cline\s*\{[^}]*\}|hhline\s*\{[^}]*\})", s[j:b])
            if not m:
                return j
            a = j + m.end()

    def is_empty_cell(self, a: int, b: int) -> bool:
        j = self.skip_rules(a, b)
        return self.s[j:b].strip() == ""

    # -- строчные элементы -------------------------------------------------------

    def parse_inline(self, a: int, b: int, style: Style, ctx: Ctx) -> list:
        out: list[Piece] = []
        i = a
        st = replace(style)
        while i < b:
            if self.s[i] == PAR:
                out.append(Piece("text", " ", self.pos(i), st))
                i += 1
                continue
            pieces, i = self.inline_token(i, b, st, ctx)
            out.extend(pieces)
        return out

    def inline_token(self, i: int, end: int, style: Style, ctx: Ctx):
        """Один строчный элемент; style может измениться (\\bfseries и т. п.)."""
        s = self.s
        c = s[i]
        if c == "{":
            k = self.match_brace(i)
            return self.parse_inline(i + 1, min(k, end), style, ctx), k + 1
        if c == "}":
            return [], i + 1
        if c == "~":
            return [Piece("text", NBSP, self.pos(i), replace(style))], i + 1
        if c == "$":
            return self.inline_math(i, end, style)
        if c == "\\":
            return self.inline_cmd(i, end, style, ctx)
        if c == PAR:
            return [Piece("text", " ", self.pos(i), replace(style))], i + 1
        # обычный текст до спецсимвола или смены строки исходника
        j = i
        line = self.line_of(self.pos(i))
        while j < end and s[j] not in "\\{}$~" + PAR:
            if j > i and self.line_of(self.pos(j)) != line:
                break
            j += 1
        return [Piece("text", ligatures(s[i:j]), self.pos(i), replace(style))], j

    def inline_math(self, i: int, end: int, style: Style):
        s = self.s
        if s.startswith("$$", i):
            e = s.find("$$", i + 2)
            if e < 0:
                raise TexError("нет закрывающего $$")
            return [Piece("math", s[i + 2:e].strip(), self.pos(i), replace(style))], e + 2
        k = i + 1
        depth = 0
        while k < len(s):
            c = s[k]
            if c == "\\":
                k += 2
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == "$" and depth <= 0:
                break
            k += 1
        else:
            raise TexError(f"нет закрывающего $ (строка {self.line_of(self.pos(i))})")
        tex = s[i + 1:k]
        simple = simple_math(tex)
        pos = self.pos(i)
        if simple is not None:
            return [Piece("text", t, pos, replace(style, sup=sup or style.sup)) for t, sup in simple], k + 1
        return [Piece("math", tex.strip(), pos, replace(style))], k + 1

    def inline_cmd(self, i: int, end: int, style: Style, ctx: Ctx):
        s = self.s
        name, j, k = self.read_cmd(i)
        pos = self.pos(i)
        # управляющие символы: пробел после них не съедается
        if len(name) == 1 and not name.isalpha():
            if name == "\\":
                _, _, nxt = self.read_opt(j, end)
                return [Piece("br", "", pos, replace(style))], nxt
            if name == "(":
                e = s.find("\\)", j)
                tex = s[j:e]
                return [Piece("math", tex.strip(), pos, replace(style))], e + 2
            if name in TEXT_SYMBOLS:
                txt = TEXT_SYMBOLS[name]
                return ([Piece("text", txt, pos, replace(style))] if txt else []), j
            return [Piece("text", name, pos, replace(style))], j
        if name in TEXT_SYMBOLS:
            txt = TEXT_SYMBOLS[name]
            # после словесной команды пробел съедается, но {} даёт явный разделитель
            return ([Piece("text", txt, pos, replace(style))] if txt else []), k
        if name in ("textbf", "textit", "emph", "textsl", "texttt", "textsc", "textrm", "textsf",
                    "textup", "textnormal", "mbox", "hbox", "text", "underline", "textsuperscript",
                    "textsubscript", "textmd"):
            a, b, nxt = self.read_group(k, end)
            st = replace(style)
            if name == "textbf":
                st.bold = True
            elif name in ("textit", "textsl"):
                st.italic = True
            elif name == "emph":
                st.italic = not style.italic
            elif name == "texttt":
                st.mono = True
            elif name == "textsuperscript":
                st.sup = True
            elif name == "textsubscript":
                st.sub = True
            elif name in ("textrm", "textup", "textnormal", "textmd"):
                st.italic = False if name in ("textup", "textnormal") else st.italic
                st.bold = False if name in ("textnormal", "textmd") else st.bold
            return self.parse_inline(a, b, st, ctx), nxt
        if name in ("nolinkurl", "url", "path"):
            a, b, nxt = self.read_group(k, end)
            return [Piece("text", s[a:b].replace("\\_", "_").replace("\\#", "#").replace("\\%", "%"),
                          pos, replace(style, mono=True))], nxt
        if name == "href":
            _, _, k2 = self.read_group(k, end)
            a, b, nxt = self.read_group(k2, end)
            return self.parse_inline(a, b, style, ctx), nxt
        if name in ("cite", "parencite", "autocite", "supercite", "textcite", "footcite"):
            _, k2 = self.star(j)
            oa1, ob1, k3 = self.read_opt(k2, end)
            oa2, ob2, k4 = self.read_opt(k3, end)
            a, b, nxt = self.read_group(k4, end)
            keys = [x.strip() for x in s[a:b].split(",") if x.strip()]
            pre = post = None
            if oa2 is not None:
                pre = plain_text(self.parse_inline(oa1, ob1, Style(), ctx))
                post = plain_text(self.parse_inline(oa2, ob2, Style(), ctx))
            elif oa1 is not None:
                post = plain_text(self.parse_inline(oa1, ob1, Style(), ctx))
            text = self.resolver.cite(keys, pre, post, self.line_of(pos))
            return [Piece("text", text, pos, replace(style))], nxt
        if name in ("ref", "eqref", "pageref", "autoref", "cref", "Cref", "nameref"):
            a, b, nxt = self.read_group(k, end)
            text = self.resolver.ref(s[a:b].strip(), name, self.line_of(pos))
            return [Piece("text", text, pos, replace(style))], nxt
        if name == "label":
            a, b, nxt = self.read_group(k, end)
            self.labels.append((s[a:b].strip(), pos))
            return [], nxt
        if name == "footnote":
            _, _, k2 = self.read_opt(k, end)
            a, b, nxt = self.read_group(k2, end)
            inner = self.parse_inline(a, b, style, ctx)
            return [Piece("text", " [сноска: ", pos, replace(style))] + inner + \
                   [Piece("text", "]", self.pos(b), replace(style))], nxt
        if name == "plansource":
            ca, cb, k2 = self.read_group(k, end)
            a, b, nxt = self.read_group(k2, end)
            return self.parse_inline(a, b, style, ctx) + \
                [Piece("text", f" [{s[ca:cb].strip()}]", self.pos(b), replace(style))], nxt
        if name == "thesisTotalCountsRu":
            # 13.10.2026: фраза об объёме работы (Thesis.cls, \@abstractTotalCountsRu) по счётчикам main.aux, как
            # в PDF; раньше команда была неизвестной, и во введении копии для правок фраза пропадала.
            fn = getattr(self.resolver, "total_counts_ru", None)
            if fn is not None:
                return [Piece("text", fn(self.line_of(pos)), pos, replace(style))], k
        if name == "churkinSource":
            return [Piece("text", "документ Чуркина [S14] (PDF)", pos, replace(style))], k
        if name == "nirpages":
            a, b, nxt = self.read_group(k, end)
            return [Piece("text", "Из НИР:", pos, replace(style, bold=True)),
                    Piece("text", f" с.{NBSP}", pos, replace(style))] + \
                self.parse_inline(a, b, style, ctx) + \
                [Piece("text", "; сверить с исходным PDF и обновить по итоговой модели.",
                       self.pos(b), replace(style))], nxt
        if name == "makecell":
            _, _, k2 = self.read_opt(k, end)
            a, b, nxt = self.read_group(k2, end)
            return self.parse_inline(a, b, style, ctx), nxt
        if name == "string":
            if j < len(s) and s[j] == "\\":
                n2, j2, _ = self.read_cmd(j)
                return [Piece("text", "\\" + n2, pos, replace(style))], j2
            return [Piece("text", s[j] if j < len(s) else "", pos, replace(style))], j + 1
        if name in ("textcolor", "colorbox"):
            _, _, k2 = self.read_group(k, end)
            a, b, nxt = self.read_group(k2, end)
            return self.parse_inline(a, b, style, ctx), nxt
        if name in ("bfseries",):
            style.bold = True
            return [], k
        if name in ("itshape", "em", "slshape"):
            style.italic = True if name != "em" else not style.italic
            return [], k
        if name == "ttfamily":
            style.mono = True
            return [], k
        if name in ("newline", "linebreak"):
            return [Piece("br", "", pos, replace(style))], k
        if name in IGNORE_0:
            return [], k
        if name in IGNORE_ARGS:
            nxt = k
            _, nxt = self.star(nxt)
            _, _, nxt = self.read_opt(nxt, end)
            for _ in range(IGNORE_ARGS[name]):
                _, _, nxt = self.read_group(nxt, end)
            return [], nxt
        if name in ("item",):
            return [], k
        if name == "begin":
            a, b, nxt = self.read_group(k, end)
            env = s[a:b].strip()
            body_a, body_b, after = self.find_env_end(nxt, env)
            if env == "math":
                return [Piece("math", s[body_a:body_b].strip(), pos, replace(style))], after
            self.warn(f"окружение {env} внутри строки (строка {self.line_of(pos)}) выгружено как текст")
            return self.parse_inline(body_a, body_b, style, ctx), after
        if name == "end":
            _, _, nxt = self.read_group(k, end)
            return [], nxt
        if name in ("input", "include"):
            a, b, nxt = self.read_group(k, end)
            self.warn(f"\\{name}{{{s[a:b]}}} вне рисунка пропущен")
            return [], nxt
        # неизвестная команда: сохраняем содержимое первого аргумента
        self.warn_unknown(name, i)
        j2 = self.skip_ws(j, end)
        if j2 < end and s[j2] == "{":
            a, b, nxt = self.read_group(j2, end)
            return self.parse_inline(a, b, style, ctx), nxt
        return [], k


# ----------------------------------------------------------------------------
# Вспомогательные функции
# ----------------------------------------------------------------------------

def ligatures(t: str) -> str:
    return (t.replace("---", "\u2014").replace("--", "\u2013")
             .replace("<<", "\u00ab").replace(">>", "\u00bb")
             .replace("``", "\u201c").replace("''", "\u201d").replace(",,", "\u201e"))


def normalize_pieces(pieces: list) -> list:
    """Схлопнуть пробелы как TeX и убрать пробелы по краям абзаца.

    Куски не склеиваются: у каждого своё смещение в исходнике (карта строк);
    соседние куски одного начертания объединяет в один run уже export.py.
    """
    out: list[Piece] = []
    prev_space = True
    for p in pieces:
        if p.kind == "text":
            t = re.sub(r"[ \t\n\r]+", " ", p.text)
            if prev_space and t.startswith(" "):
                t = t[1:]
            if not t:
                continue
            prev_space = t.endswith(" ")
            out.append(Piece("text", t, p.pos, p.style))
        elif p.kind == "br":
            if out and out[-1].kind == "text" and out[-1].text.endswith(" "):
                out[-1] = Piece("text", out[-1].text[:-1], out[-1].pos, out[-1].style)
                if not out[-1].text:
                    out.pop()
            out.append(p)
            prev_space = True
        else:
            out.append(p)
            prev_space = False
    while out and out[-1].kind == "text" and out[-1].text.endswith(" "):
        t = out[-1].text.rstrip(" ")
        if t:
            out[-1] = Piece("text", t, out[-1].pos, out[-1].style)
            break
        out.pop()
    while out and out[-1].kind == "br":
        out.pop()
    return out


def plain_text(pieces: list) -> str:
    return "".join(p.text for p in normalize_pieces(pieces) if p.kind == "text")


def parse_width_option(opts: str):
    """width=0.9\\textwidth -> (0.9, None); width=80mm -> (None, 80)."""
    m = re.search(r"width\s*=\s*([0-9.]*)\s*\\(textwidth|linewidth|columnwidth)", opts)
    if m:
        return float(m.group(1) or 1.0), None
    m = re.search(r"width\s*=\s*([0-9.]+)\s*(mm|cm|pt|in)", opts)
    if m:
        return None, to_mm(float(m.group(1)), m.group(2))
    return None, None


TEXTWIDTH_MM = 210 - 30 - 15


def to_mm(v: float, unit: str) -> float:
    return v * {"mm": 1, "cm": 10, "pt": 25.4 / 72.27, "bp": 25.4 / 72, "in": 25.4, "em": 4.2}[unit]


def dimen_mm(t: str) -> float | None:
    m = re.match(r"\s*([0-9.]*)\s*\\(textwidth|linewidth|columnwidth|hsize)", t)
    if m:
        return float(m.group(1) or 1.0) * TEXTWIDTH_MM
    m = re.match(r"\s*([0-9.]+)\s*(mm|cm|pt|bp|in|em)", t)
    if m:
        return to_mm(float(m.group(1)), m.group(2))
    return None


def _read_braced(spec: str, i: int):
    """spec[i] == '{' -> (содержимое, позиция после '}')."""
    depth = 0
    for k in range(i, len(spec)):
        if spec[k] == "{":
            depth += 1
        elif spec[k] == "}":
            depth -= 1
            if depth == 0:
                return spec[i + 1:k], k + 1
    return spec[i + 1:], len(spec)


def parse_colspec(spec: str) -> list:
    cols: list[Column] = []
    pending = None
    i = 0
    while i < len(spec):
        c = spec[i]
        if c in " |\t\n":
            i += 1
            continue
        if c == ">":
            j = i + 1
            while j < len(spec) and spec[j] == " ":
                j += 1
            content, i = _read_braced(spec, j)
            if re.search(r"\\(RaggedRight|raggedright)", content):
                pending = "left"
            elif re.search(r"\\(Centering|centering)", content):
                pending = "center"
            elif re.search(r"\\(RaggedLeft|raggedleft)", content):
                pending = "right"
            continue
        if c in "<@!":
            j = i + 1
            while j < len(spec) and spec[j] == " ":
                j += 1
            _, i = _read_braced(spec, j)
            continue
        if c == "*":
            n, i = _read_braced(spec, i + 1)
            sub, i = _read_braced(spec, i)
            for _ in range(int(n.strip() or 1)):
                cols.extend(parse_colspec(sub))
            continue
        if c in "lcr":
            cols.append(Column("auto", pending or {"l": "left", "c": "center", "r": "right"}[c]))
        elif c in "pmb":
            w, i = _read_braced(spec, i + 1)
            cols.append(Column("fixed", pending or "justify", dimen_mm(w)))
            pending = None
            continue
        elif c == "X":
            cols.append(Column("X", pending or "justify"))
        elif c == "C":          # тип столбца из Thesis.cls: >{\Centering\arraybackslash}X
            cols.append(Column("X", "center"))
        elif c == "L":
            cols.append(Column("X", "left"))
        elif c == "R":
            cols.append(Column("X", "right"))
        pending = None
        i += 1
    return cols


def iter_math(blocks):
    """Все формулы (TeX, выключная?) из дерева блоков — для пакетного перевода в OMML."""
    for blk in blocks:
        if isinstance(blk, Equation):
            yield blk, True
        elif isinstance(blk, (Para, Heading)):
            yield from ((p, False) for p in blk.pieces if p.kind == "math")
        elif isinstance(blk, Where):
            for it in blk.items:
                yield from ((p, False) for p in it.pieces if p.kind == "math")
        elif isinstance(blk, ListBlock):
            for it in blk.items:
                yield from iter_math(it.blocks)
        elif isinstance(blk, Figure):
            yield from ((p, False) for p in blk.caption if p.kind == "math")
            yield from ((p, False) for p in blk.explain if p.kind == "math")
        elif isinstance(blk, Table):
            yield from ((p, False) for p in blk.caption if p.kind == "math")
            yield from ((p, False) for p in blk.note if p.kind == "math")
            for row in blk.rows:
                for cell in row:
                    yield from ((p, False) for p in cell.pieces if p.kind == "math")
        elif isinstance(blk, Worknote):
            yield from iter_math(blk.blocks)
