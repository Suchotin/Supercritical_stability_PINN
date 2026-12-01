"""Проверка помещения текста на слайдах deck:* по метрикам Montserrat (на ноутбуке шрифт не установлен, Quick Look
рисует Times, который уже Montserrat, поэтому по картинке Quick Look переполнение не видно).

Для каждой надписи (и ячейки таблицы) перенос строк моделируется жадно по пробелам, как в PowerPoint; высота строки —
1,219 кегля (hhea Montserrat; сверено с автоподгонкой PowerPoint 13.10.2026) с учётом межстрочного интервала и
отступов абзацев. Низ текста сравнивается с верхом ближайшего элемента под надписью (с перекрытием по горизонтали) и с
низом области содержимого слайда (7,05 дюйма). Шрифты: /tmp/montserrat/Montserrat-{Regular,Bold}.ttf
(github.com/JulietaUla/Montserrat).

Запуск:  uv run --no-project --with python-pptx --with pillow python check_fit.py файл.pptx
"""
import sys

from PIL import ImageFont
from pptx import Presentation
from pptx.oxml.ns import qn

E = 914400
FONTS = {False: "/tmp/montserrat/Montserrat-Regular.ttf", True: "/tmp/montserrat/Montserrat-Bold.ttf"}
_cache = {}
BOTTOM = 7.05


def font(bold, size):
    key = (bold, round(size*20))
    if key not in _cache:
        _cache[key] = ImageFont.truetype(FONTS[bold], key[1])
    return _cache[key]


def para_lines(p, width_pt):
    """Число строк абзаца и кегль (по наибольшему кеглю прогонов)."""
    words, size = [], 0
    pPr = p._p.find(qn("a:pPr"))
    # подпись в выступе первой строки («где», табуляция, пояснение): текст до табуляции стоит левее поля и ширину
    # строки не занимает
    skip = pPr is not None and int(pPr.get("indent", 0)) < 0 and "\t" in p.text
    for r in p.runs:
        sz = r.font.size.pt if r.font.size else 18
        if r._r.get_or_add_rPr().get("baseline") not in (None, "0"):
            sz_eff = sz*0.7
        else:
            sz_eff = sz
            size = max(size, sz)
        f = font(bool(r.font.bold), sz_eff)
        t = r.text
        if skip:
            if "\t" not in t:
                continue
            t, skip = t.split("\t", 1)[1], False
        parts = t.split(" ")
        for k, w in enumerate(parts):
            words.append((f.getlength(w)/20, f.getlength(" ")/20, k > 0))
    if not words:
        return 1, size or 12
    marL = int(pPr.get("marL", 0))/12700 if pPr is not None else 0
    width = width_pt - marL
    n, cur = 1, 0.0
    for w, sp, gap in words:
        add = w + (sp if gap and cur > 0 else 0)
        if cur + add > width and cur > 0:
            n, cur = n + 1, w
        else:
            cur += add
    return n, size or 12


def frame_height(tf, width_pt):
    h = 0.0
    paras = tf.paragraphs
    for i, p in enumerate(paras):
        n, size = para_lines(p, width_pt)
        ls = p.line_spacing if isinstance(p.line_spacing, float) else 1.0
        h += n*size*1.219*ls
        if i < len(paras) - 1:
            h += (p.space_after.pt if p.space_after is not None else 0)
    return h/72


def overlap_x(a, b):
    return min(a.left + a.width, b.left + b.width) - max(a.left, b.left) > 0.05*E


def main(path):
    prs = Presentation(path)
    bad = 0
    for num, sl in enumerate(prs.slides, 1):
        title = sl.shapes.title
        if title is None or not title.name.startswith("deck:"):
            continue
        shapes = [s for s in sl.shapes if s is not title]
        for sh in shapes:
            top = sh.top/E
            if sh.has_text_frame:
                tf = sh.text_frame
                w = (sh.width - (tf.margin_left or 91440) - (tf.margin_right or 91440))/12700
                est = top + 0.05 + frame_height(tf, w)
                label = tf.text[:50].replace("\n", " ")
            elif sh.has_table:
                tbl = sh.table
                est = top
                for row in tbl.rows:
                    hmax = row.height/E
                    for j, cell in enumerate(row.cells):
                        cw = (tbl.columns[j].width - 2*Inch006)/12700
                        hmax = max(hmax, frame_height(cell.text_frame, cw) + 0.06)
                    est += hmax
                label = "таблица"
            else:
                est = (sh.top + sh.height)/E
                label = f"рисунок {sh.name}"
            limit = BOTTOM
            for o in shapes:
                if o is not sh and o.top/E >= top + 0.05 and overlap_x(sh, o):
                    limit = min(limit, o.top/E)
            if est > limit + 0.02:
                bad += 1
                print(f"слайд {num} [{title.name[5:]}]: {label!r} — низ {est:.2f} > {limit:.2f} дюйма")
    print("переполнений:", bad)


Inch006 = int(0.06*E)

if __name__ == "__main__":
    main(sys.argv[1])
