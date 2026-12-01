"""Сквозная нумерация рисунков и таблиц презентации (указание автора 15.10.2026: «нумерацию всех рисунков и таблиц
исправь»). Подписи «Рисунок N – …» и «Таблица N – …» нумеруются по порядку слайдов, на слайде — слева направо: сначала
левая колонка сверху вниз, затем правая (указание автора: «мы слева направо читаем»). Ссылки «рис. N», «табл. N» в тексте ведут к подписи с прежним номером на том же
слайде, иначе — к ближайшей предыдущей; ссылка из фразы об осях карты устойчивости — к рисунку «Карта устойчивости…».
Меняются только цифры в прогонах текста, оформление не трогается. Повторный запуск безопасен (нумерация та же).

Запуск из каталога deck/ (презентация закрыта в PowerPoint):
    uv run --no-project --with python-pptx python renumber_captions.py [--src файл] [--out файл] [--dry-run]
"""
import argparse
import re
from pathlib import Path

from pptx import Presentation
from pptx.opc.packuri import PackURI

HERE = Path(__file__).resolve().parent
CAPTION = re.compile(r"^\s*(Рисунок|Таблица)\s+(\d+)")
REF = re.compile(r"(рис\.|табл\.)\s*(\d+)")
KIND = {"Рисунок": "fig", "Таблица": "tab", "рис.": "fig", "табл.": "tab"}


def frames(slide):
    for sh in slide.shapes:
        if sh.has_text_frame:
            yield sh, sh.text_frame
        if sh.has_table:
            for row in sh.table.rows:
                for cell in row.cells:
                    yield sh, cell.text_frame


def replace_span(para, start, end, new):
    """Заменить символы [start, end) текста абзаца, сохранив разбиение на прогоны и их оформление."""
    pos = 0
    for r in para.runs:
        a, b = pos, pos + len(r.text)
        pos = b
        lo, hi = max(a, start), min(b, end)
        if lo >= hi:
            continue
        t = r.text
        r.text = t[:lo - a] + new + t[hi - a:]
        new = ""                                   # остаток числа в следующих прогонах удаляется


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE.parent/"Prezentatsiya_VKR.pptx"))
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    prs = Presentation(args.src)
    caps = []                                      # (слайд, верх, лево, абзац, вид, старый номер, начало, конец, текст)
    for i, sl in enumerate(prs.slides, 1):
        found = []
        for sh, tf in frames(sl):
            para = tf.paragraphs[0]
            text = "".join(r.text for r in para.runs)
            m = CAPTION.match(text)
            if m:
                found.append((i, sh.top, sh.left, para, KIND[m.group(1)], int(m.group(2)), m.start(2), m.end(2), text))
        half = prs.slide_width//2
        caps += sorted(found, key=lambda c: (c[2] >= half, c[1], c[2]))   # колонка по левому краю надписи
    counter, new_num = {"fig": 0, "tab": 0}, []
    for c in caps:
        counter[c[4]] += 1
        new_num.append(counter[c[4]])

    # ссылки в тексте: к какой подписи относятся (по прежним номерам)
    refs = []
    for i, sl in enumerate(prs.slides, 1):
        for sh, tf in frames(sl):
            for para in tf.paragraphs:
                text = "".join(r.text for r in para.runs)
                for m in REF.finditer(text):
                    kind, old = KIND[m.group(1)], int(m.group(2))
                    cand = [k for k, c in enumerate(caps) if c[4] == kind and c[5] == old]
                    if kind == "fig" and "карты устойчивости" in text:
                        cand = [k for k, c in enumerate(caps) if c[4] == "fig" and "Карта устойчивости" in c[8]]
                    same = [k for k in cand if caps[k][0] == i]
                    before = [k for k in cand if caps[k][0] < i]
                    k = (same or before[-1:] or cand[:1] or [None])[0]
                    refs.append((i, para, m.start(2), m.end(2), text, old, None if k is None else new_num[k]))

    for c, n in zip(caps, new_num):
        mark = "" if c[5] == n else f"  ({c[5]} → {n})"
        print(f"слайд {c[0]:2d}: {c[8][:c[7]]}{mark}  {c[8][c[7]:c[7] + 55]!r}")
    for i, para, a, b, text, old, n in refs:
        print(f"слайд {i:2d}: ссылка {text[max(0, a - 40):b + 4]!r}: {old} → {n}")
    if args.dry_run:
        return
    for c, n in zip(caps, new_num):
        if c[5] != n:
            replace_span(c[3], c[6], c[7], str(n))
    for i, para, a, b, text, old, n in refs:
        if n is not None and n != old:
            replace_span(para, a, b, str(n))
    for i, s in enumerate(prs.slides, 1):   # имена частей по порядку (см. build_deck.py)
        s.part.partname = PackURI(f"/ppt/slides/slide{i}.xml")
    out = Path(args.out or args.src)
    prs.save(out)
    print(f"{out.name}: рисунков {counter['fig']}, таблиц {counter['tab']}")


if __name__ == "__main__":
    main()
