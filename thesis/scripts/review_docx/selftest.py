"""Проверка полного цикла «LaTeX -> DOCX -> правки -> отчёт» во временном каталоге.

1. export.py -> DOCX и map.json;
2. копия с одним примечанием, одним исправлением в режиме рецензирования
   (удаление и вставка) и одной правкой без режима рецензирования; формулы не трогаются;
3. import_changes.py должен найти ровно эти четыре события с верными файлом и строками LaTeX;
4. число формул, рисунков и таблиц главы 1 в DOCX совпадает с PDF;
5. python-docx открывает все файлы; проверяются режимы --with-notes и --comments.
Временные файлы удаляются.

Запуск: /Users/suchotin/pinn/.venv/bin/python scripts/review_docx/selftest.py
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import export as E  # noqa: E402
import import_changes as I  # noqa: E402

import pymupdf  # noqa: E402
from docx import Document  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.text.run import Run  # noqa: E402

CHAPTER_FILE = "parts/chapter1.tex"
# (абзац, фрагмент) — фрагменты в авторском тексте, вне формул и worknote.


def _pick_words(n=3):
    """Слова для проверки, выбранные из текущего текста главы: из обычных абзацев
    (вне worknote, формул, рисунков, таблиц, пояснений «где» и комментариев), не короче
    9 букв и встречающиеся в исходнике ровно один раз, по одному на абзац. Так тест не
    зависит от конкретной редакции текста."""
    import re
    src = (C.ROOT / CHAPTER_FILE).read_text(encoding="utf-8")
    skip_env = ("worknote", "equation", "figure", "table", "where", "tabular", "tabularx")
    depth, words, used_par, par, sec = 0, [], set(), 0, 0
    for line in src.split("\n"):
        st = line.strip()
        if not st:
            par += 1
        if st.startswith("\\subsubsection") or st.startswith("\\subsection"):
            sec += 1
        for env in skip_env:
            if f"\\begin{{{env}}}" in st:
                depth += 1
            if f"\\end{{{env}}}" in st:
                depth -= 1
        if depth or st.startswith("%") or st.startswith("\\") or "$" in st or sec in used_par:
            continue
        for w in re.findall(r"[А-Яа-яЁё]{9,}", st):
            if src.count(w) == 1:
                words.append(w)
                used_par.add(sec)
                break
        if len(words) == n:
            return words
    raise SystemExit("не удалось выбрать слова для проверки")


_W = _pick_words()
COMMENT = (_W[0], _W[0])
TRACKED = (_W[1], _W[1], "примерно")
UNTRACKED = (_W[2], _W[2], "изменено")
REVIEWER = "Научный руководитель"

failures: list[str] = []


def check(cond: bool, msg: str):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def src_line(fragment: str) -> int:
    lines = (C.ROOT / CHAPTER_FILE).read_text(encoding="utf-8").split("\n")
    hits = [k + 1 for k, ln in enumerate(lines) if fragment in ln and not ln.lstrip().startswith("%")]
    return hits[0] if hits else -1


def find_paragraph(doc, entries, phrase: str):
    for (p_el, _), e in zip(C.iter_paragraphs(doc.element.body), entries):
        if e["kind"] == "text" and phrase in e["text"]:
            return p_el, e
    raise SystemExit(f"не найден абзац с «{phrase}»")


def make_edited_copy(docx: Path, map_path: Path, out: Path):
    entries = json.loads(map_path.read_text(encoding="utf-8"))["paragraphs"]
    doc = Document(str(docx))
    date = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    # 1) примечание
    p_el, e = find_paragraph(doc, entries, COMMENT[0])
    a = e["text"].find(COMMENT[1])
    first, last = E.isolate_range(p_el, a, a + len(COMMENT[1]))
    anchor_par = doc.paragraphs[0]
    doc.add_comment([Run(first, anchor_par), Run(last, anchor_par)],
                    text="Дать определение до первого употребления.", author=REVIEWER, initials="НР")

    # 2) исправление в режиме рецензирования: удалить «почти», вставить «примерно»
    p_el, e = find_paragraph(doc, entries, TRACKED[0])
    a = e["text"].find(TRACKED[1], e["text"].find(TRACKED[0]))
    runs = E.split_runs(p_el, a, a + len(TRACKED[1]))
    assert all(r.tag == C.W_R for r in runs), "фрагмент задевает формулу"
    dele = OxmlElement("w:del")
    ins = OxmlElement("w:ins")
    for el, rid in ((dele, "901"), (ins, "902")):
        el.set(qn("w:id"), rid)
        el.set(qn("w:author"), REVIEWER)
        el.set(qn("w:date"), date)
    runs[0].addprevious(dele)
    for r in runs:
        dele.append(r)
        for t in r.findall(C.W_T):
            t.tag = C.W_DEL_TEXT
    new_r = copy.deepcopy(runs[0])
    for t in new_r.findall(C.W_DEL_TEXT):
        t.tag = C.W_T
        t.text = TRACKED[2]
    ins.append(new_r)
    dele.addnext(ins)

    # 3) правка без режима рецензирования
    p_el, e = find_paragraph(doc, entries, UNTRACKED[0])
    a = e["text"].find(UNTRACKED[1])
    runs = E.split_runs(p_el, a, a + len(UNTRACKED[1]))
    assert all(r.tag == C.W_R for r in runs), "фрагмент задевает формулу"
    runs[0].find(C.W_T).text = UNTRACKED[2]
    for r in runs[1:]:
        r.getparent().remove(r)

    doc.save(str(out))


def count_docx_chapter(docx: Path, chapter: int):
    doc = Document(str(docx))
    body = doc.element.body
    inside = False
    eq = fig = tab = 0
    for el in body:
        if el.tag == C.W_P:
            text = C.node_text(el)
            style = el.find(f"{C.qn('w:pPr')}/{C.qn('w:pStyle')}")
            if style is not None and style.get(qn("w:val")) == "Heading1":
                inside = text.startswith(f"Глава {chapter}.")
                continue
            if inside:
                eq += len(el.findall(C.qn("m:oMathPara")))
                fig += len(el.findall(".//" + C.qn("w:drawing")))
        elif el.tag == C.W_TBL and inside:
            tab += 1
    return eq, fig, tab


def count_pdf_chapter(chapter: int):
    aux = (C.ROOT / "main.aux").read_text(encoding="utf-8", errors="replace")
    starts = {int(n): int(p) for n, p in re.findall(
        r"\\contentsline \{section\}\{\\numberline \{(\d+)\}.*?\}\{(\d+)\}\{section\.\d+\}", aux)}
    first = starts[chapter]
    last = starts.get(chapter + 1, first + 200) - 1
    doc = pymupdf.open(C.ROOT / "main.pdf")
    eqs, figs, tabs = set(), set(), set()
    for pno in range(first - 1, min(last, doc.page_count)):
        page = doc[pno]
        # Номер формулы — отдельный фрагмент «(1.N)» у правого поля (иногда в одной
        # строке PyMuPDF с конечной запятой формулы, поэтому проверяются span-ы).
        for b in page.get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                for s in ln["spans"]:
                    m = re.fullmatch(rf"\({chapter}\.(\d+)\)", s["text"].strip())
                    if m and s["bbox"][0] > page.rect.width * 0.7:
                        eqs.add(int(m.group(1)))
        text = page.get_text()
        figs.update(int(x) for x in re.findall(rf"Рисунок {chapter}\.(\d+) —", text))
        tabs.update(int(x) for x in re.findall(rf"Таблица {chapter}\.(\d+) —", text))
    return len(eqs), len(figs), len(tabs)


def main():
    with tempfile.TemporaryDirectory(prefix="review_docx_test_") as tmp:
        tmp = Path(tmp)
        print("1. Выгрузка")
        docx, map_path = E.main(["--out", str(tmp / "ВКР_тест.docx")])
        entries = json.loads(map_path.read_text(encoding="utf-8"))["paragraphs"]
        Document(str(docx))
        check(len(entries) > 0, f"DOCX открывается python-docx, абзацев в карте: {len(entries)}")

        print("\n2. Счёт формул, рисунков, таблиц главы 1: DOCX и PDF")
        d = count_docx_chapter(docx, 1)
        p = count_pdf_chapter(1)
        print(f"     DOCX: формул {d[0]}, рисунков {d[1]}, таблиц {d[2]}")
        print(f"     PDF:  формул {p[0]}, рисунков {p[1]}, таблиц {p[2]}")
        check(d == p, "счёт главы 1 в DOCX совпадает с PDF")

        print("\n3. Копия с правками и разбор")
        edited = tmp / "ВКР_тест_правки_НР.docx"
        make_edited_copy(docx, map_path, edited)
        Document(str(edited))
        data = I.main([str(edited), "--outdir", str(tmp)])      # карта ищется автоматически
        items = data["items"]
        check(sorted(i["type"] for i in items) == ["comment", "deletion", "edit", "insertion"],
              "найдены ровно 4 события: " + ", ".join(i["type"] for i in items))
        by = {i["type"]: i for i in items}
        exp = {
            "comment": ("anchor", COMMENT[1], src_line(COMMENT[1])),
            "insertion": ("inserted", TRACKED[2], src_line(TRACKED[1])),
            "deletion": ("deleted", TRACKED[1], src_line(TRACKED[1])),
            "edit": ("deleted", UNTRACKED[1], src_line(UNTRACKED[1])),
        }
        for t, (field, value, line) in exp.items():
            ev = by.get(t)
            if ev is None:
                check(False, f"{t}: нет события")
                continue
            check(ev.get(field) == value and ev["file"] == CHAPTER_FILE and ev["lines"] == [line, line],
                  f"{t}: «{ev.get(field)}» -> {ev['location']} (ожидалось {CHAPTER_FILE}:{line}), "
                  f"раздел {ev['section']}")
        check(by.get("edit", {}).get("inserted") == UNTRACKED[2], f"правка без рецензирования: «{UNTRACKED[1]}» -> «{UNTRACKED[2]}»")
        check(by.get("comment", {}).get("author") == REVIEWER, "автор примечания сохранён")
        md = (tmp / (edited.stem + ".changes.md")).read_text(encoding="utf-8")
        secs = {by[k].get("section") for k in ("comment", "edit") if k in by}
        check(all(f"### {x}." in md or f"### {x} " in md for x in secs if x) and f"{CHAPTER_FILE}:{src_line(COMMENT[1])}" in md,
              "отчёт .changes.md сгруппирован по разделам")

        print("\n4. Выгрузка с рабочими пояснениями и примечаниями Claude")
        replies = tmp / "replies.json"
        replies.write_text(json.dumps([{"anchor": COMMENT[1], "text": "Определение добавлено в п. 1.1.1.",
                                        "author": "Claude"}], ensure_ascii=False), encoding="utf-8")
        docx2, map2 = E.main(["--with-notes", "--comments", str(replies), "--out", str(tmp / "ВКР_тест_пояснения.docx")])
        doc2 = Document(str(docx2))
        notes = sum(1 for p in doc2.paragraphs if p.text.startswith(E.NOTE_LABEL))
        # 12.10.2026: считаются только части, подключённые в main.tex (без закомментированных строк): реферат
        # (\setNoAbstract) и исключённые приложения в выгрузку не входят.
        main_src = "\n".join(ln.split("%", 1)[0] for ln in (C.ROOT / "main.tex").read_text(encoding="utf-8").splitlines())
        used = set(re.findall(r"\{(parts/[\w-]+)\}", main_src))
        n_notes = sum(1 for rel in sorted(C.ROOT.glob("parts/*.tex"))
                      if f"parts/{rel.stem}" in used and rel.name != "title-draft.tex"
                      for _ in re.finditer(r"\\begin\{worknote\}", rel.read_text(encoding="utf-8")))
        check(notes == n_notes, f"рабочих пояснений в DOCX {notes}, в подключённых частях {n_notes}")
        with zipfile.ZipFile(docx2) as z:
            n_comments = z.read("word/comments.xml").decode().count("<w:comment ")
        check(n_comments == 1, "примечание из replies.json добавлено")
        data2 = I.main([str(docx2), "--outdir", str(tmp)])
        c = [i for i in data2["items"] if i["type"] == "comment"]
        check(len(data2["items"]) == 1 and c and c[0]["anchor"] == COMMENT[1] and c[0]["author"] == "Claude",
              "примечание Claude распознано разбором и привязано к фрагменту")

    print("\nИтог: " + ("проверка пройдена" if not failures else f"ошибок {len(failures)}"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
