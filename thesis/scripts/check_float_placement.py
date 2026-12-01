"""Проверка размещения рисунков и таблиц главы 3 по PDF (ГОСТ 7.32-2017, пп. 6.5.1, 6.6).

Для каждого рисунка и таблицы сравнивает страницу подписи («Рисунок 3.N —», «Таблица 3.N —») со страницей
первой ссылки в тексте («рисунке 3.N», «таблицу 3.N», «рисунках 3.4 и 3.5» и т. п.). Допустимо: та же или
следующая страница.

Запуск (из каталога thesis/):
  /Users/suchotin/pinn/.venv/bin/python scripts/check_float_placement.py main.pdf
Сборка без рабочих пояснений для проверки окончательной расстановки:
  latexmk -outdir=/tmp/thesis_final -jobname=main_final -usepretex='\\AtBeginDocument{\\worknotesfalse}' main.tex
  /Users/suchotin/pinn/.venv/bin/python scripts/check_float_placement.py /tmp/thesis_final/main_final.pdf
"""
import re
import sys

import pymupdf


def main(pdf, chapter="3"):
    doc = pymupdf.open(pdf)
    cap, ref = {}, {}
    num = rf"{chapter}\.\d+"
    for i in range(doc.page_count):
        text = re.sub(r"\s+", " ", re.sub(r"-\n", "", doc[i].get_text()))
        for kind, pat in (("Таблица", rf"Таблица ({num}) —"), ("Рисунок", rf"Рисунок ({num}) —")):
            for m in re.finditer(pat, text):
                cap.setdefault((kind, m.group(1)), i + 1)
        for m in re.finditer(rf"(таблиц\w*|рисун\w*)\s+((?:{num})(?:\s*(?:,|и|–|—)\s*(?:{num}))*)", text):
            kind = "Таблица" if m.group(1).startswith("таблиц") else "Рисунок"
            for n in re.findall(num, m.group(2)):
                ref.setdefault((kind, n), i + 1)
    bad = 0
    for key in sorted(cap, key=lambda k: (k[0], int(k[1].split(".")[1]))):
        r = ref.get(key)
        ok = r is not None and 0 <= cap[key] - r <= 1
        bad += not ok
        print(f"{key[0]} {key[1]}: подпись с. {cap[key]}, первая ссылка с. {r}" + ("" if ok else "  <-- проверить"))
    print(f"Не на странице ссылки или следующей: {bad}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "main.pdf")
