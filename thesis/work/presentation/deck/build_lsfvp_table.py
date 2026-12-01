"""Слайд «PINN и законы сохранения: LSFVP-PINN»: вместо абзаца «Ограничение консервативности» — таблица результатов
статьи Zhang и др. (2026) для уравнения диффузии: ошибка и время LSFVP-PINN и других PINN по сравнению с методом
конечных объёмов со схемой Кранка — Николсон на той же сетке (указание автора 15.10.2026).

Числа — табл. 6 статьи (с. 8–9: МКО — пятиточечный шаблон, Кранк — Николсон, сетка 129×129; «Inference Time» и
«L2 Error») и табл. 3 (полное время обучения в той же задаче). Время PINN в табл. 6 — вычисление обученной сети в
один момент, обучение в него не входит, поэтому оно дано отдельной колонкой.

Изменяются только фигуры «cons:limit-head», «cons:limit» (удаляются) и «lsfvp:table…» (пересоздаются); остальное
содержимое слайда, в том числе правки автора, не трогается. Слайд находится по имени заголовка «deck:conservation_lsfvp».

Запуск из каталога deck/ (презентация закрыта в PowerPoint):
    uv run --no-project --with python-pptx python build_lsfvp_table.py [--src файл] [--out файл]
"""
import argparse
import sys
from pathlib import Path

from pptx import Presentation
from pptx.opc.packuri import PackURI
from pptx.util import Emu

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
from build_deck import table, text  # noqa: E402

MARK = "deck:conservation_lsfvp"
REMOVE = ("cons:limit-head", "cons:limit")

CAPTION = ("Таблица 1 – Уравнение диффузии, сетка 129×129: сравнение с МКО по схеме Кранка — Николсон (Zhang и "
           "др., 2026)")
ROWS = [
    ["Метод", "Ошибка {i:L}{sub:2}", "Расчёт, с", "Обучение, с"],
    ["МКО, Кранк — Николсон", "4,03·10{sup:−6}", "2,01", "—"],
    ["AD-PINN", "5,27·10{sup:−1}", "2,7·10{sup:−3}", "511"],
    ["LSMPS-PINN", "1,34·10{sup:−2}", "2,5·10{sup:−3}", "146"],
    ["LSFVP-PINN", "5,92·10{sup:−3}", "2,8·10{sup:−3}", "240"],
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE.parent/"Prezentatsiya_VKR.pptx"))
    ap.add_argument("--out")
    args = ap.parse_args()

    prs = Presentation(args.src)
    sl = next(s for s in prs.slides if s.shapes.title is not None and s.shapes.title.name == MARK)
    cap = next(sh for sh in sl.shapes if sh.name == "cons:caption")
    for sh in [sh for sh in sl.shapes if sh.name in REMOVE or sh.name.startswith("lsfvp:table")]:
        sh._element.getparent().remove(sh._element)
    y = Emu(cap.top + cap.height).inches + 0.1
    t = text(sl, 0.55, y, 6.0, 0.42, CAPTION, size=11)
    t.name = "lsfvp:table-caption"
    tb = table(sl, 0.55, y + 0.43, 6.0, ROWS, [2.35, 1.25, 1.15, 1.25], size=10.5, row_h=0.22)
    tb.name = "lsfvp:table"
    for i, s in enumerate(prs.slides, 1):   # имена частей по порядку (см. build_deck.py)
        s.part.partname = PackURI(f"/ppt/slides/slide{i}.xml")
    out = Path(args.out or args.src)
    prs.save(out)
    print(f"{out.name}: слайд {list(prs.slides).index(sl) + 1}: таблица вместо «Ограничения консервативности», "
          f"низ таблицы {y + 0.43 + 0.22*len(ROWS):.2f} дюйма")


if __name__ == "__main__":
    main()
