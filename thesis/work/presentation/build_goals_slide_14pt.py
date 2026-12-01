"""Копия слайда «Цель и задачи исследования» с текстом, сокращённым под кегль 14 пт (13.10.2026, просьба автора:
«сократить, чтобы в 14 шрифт поместиться, не теряя задачи… продублируй слайд только»).

Слайд автора не изменяется: сразу после него вставляется копия (build_significance_slide.duplicate_after), и в ней
заменяются только текст и кегль. Оформление абзацев (нумерация, выравнивание, интервал 150 %) и прогонов (шрифт, цвет)
берётся со слайда автора. Все шесть задач сохранены. Помещение проверено по метрикам Montserrat: 14 строк,
5,56 дюйма из 5,71 (у однострочных задач 5 и 6 запас 3–4 буквы).

Запуск из thesis/work/presentation (повторный запуск пересобирает ту же копию):
    uv run --no-project --with python-pptx python build_goals_slide_14pt.py [--src файл] [--out файл]
"""
import argparse
import copy
import re
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
from build_significance_slide import duplicate_after  # noqa: E402

MARK = "goals_14pt"   # имя надписи в копии: по нему повторный запуск находит уже собранный слайд
SIZE = 14
LATIN = re.compile(r"(DWO|PINN)")   # английские сокращения — с языком en-US, как на слайде автора

# Абзацы: (фрагменты (текст, жирный), пункт нумерованного списка) — порядок как на слайде автора
GOALS = [
    ([("Цель", True), (" ВКР — разработка физически информированного нейросетевого метода решения одномерной модели "
      "обогреваемого канала, оценка его погрешности и ограничений при расчёте колебаний волн плотности относительно "
      "численного решения той же модели, сопоставленного с расчётами по программе ТЕМПА-СК.", False)], False),
    ([("Для достижения цели были решены следующие ", False), ("задачи", True), (":", False)], False),
    ([("Проанализированы механизм и опасность DWO в каналах АЗ ВВЭР СКД, методы расчёта устойчивости течения и "
       "решения нестационарных задач с помощью PINN, сформулированы требования к нейросетевому методу.", False)], True),
    ([("Сформулирована одномерная модель обогреваемого канала с заданным перепадом давления и замыкающими "
       "соотношениями расчётов по программе ТЕМПА-СК, получено её численное решение.", False)], True),
    ([("Разработан нейросетевой метод с обучением на последовательных временных окнах, точным выполнением "
       "начального условия окна и контролем точности уравнений, без экспериментальных и расчётных данных.", False)],
     True),
    ([("Верифицировано численное решение, оценена погрешность интегрирования по времени и разбиения на контрольные "
       "объёмы, выполнено сопоставление с расчётами по программе ТЕМПА-СК на той же сетке.", False)], True),
    ([("Оценена погрешность метода при постоянной мощности и её увеличении, установлены причины отклонений.", False)],
     True),
    ([("Обоснован выбор расчётной сетки, оценены вычислительные затраты, применимость и ограничения метода.", False)],
     True),
]


def is_goals(slide):
    t = slide.shapes.title
    return t is not None and t.text_frame.text.startswith("Цель и задачи")


def fill_paragraph(p, segs):
    """Заменить прогоны абзаца, сохранив его свойства и оформление первого прогона."""
    runs = p.findall(qn("a:r"))
    tmpl = copy.deepcopy(runs[0].find(qn("a:rPr")))
    for el in runs + p.findall(qn("a:br")):
        p.remove(el)
    end = p.find(qn("a:endParaRPr"))
    for text, bold in segs:
        for part in filter(None, LATIN.split(text)):
            rPr = copy.deepcopy(tmpl)
            for k in ("b", "err", "dirty"):
                rPr.attrib.pop(k, None)
            rPr.set("lang", "en-US" if LATIN.fullmatch(part) else "ru-RU")
            rPr.set("sz", str(SIZE*100))
            if bold:
                rPr.set("b", "1")
            r = etree.Element(qn("a:r"))
            r.append(rPr)
            etree.SubElement(r, qn("a:t")).text = part
            if end is not None:
                end.addprevious(r)
            else:
                p.append(r)
    if end is not None:
        end.set("sz", str(SIZE*100))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE/"Prezentatsiya_VKR.pptx"))
    ap.add_argument("--out")
    args = ap.parse_args()

    prs = Presentation(args.src)
    built = [s for s in prs.slides if any(sh.name == MARK for sh in s.shapes)]
    if built:
        slide, how = built[0], "пересобран"
    else:
        src = next(s for s in prs.slides if is_goals(s))
        slide, how = duplicate_after(prs, src), "добавлен после слайда автора"
        next(sh for sh in slide.shapes if sh.name == "Текст 3").name = MARK
    body = next(sh for sh in slide.shapes if sh.name == MARK)
    paras = body.text_frame._txBody.findall(qn("a:p"))
    assert len(paras) == len(GOALS), f"на слайде {len(paras)} абзацев, ожидалось {len(GOALS)}"
    for p, (segs, _) in zip(paras, GOALS):
        fill_paragraph(p, segs)

    out = Path(args.out or args.src)
    prs.save(out)
    print(f"{out.name}: слайд {list(prs.slides).index(slide) + 1} «Цель и задачи» ({SIZE} пт) {how}")


if __name__ == "__main__":
    main()
