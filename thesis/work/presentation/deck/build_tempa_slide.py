"""Слайд «Математическая модель канала» и новый слайд «Опорные расчёты по программе ТЕМПА-СК» (указания автора
16.10.2026).

1) На слайде модели явно перечислены допущения модели У. Амброзини — в тех же формулировках, что в списке слайда
   численного решения, где новое допущение (интегральное уравнение импульса) автор выделил синим. Источники:
   Ambrosini (2011), разд. 2 и 3.1; теплоёмкость стенки — IAEA-TECDOC-1746, разд. 9.2.2. Жёлтые пометки автора убраны.
   Закон изменения мощности остаётся на слайде модели (второе указание автора: «верни как было»); подпись к нему
   сужена, формула сдвинута влево, чтобы не заходить на колонку допущений. Скорость увеличения мощности 21,336 Вт/с
   одинакова во всех восьми расчётах (проверено по Supercritical_stability_PINN/Churkin-*.xlsx), Q̇_1 кратна 21,3 кВт.
2) Слайд ТЕМПА-СК: разбиение на контрольные объёмы в программе (ВКР, рис. 1.x — figures/chapter2/
   src_s14_fragmentation.png, оригинал из материалов расчётов) и кратко о методе (Баисов, 2022, разд. 4.2: FLIC, схема
   с разностями против потока; плотность зависит от давления и температуры); критерий возникновения колебаний —
   первый локальный максимум N_TPC(t) (ВКР, п. 3.1); таблица режимов и результатов (ВКР, табл. 3.1, прил. А, табл. 1.x).
   Автора документа S14 не упоминать (решение автора, thesis/AGENTS.md).

Новый слайд вставляется сразу после слайда модели и опознаётся по имени заголовка «deck:tempa»; повторный запуск
пересобирает его и блок допущений на слайде модели (фигуры «m5:*»). Нумерацию рисунков и таблиц после вставки
исправляет renumber_captions.py.

Запуск из каталога deck/ (презентация закрыта в PowerPoint):
    uv run --no-project --with python-pptx --with pillow python build_tempa_slide.py [--src файл] [--out файл]
        [--restore-from копия_до_переноса_закона_мощности.pptx]
"""
import argparse
import io
import sys
from copy import deepcopy
from pathlib import Path

from pptx import Presentation
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.packuri import PackURI
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
from build_conservation_slides import clear, named, new_like  # noqa: E402
from build_deck import move_after, table, text  # noqa: E402
from build_residual_slides import Column, bottom, by_name, fitted  # noqa: E402

MODEL, TEMPA = "deck:model", "deck:tempa"
TITLE = "Эталонные расчёты по программе ТЕМПА-СК"   # «эталонные», не «опорные» (автор, 16.10)
FRAG = Path("/Users/suchotin/pinn/thesis/figures/chapter2/src_s14_fragmentation.png")
ASSUMPTIONS = [
    "величины осреднены по сечению канала",
    "свойства воды зависят только от энтальпии (25 МПа)",
    "нет работы сил давления, диссипации и теплопроводности вдоль канала",
    "равномерный нагрев, без учёта теплоёмкости стенки",
]
REGIMES = [   # K_out, N_SPC, T_in °C, Δp кПа, Q̇_1 кВт, N_TPC(t_on)
    ("20", "0,5", "375", "120", "21,3", "3,21"),
    ("20", "1,0", "340", "120", "42,7", "2,80"),
    ("20", "1,5", "286", "120", "64,0", "2,93"),
    ("20", "2,0", "223", "120", "64,0", "3,35"),
    ("20", "2,5", "154", "120", "85,3", "3,73"),
    ("10", "1,5", "286", "100", "85,3", "3,53"),
    ("5", "1,5", "286", "93", "106,7", "4,28"),
    ("2", "1,5", "286", "87", "85,3", "нет до 4,62"),
]


def model_slide(sl):
    """Убрать жёлтые пометки и закон мощности, под обозначениями — список допущений модели Амброзини."""
    for sh in [sh for sh in sl.shapes if sh.name.startswith("m5:")]:
        sh._element.getparent().remove(sh._element)
    legend = next(sh for sh in sl.shapes if sh.name == "TextBox 10")
    paras = legend.text_frame.paragraphs
    while paras and ("".join(r.text for r in paras[-1].runs).strip() == ""
                     or "Не хватает" in "".join(r.text for r in paras[-1].runs)):
        paras[-1]._p.getparent().remove(paras[-1]._p)
        paras = legend.text_frame.paragraphs
    for sh in [sh for sh in sl.shapes if sh.name == "TextBox 11"]:   # пометка про скорость мощности
        sh._element.getparent().remove(sh._element)
    place_power(sl)
    for size in (12, 11):                          # обозначения 12 пт, если допущения не помещаются — 11 пт
        for p in legend.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(size)
        fitted(legend)
        c = Column(sl, Emu_in(legend.left), Emu_in(legend.width), bottom(legend))
        head = c.text("m5:assumptions-head", "{b:Допущения}", 14, gap=0.12)
        lst = c.text("m5:assumptions", ASSUMPTIONS, 12, bullet="•", after=2)
        if c.y <= 7.0 or size == 11:
            break
        for sh in (head, lst):
            sh._element.getparent().remove(sh._element)
    return size, c.y


def place_power(sl):
    """Закон мощности на слайде модели: подпись уже (3,3 дюйма), формула левее, правый край на 8,55 дюйма."""
    lead = next((sh for sh in sl.shapes if sh.name == "TextBox 8"), None)
    pic = next((sh for sh in sl.shapes if sh.name == "eq_power"), None)
    if lead is not None:
        lead.left, lead.top, lead.width = Inches(0.6), Inches(5.98), Inches(3.3)
        fitted(lead)
    if pic is not None:
        k = pic.height/pic.width
        pic.left, pic.top, pic.width = Inches(3.95), Inches(5.93), Inches(4.6)
        pic.height = int(pic.width*k)


def restore_power(sl, backup):
    """Вернуть на слайд модели подпись и формулу закона мощности из копии презентации до их переноса."""
    src = by_name(Presentation(backup), MODEL)
    tree = sl.shapes._spTree
    for name in ("TextBox 8", "eq_power"):
        if any(sh.name == name for sh in sl.shapes):
            continue
        sh = next(x for x in src.shapes if x.name == name)
        if sh.shape_type == 13:
            pic = sl.shapes.add_picture(io.BytesIO(sh.image.blob), sh.left, sh.top, sh.width, sh.height)
            pic.name = name
        else:
            el = deepcopy(sh._element)
            ids = [int(e.get("id")) for e in tree.iter() if e.tag.endswith("}cNvPr")]
            el.nvSpPr.cNvPr.set("id", str(max(ids) + 1))
            tree.insert_element_before(el, "p:extLst")
    place_power(sl)


def Emu_in(v):
    return v/914400


def tempa_slide(sl):
    """Третья редакция (16.10.2026, указания автора): рисунок разбиения возвращён, под ним — сокращённые допущения
    расчётов по программе ТЕМПА-СК (включая трение); справа критерий возникновения колебаний формулой и компактная
    таблица режимов."""
    sl.shapes.title.text_frame.text = TITLE
    # ---- слева: разбиение на контрольные объёмы и допущения расчётов (Баисов, 2022, разд. 4.1–4.2; ВКР, пп. 1.x, 3.1)
    c = Column(sl, 0.45, 6.25, 1.28)
    pic = sl.shapes.add_picture(str(FRAG), 0, 0, height=Inches(3.15))
    pic.left = Inches(0.45 + 6.25/2) - pic.width//2
    c.picture("tm:fig", pic, gap=0)
    c.text("tm:caption", "Рисунок 4 – Контрольные объёмы в программе ТЕМПА-СК: жёлтые – для массы и энергии, "
           "зелёные – для импульса, голубые – каналы связи, белые – слои с граничными условиями", 11, gap=0.04,
           align=PP_ALIGN.CENTER, after=0)
    c.text("tm:method-head", "{b:Допущения расчётов}", 13, gap=0.1)
    c.text("tm:method", [
        "свойства воды зависят от давления и температуры",
        "нет диффузии массы, импульса и энергии вдоль канала",
        "тепловой поток задан непосредственно теплоносителю",
        "трение — Г. К. Филоненко с поправкой П. Л. Кириллова",
        "поправки камер +1 и −1 к местным сопротивлениям",
        "61 объём, метод FLIC, схема с разностями против потока",
    ], 11.5, bullet="•", after=2)
    left = c.y
    # ---- справа: возникновение колебаний и режимы
    c = Column(sl, 6.95, 5.9, 1.28)
    c.text("tm:onset-head", "{b:Возникновение колебаний} — первый локальный максимум {i:N}{sub:TPC}({i:t}):", 13)
    c.formula("tm:onset", "eq6_onset", 14, gap=0.06, indent=0.6)
    c.text("tm:onset-note", "{i:t}{sub:on} — первый такой момент после быстрого увеличения мощности, результат "
           "расчёта — {i:N}{sub:TPC}({i:t}{sub:on})", 11.5, gap=0.04)
    c.text("tm:table-caption", "Таблица 1 – Режимы и результаты расчётов по программе ТЕМПА-СК", 11, gap=0.1, after=0)
    rows = [["{i:K}{sub:out}", "{i:N}{sub:SPC}", "{i:T}{sub:in}, °C", "Δ{i:p}, кПа", "{i:Q̇}{sub:1}, кВт",
             "{i:N}{sub:TPC}({i:t}{sub:on})"]] + [list(r) for r in REGIMES]
    tb = table(sl, c.x + 0.05, c.y + 0.03, 5.3, rows, [0.65, 0.7, 0.85, 0.9, 0.95, 1.25], size=10, row_h=0.22)
    tb.name = "tm:table"
    c.y = Emu_in(tb.top) + 0.22*len(rows)
    c.text("tm:kout2", "При {i:K}{sub:out} = 2 расчёты прерваны при 800 °C на выходе, колебаний нет", 10, gap=0.1)
    return left, c.y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE.parent/"Prezentatsiya_VKR.pptx"))
    ap.add_argument("--out")
    ap.add_argument("--restore-from", help="копия презентации с законом мощности на слайде модели")
    args = ap.parse_args()

    prs = Presentation(args.src)
    model = by_name(prs, MODEL)
    sl = by_name(prs, TEMPA)
    if sl is None:
        print("слайд модели: обозначения {} пт, низ допущений {:.2f}".format(*model_slide(model)))
        sl = new_like(prs, model, TEMPA)
        move_after(prs, sl, model)
    else:
        clear(sl)
    if args.restore_from:
        restore_power(model, args.restore_from)
    print("слайд ТЕМПА-СК: низ колонок", ", ".join(f"{v:.2f}" for v in tempa_slide(sl)))
    for i, s in enumerate(prs.slides, 1):   # имена частей по порядку (см. build_deck.py)
        s.part.partname = PackURI(f"/ppt/slides/slide{i}.xml")
    out = Path(args.out or args.src)
    prs.save(out)
    print(f"{out.name}: слайд ТЕМПА-СК — {list(prs.slides).index(sl) + 1}")


if __name__ == "__main__":
    main()
