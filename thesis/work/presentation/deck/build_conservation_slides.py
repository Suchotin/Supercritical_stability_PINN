"""Два слайда о законах сохранения в PINN (вторая редакция 15.10.2026 по указаниям автора: «разделить на два слайда,
всё по порядку, точно и научно», подписи на рисунках без подложек, источник — q, без примера с диффузией):

1) «Законы сохранения: PINN и cPINN» — закон ∂u/∂t + ∂f(u)/∂z = q; невязка PINN в точках коллокации (Raissi и др.,
   2019); cPINN: подобласти со своими сетями и функционал подобласти с условиями на общих границах — формула (3)
   Jagtap и др. (2020) с расшифровкой всех слагаемых и индексов; рисунок fig_pinn_cpinn.
2) «Законы сохранения: LSFVP-PINN» — по шагам формул Zhang и др. (2026): баланс локального объёма (19), многочлен МНК
   на грани по схеме типа B (22)–(25), значение и производная на грани и поток, невязка и функционал (29), ограничение
   консервативности (оговорка авторов, с. 4); рисунок автора (одномерный: локальные объёмы с собственными гранями).

По просьбе автора («запиши как новые слайды») оба слайда вставляются НОВЫМИ сразу после слайда «PINN и законы
сохранения» (обзор трёх подходов), который не изменяется; рисунок автора копируется с него на второй слайд с именем
«keep:lsfvp_figure». Повторный запуск пересобирает уже вставленные слайды по их заголовкам. Формулы и рисунок
PINN/cPINN — assets/ (tex_assets.py).

Запуск из каталога deck/ (презентация закрыта в PowerPoint):
    uv run --no-project --with python-pptx python build_conservation_slides.py [--src файл] [--out файл]
"""
import argparse
import io
import sys
from pathlib import Path

from pptx import Presentation
from pptx.opc.packuri import PackURI
from pptx.util import Emu, Inches

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
from build_deck import caption, formula, move_after, picture, text  # noqa: E402

TITLE_A = "Законы сохранения: PINN и cPINN"
TITLE_B = "Законы сохранения: LSFVP-PINN"
OLD_A = "PINN и законы сохранения"
KEEP = "keep:lsfvp_figure"


def find(prs, *starts):
    return next((s for s in prs.slides if s.shapes.title is not None
                 and s.shapes.title.text_frame.text.startswith(starts)), None)


def clear(sl):
    """Удалить всё, кроме заголовка (сравнение по элементам: обёртки python-pptx при каждом обходе новые)."""
    keep = sl.shapes.title._element
    for sh in [sh for sh in sl.shapes if sh._element is not keep]:
        sh._element.getparent().remove(sh._element)


def named(shape, name):
    shape.name = name
    return shape


def slide_a(sl):
    sl.shapes.title.text_frame.text = TITLE_A
    named(text(sl, 0.6, 1.2, 3.3, 0.4, "Закон сохранения величины {i:u}:", size=14), "cons:law-text")
    named(formula(sl, "eq8_law", 3.85, 1.12, pt=14), "cons:law")
    named(text(sl, 7.4, 1.1, 3.5, 0.6, "{i:f}({i:u}) — поток, {i:q} — источник; для энергии {i:u} = ρ{i:h}, "
               "{i:f} = ρ{i:hw}, {i:q} = {i:q}{isub:v}", size=12), "cons:law-note")
    pic = named(picture(sl, "fig_pinn_cpinn", 0.4, 1.85, w=6.65), "cons:fig")
    cap = named(caption(sl, 0.4, Emu(pic.top + pic.height).inches + 0.04, 6.65, "Рисунок 9 – Точки, в которых "
                        "вычисляются слагаемые функционала: а – PINN (M. Raissi и др., 2019); б – cPINN (A. Jagtap и "
                        "др., 2020)", h=0.45), "cons:caption")
    named(text(sl, 0.55, Emu(cap.top).inches + 0.55, 6.5, 0.9,
               "{bB:Смысл} {bB:MSE}{sub:flux}: поток, уходящий из Ω{isub:p} через границу, равен потоку, приходящему "
               "в соседнюю подобласть Ω{isub:p}{sup:+}, — {b:величина u сохраняется между подобластями}; внутри "
               "Ω{isub:p} невязка остаётся поточечной", size=12), "cons:meaning")
    x, w = 7.3, 5.55
    named(text(sl, x, 1.85, w, 0.55, "{bB:1. PINN} — одна сеть на всю область, невязка в точках коллокации:",
               size=13), "cons:pinn-head")
    f = named(formula(sl, "eq8_pinn", x + 0.1, 2.42, pt=12.5), "cons:pinn")
    note = named(text(sl, x, Emu(f.top + f.height).inches + 0.04, w, 0.3, "малость {i:R} в точках не гарантирует "
                      "выполнения баланса между ними", size=12), "cons:pinn-note")
    y = Emu(note.top).inches + 0.6
    named(text(sl, x, y, w, 0.55, "{bB:2. cPINN} — область разбита на подобласти Ω{isub:p}, {i:p} = 1…{i:N}"
               "{isub:sd}; функционал подобласти Ω{isub:p}:", size=13), "cons:cpinn-head")
    f = named(formula(sl, "eq8_cpinn_L", x + 0.1, y + 0.58, pt=12.5), "cons:cpinn-L")
    f = named(formula(sl, "eq8_cpinn_terms", x + 0.1, Emu(f.top + f.height).inches + 0.08, pt=11.5), "cons:cpinn-terms")
    named(text(sl, x, Emu(f.top + f.height).inches + 0.04, w, 0.9, [
        "MSE{isub:u}{sub:p} — отклонение от начальных и граничных данных в Ω{isub:p}; {i:N}{isub:ℱp} — число "
        "точек невязки в Ω{isub:p}",
        "{i:p}{sup:+} — соседняя подобласть, {i:z}{isub:I} — их общая граница, {i:t}{sup:i} ({i:i} = 1…{i:N}"
        "{isub:Ip}) — точки на ней; {i:n} — нормаль к границе; {i:W}{isub:u}, {i:W}{isub:ℱ}, {i:W}{isub:I} — веса",
    ], size=11, after=2), "cons:cpinn-legend")


def slide_b(sl, blob):
    sl.shapes.title.text_frame.text = TITLE_B
    pic = sl.shapes.add_picture(io.BytesIO(blob), Inches(0.45), Inches(1.2), width=Inches(6.1))
    pic.name = KEEP
    cap = named(caption(sl, 0.4, Emu(pic.top + pic.height).inches + 0.04, 6.2, "Рисунок 10 – Локальные объёмы "
                        "{i:V}{isub:i}, {i:V}{isub:j} с собственными гранями {i:f}{isub:i}, {i:f}{isub:j}; поток на "
                        "каждой грани восстанавливается по своему многочлену МНК {i:p}{isub:f}({i:z}) в окрестности "
                        "радиуса {i:r}{isub:e} (Zhang и др., 2026)", h=0.5), "cons:caption")
    y = Emu(cap.top).inches + 0.6
    named(text(sl, 0.55, y, 6.0, 0.35, "{bB:Ограничение консервативности}", size=13), "cons:limit-head")
    named(text(sl, 0.55, y + 0.35, 6.0, 1.3, "В методе конечных объёмов поток через общую грань входит в балансы "
               "соседних объёмов с противоположными знаками, и внутренние потоки сокращаются. В LSFVP у объёмов "
               "собственные грани, а потоки {i:F}{isub:f}{sub:i} и {i:F}{isub:f}{sub:j} восстанавливаются по разным "
               "окрестностям, поэтому {b:строгое сокращение не обеспечивается}", size=12), "cons:limit")
    x, w = 6.85, 6.0
    named(text(sl, x, 1.2, w, 0.35, "{bB:1.} Баланс локального объёма {i:V}{isub:i} частицы {i:i}:", size=13),
          "cons:s1")
    f = named(formula(sl, "eq9_balance", x + 0.15, 1.55, pt=13), "cons:balance")
    y = Emu(f.top + f.height).inches + 0.08
    named(text(sl, x, y, w, 0.75, "{bB:2.} Значения сети {i:u}{isub:θ,k} в частицах {i:k}, удалённых от грани {i:f} "
               "меньше чем на {i:r}{isub:e} (множество Λ{isub:f}), приближаются многочленом по взвешенному МНК "
               "(схема типа B):", size=13), "cons:s2")
    f = named(formula(sl, "eq9_poly", x + 0.15, y + 0.78, pt=13), "cons:poly")
    f = named(formula(sl, "eq9_ls", x + 0.15, Emu(f.top + f.height).inches + 0.06, pt=13), "cons:ls")
    y = Emu(f.top + f.height).inches + 0.08
    named(text(sl, x, y, w, 0.55, "{bB:3.} Многочлен даёт значение и производную на грани; поток — по значению:",
               size=13), "cons:s3")
    f = named(formula(sl, "eq9_face", x + 0.15, y + 0.52, pt=13), "cons:face")
    y = Emu(f.top + f.height).inches + 0.08
    named(text(sl, x, y, w, 0.35, "{bB:4.} Невязка баланса и функционал обучения:", size=13), "cons:s4")
    f = named(formula(sl, "eq9_res", x + 0.15, y + 0.36, pt=13), "cons:res")
    named(text(sl, x, Emu(f.top + f.height).inches + 0.04, w, 0.8,
               "{i:a}{sub:0}, {i:a}{sub:1}, {i:a}{sub:2} — коэффициенты многочлена; {i:r}{isub:s} — масштаб "
               "координаты; ω{isub:fk} — веса МНК; |{i:V}{isub:i}| — объём, {i:n}{isub:f} — внешняя нормаль, "
               "{i:S}{isub:f} — площадь грани; {i:q}{isub:i} — источник в объёме {i:V}{isub:i}; {i:N}{isub:r} — "
               "число точек невязки", size=11), "cons:legend")


def new_like(prs, ref, title_name):
    """Новый слайд с макетом и положением заголовка как у ref (добавляется в конец; переносится move_after)."""
    sl = prs.slides.add_slide(ref.slide_layout)
    for sh in list(sl.placeholders):
        if sh.placeholder_format.idx != 0:
            sh._element.getparent().remove(sh._element)
    t, tr = sl.shapes.title, ref.shapes.title
    t.left, t.top, t.width, t.height = tr.left, tr.top, tr.width, tr.height
    t.name = title_name
    return sl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE.parent/"Prezentatsiya_VKR.pptx"))
    ap.add_argument("--out")
    args = ap.parse_args()

    prs = Presentation(args.src)
    anchor = find(prs, OLD_A)
    a, b = find(prs, TITLE_A), find(prs, TITLE_B)
    fig = next((sh for sl in (b, anchor) if sl is not None for sh in sl.shapes if sh.name == KEEP), None)
    assert fig is not None, "рисунок автора (keep:lsfvp_figure) не найден"
    blob = fig.image.blob
    if a is None:
        a = new_like(prs, anchor, "deck:conservation_pinn_cpinn")
        move_after(prs, a, anchor)
    else:
        clear(a)
    slide_a(a)
    if b is None:
        b = new_like(prs, a, "deck:conservation_lsfvp")
        move_after(prs, b, a)
    else:
        clear(b)
    slide_b(b, blob)

    for i, s in enumerate(prs.slides, 1):   # имена частей по порядку (см. build_deck.py)
        s.part.partname = PackURI(f"/ppt/slides/slide{i}.xml")
    out = Path(args.out or args.src)
    prs.save(out)
    n = list(prs.slides).index(a) + 1
    print(f"{out.name}: слайды {n} «{TITLE_A}» и {n + 1} «{TITLE_B}» собраны")


if __name__ == "__main__":
    main()
