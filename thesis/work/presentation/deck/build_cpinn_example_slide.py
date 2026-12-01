"""Вариант слайда «Законы сохранения: PINN и cPINN» с функционалом cPINN, расписанным для средней подобласти, — для
сравнения со слайдом 8 (указания автора 15.10.2026: отдельным слайдом; заголовок тот же; компактно, как слайд 8;
правая часть с увеличенной границей не нужна; «стык» → «граница»; на рисунке без слова «скачок»).

Содержание — по статье Jagtap, Kharazmi, Karniadakis (2020), с. 4–7, перечитанной 15.10.2026: функционал задаётся для
каждой подобласти (формула (3)); точки на общей границе назначаются обеим соседним подобластям (алгоритм 1, шаг 3), для
каждой точки на границе Ω_p сосед p⁺ лежит по другую сторону этой точки; {{u}} = (u_p + u_p⁺)/2, поэтому
MSE_u_avg = (u_p − u_p⁺)²/4 (замечание 2); каждая сеть минимизирует свой L(Θ_p) (формула (5), ADAM).

Слайд вставляется сразу после слайда «Законы сохранения: PINN и cPINN» (слайд 8, не изменяется) и опознаётся по имени
заголовка «deck:cpinn_example» (текст заголовка совпадает со слайдом 8). Рисунок и формула — assets/
(tex_assets.py: fig_pinn_cpinn_v2, eq_cpinn_ex2, eq8_law, eq8_pinn).

Запуск из каталога deck/ (презентация закрыта в PowerPoint):
    uv run --no-project --with python-pptx python build_cpinn_example_slide.py [--src файл] [--out файл]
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
from build_conservation_slides import clear, find, named, new_like  # noqa: E402
from build_deck import caption, formula, move_after, picture, text  # noqa: E402

TITLE = "Законы сохранения: PINN и cPINN"
MARK = "deck:cpinn_example"


def bottom(sh):
    return Emu(sh.top + sh.height).inches


def build(sl):
    sl.shapes.title.text_frame.text = TITLE
    # закон сохранения — как на слайде 8
    named(text(sl, 0.6, 1.2, 3.3, 0.4, "Закон сохранения величины {i:u}:", size=14), "cpx:law-text")
    named(formula(sl, "eq8_law", 3.85, 1.12, pt=14), "cpx:law")
    named(text(sl, 7.4, 1.1, 3.5, 0.6, "{i:f}({i:u}) — поток, {i:q} — источник; для энергии {i:u} = ρ{i:h}, "
               "{i:f} = ρ{i:hw}, {i:q} = {i:q}{isub:v}", size=12), "cpx:law-note")
    # слева — рисунок
    fig = named(picture(sl, "fig_pinn_cpinn_v2", 0.4, 1.85, w=6.0), "cpx:fig")
    named(caption(sl, 0.35, bottom(fig) + 0.03, 6.1, "Рисунок 9 – Точки, в которых вычисляются слагаемые "
                  "функционала: а – PINN (M. Raissi и др., 2019); б – cPINN (A. Jagtap и др., 2020)", h=0.45),
          "cpx:caption")
    # справа — PINN и функционал cPINN для Ω_2
    x, w = 6.8, 6.05
    named(text(sl, x, 1.85, w, 0.55, "{bB:1. PINN} — одна сеть на всю область, невязка в точках коллокации:",
               size=13), "cpx:pinn-head")
    f = named(formula(sl, "eq8_pinn", x + 0.1, 2.42, pt=12.5), "cpx:pinn")
    note = named(text(sl, x, bottom(f) + 0.04, w, 0.3, "малость {i:R} в точках не гарантирует выполнения баланса "
                      "между ними", size=12), "cpx:pinn-note")
    y = Emu(note.top).inches + 0.58
    named(text(sl, x, y, w, 0.55, "{bB:2. cPINN} — в каждой подобласти своя сеть {i:u}{isub:p}; функционал средней "
               "Ω{sub:2} с соседями Ω{sub:1} и Ω{sub:3}:", size=13), "cpx:cpinn-head")
    f = named(formula(sl, "eq_cpinn_ex2", x + 0.1, y + 0.58, pt=11), "cpx:loss")
    named(text(sl, x, bottom(f) + 0.04, w, 1.0, [
        "(1) начальное условие на [{i:z}{sub:1}, {i:z}{sub:2}]; (2) уравнение внутри Ω{sub:2}; (3) MSE{sub:flux}: "
        "потоки через границы по двум сетям равны; (4) MSE{sub:u avg}: разность решений на границах (в статье — "
        "через среднее {{u}})",
        "Каждая сеть минимизирует свой {i:L}(Θ{isub:p}) (подсети обучаются параллельно); одним оптимизатором — "
        "сумма Σ{isub:p} {i:L}(Θ{isub:p})",
    ], size=11, after=3), "cpx:legend")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE.parent/"Prezentatsiya_VKR.pptx"))
    ap.add_argument("--out")
    args = ap.parse_args()

    prs = Presentation(args.src)
    sl = next((s for s in prs.slides if s.shapes.title is not None and s.shapes.title.name == MARK), None)
    if sl is None:
        anchor = find(prs, TITLE)   # слайд 8 (первый с таким заголовком)
        assert anchor is not None, f"нет слайда «{TITLE}»"
        sl = new_like(prs, anchor, MARK)
        move_after(prs, sl, anchor)
    else:
        clear(sl)
    build(sl)
    for i, s in enumerate(prs.slides, 1):   # имена частей по порядку (см. build_deck.py)
        s.part.partname = PackURI(f"/ppt/slides/slide{i}.xml")
    out = Path(args.out or args.src)
    prs.save(out)
    print(f"{out.name}: слайд {list(prs.slides).index(sl) + 1} (вариант «{TITLE}») собран")


if __name__ == "__main__":
    main()
