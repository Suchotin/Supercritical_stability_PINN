"""Переработанные копии слайдов «Численное решение модели» и «PINN: невязки балансов энергии» для сравнения с
оригиналами (указания автора 15.10.2026):

1) «Численное решение модели» — дополнен недостающими формулами (значения на гранях по схеме с разностями против
   потока, q_v, ρ_j = ρ(h_j), I = Δz·ΣG_j и Δp_ch, массовые расходы объёмов в нормальной форме) и объяснением выбора
   схемы: перенос энтальпии только потоком, общий поток через грань (сохранение массы и энергии канала), первый
   порядок, как в программе ТЕМПА-СК (Баисов, 2022, разд. 4.2) и коде RELAP5 (ВКР, п. 1.2), выбор 128 объёмов по
   сходимости;
2) «PINN: невязки…» — только объяснение и рисунок того, как по построенной численной модели строятся невязки для
   обучения сети по всем трём уравнениям, с формулами вычисления (ВКР, п. 4.3, в размерном виде, как балансы на
   слайде численного решения). МНК-реконструкцию и знак потока на грани не упоминать (указание автора).

Копии вставляются сразу после оригиналов (они не изменяются) и опознаются по именам заголовков «deck:solver_v2» и
«deck:residuals_v2»; повторный запуск пересобирает их. Рисунок контрольных объёмов и формула трения копируются с
исходного слайда, остальные формулы и рисунок невязок — assets/ (tex_assets.py: eq10_*, eq11_*, fig_residuals).

Запуск из каталога deck/ (презентация закрыта в PowerPoint):
    uv run --no-project --with python-pptx --with pillow python build_residual_slides.py [--only solver|residuals]
        [--grid-only] [--src файл] [--out файл]
"""
import argparse
import io
import sys
from pathlib import Path

from pptx import Presentation
from pptx.opc.packuri import PackURI
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
from build_conservation_slides import clear, named, new_like  # noqa: E402
from build_deck import formula, move_after, remove_slide, text  # noqa: E402
from check_fit import frame_height  # noqa: E402

SOLVER, SOLVER_V2 = "deck:solver", "deck:solver_v2"
RESID, RESID_V2 = "deck:lsfvp", "deck:residuals_v2"
TITLE_SOLVER = "Численное решение модели"
TITLE_RESID = "PINN: невязки и функционал обучения"
OLD_RESID = "deck:lsfvp"   # прежний слайд о невязках энергии — автору не нужен (16.10.2026)
GRID = HERE/"assets"/"fig_grid_v2.png"   # рисунок контрольных объёмов в палитре рисунка невязок (tex_assets.py)
GRID_W, LEFT_CENTER = 6.1, 3.9           # ширина рисунка и центр левой колонки, дюймы


def by_name(prs, name):
    return next((s for s in prs.slides if s.shapes.title is not None and s.shapes.title.name == name), None)


def bottom(sh):
    return Emu(sh.top + sh.height).inches


def fitted(tb):
    """Высота надписи — по тексту (метрики Montserrat, как в check_fit.py) плюс внутренние поля 0,05 + 0,05 дюйма."""
    tf = tb.text_frame
    w = (tb.width - (tf.margin_left or 91440) - (tf.margin_right or 91440))/12700
    tb.height = Inches(frame_height(tf, w) + 0.1)
    return tb


class Column:
    """Элементы колонки ставятся друг под другом с заданными зазорами по фактической высоте."""

    def __init__(self, sl, x, w, y):
        self.sl, self.x, self.w, self.y = sl, x, w, y

    def text(self, name, paras, size, gap=0.0, **kw):
        tb = fitted(named(text(self.sl, self.x, self.y + gap, self.w, 1.0, paras, size=size, **kw), name))
        self.y = bottom(tb)
        return tb

    def formula(self, name, asset, pt, gap=0.04, indent=0.15):
        f = named(formula(self.sl, asset, self.x + indent, self.y + gap, pt=pt), name)
        self.y = bottom(f)
        return f

    def picture(self, name, pic, gap=0.04):
        pic.top = Inches(self.y + gap)
        pic.name = name
        self.y = bottom(pic)
        return pic


def blob(src, *names):
    return next(sh for sh in src.shapes if sh.name in names).image.blob


def solver_v2(sl, friction):
    """Вторая компоновка (15.10.2026, вечер, по замечанию автора «слишком много текста, допущения списком нравились
    больше»): как исходный слайд — справа список допущений, трение, нормальная форма, метод интегрирования; слева
    рисунок, балансы, схема на гранях с двумя короткими пояснениями, уравнение импульса. Формулы — те же."""
    sl.shapes.title.text_frame.text = TITLE_SOLVER
    # ---- слева: разбиение на контрольные объёмы, балансы, значения на гранях, уравнение импульса
    c = Column(sl, 0.55, 6.7, 1.28)
    pic = sl.shapes.add_picture(str(GRID), 0, 0, width=Inches(GRID_W))
    pic.left = Inches(LEFT_CENTER) - pic.width//2
    c.picture("sv2:grid", pic, gap=0)
    c.text("sv2:caption", "Рисунок 10 – Контрольные объёмы канала и потоки через грани", 11, gap=0.02,
           align=PP_ALIGN.CENTER, after=0)
    c.text("sv2:fv-head", "{b:Балансы массы и энергии} объёма {i:j} = 1…{i:N}:", 13, gap=0.06)
    c.formula("sv2:fv", "eq10_fv", 12.5)
    c.text("sv2:scheme-head", "{b:Схема с разностями против потока}, как в ТЕМПА-СК:", 13, gap=0.08)
    c.formula("sv2:faces", "eq10_faces", 12.5)
    c.text("sv2:scheme", [
        "энтальпию переносит только поток → значение из объёма выше по потоку",
        "поток через грань общий для двух объёмов → масса и энергия сохраняются",
    ], 11, gap=0.04, bullet="•", after=2)
    c.text("sv2:mom-head", "{b:Уравнение импульса}, проинтегрированное по длине канала:", 13, gap=0.08)
    c.formula("sv2:mom", "eq10_mom", 12)
    c.text("sv2:mom-legend", "Δ{i:p}{sub:нив}, Δ{i:p}{sub:тр}, Δ{i:p}{sub:м}, Δ{i:p}{sub:уск} — нивелирная "
           "составляющая, потери на трение и местных сопротивлениях, ускорение потока", 11, gap=0.02)
    left = c.y
    # ---- справа: допущения списком, трение, нормальная форма и метод интегрирования
    c = Column(sl, 7.6, 5.2, 1.28)
    c.text("sv2:assumptions-head", "{b:Допущения}", 14)
    c.text("sv2:assumptions", [
        "величины осреднены по сечению канала",
        "свойства воды зависят только от энтальпии (25 МПа)",
        "нет работы сил давления, диссипации и теплопроводности вдоль канала",
        "равномерный нагрев, без тепловой инерции стенки",
        "интегральное уравнение импульса",
    ], 12, bullet="•", after=2)
    c.text("sv2:friction-head", "{b:Трение} — Г. К. Филоненко с поправкой П. Л. Кириллова:", 13, gap=0.12)
    c.picture("sv2:friction", sl.shapes.add_picture(io.BytesIO(friction), Inches(c.x + 0.3), 0,
                                                    width=Inches(2.65)), gap=0.06)
    c.text("sv2:ode-head", "{b:При прямом течении} — {i:N} + 1 ОДУ:", 13, gap=0.12)
    c.formula("sv2:ode", "eq10_ode", 12)
    c.text("sv2:radau", "жёсткая система — неявный метод Рунге–Кутты (Радо IIA, 5-й порядок), относительный допуск "
           "10{sup:−10}", 11, gap=0.04)
    return left, c.y


def replace_grid(sl):
    """Только заменить рисунок контрольных объёмов на копии слайда решения (прочие фигуры, в том числе правки автора,
    не изменяются): ширина GRID_W по центру левой колонки, высота — по пропорциям рисунка; фигуры левой колонки ниже
    рисунка сдвигаются на разность высот."""
    pic = next(sh for sh in sl.shapes if sh.name == "sv2:grid")
    old_bottom = pic.top + pic.height
    old = pic._element.blipFill.blip.rEmbed
    part, rid = sl.part.get_or_add_image_part(str(GRID))
    pic._element.blipFill.blip.rEmbed = rid
    if old != rid:
        sl.part.drop_rel(old)
    px_w, px_h = part.image.size
    new_h = int(Inches(GRID_W)*px_h/px_w)
    delta = new_h - pic.height
    pic.width, pic.height = Inches(GRID_W), new_h
    pic.left = Inches(LEFT_CENTER) - pic.width//2
    for sh in sl.shapes:
        if sh._element is not pic._element and sh.top >= old_bottom - Inches(0.02) and sh.left < Inches(7.3):
            sh.top = sh.top + delta
    print(f"рисунок {GRID.name}: {GRID_W:.2f} x {Emu(new_h).inches:.2f} дюйма, левая колонка ниже сдвинута на "
          f"{Emu(delta).inches:+.2f}")


def residuals_v2(sl):
    """Вторая редакция (16.10.2026, указания автора): меньше текста; рисунок — общий поток через грань (по рисунку
    прежнего слайда, без белых подложек) и моменты окна; формулы — невязки балансов, невязки нормальной формы и
    согласования расходов (прил. В ВКР), слагаемое L_r и функционал обучения (п. 4.3)."""
    sl.shapes.title.text_frame.text = TITLE_RESID
    # ---- слева: рисунок и отличие от численного решения
    c = Column(sl, 0.45, 6.45, 1.28)
    c.picture("rv2:fig", sl.shapes.add_picture(str(HERE/"assets"/"fig_residuals_v2.png"), Inches(0.5), 0,
                                               width=Inches(6.35)), gap=0)
    c.text("rv2:caption", "Рисунок 13 – Невязки по решению сети на {i:k}-м окне: а – поток через общую грань; б – моменты, "
           "в которых вычисляются невязки", 11, gap=0.02, align=PP_ALIGN.CENTER, after=0)
    c.text("rv2:diff", [
        "{bB:Численное решение:} {B:U}({i:t}) — интегрированием d{B:U}/d{i:t} = {B:F}({B:U}, {i:t}), расходы "
        "{i:G}{isub:j} — по энтальпиям",
        "{bB:PINN:} сеть даёт {i:G}{isub:j}({i:t}) и {i:h}{isub:j}({i:t}) отдельно, производные по {i:t} — "
        "автоматическим дифференцированием, обучение сводит к нулю все невязки справа",
    ], 12, gap=0.12, after=4)
    left = c.y
    # ---- справа: формулы
    c = Column(sl, 7.1, 5.75, 1.28)
    c.text("rv2:res-head", "{b:Невязки балансов} — уравнения численной модели:", 13)
    c.formula("rv2:res", "eq11_res", 12)
    c.text("rv2:nf-head", "{b:Невязки нормальной формы} — как в методе Радо IIA:", 13, gap=0.1)
    c.formula("rv2:nf", "eq13_nf", 12.5)
    c.text("rv2:nf-legend", "{i:G}{isub:j}({B:U}) — расходы, найденные по энтальпиям и {i:I} из баланса массы", 11,
           gap=0.02)
    c.text("rv2:loss-head", "{b:Функционал обучения}", 13, gap=0.1)
    c.formula("rv2:lr", "eq11_lr", 12)
    c.formula("rv2:loss", "eq_loss", 12, gap=0.08)
    c.text("rv2:loss-legend", "{i:e}{isub:h}, {i:e}{isub:I}, {i:e}{isub:G} — среднеквадратические {B:r}{isub:U} и "
           "{i:r}{isub:G}, знаменатели — их допустимые значения. Веса {i:w}{sub:m} = 2, {i:w}{sub:E} = 0,5, "
           "{i:w}{sub:p} = 20", 11, gap=0.02)
    return left, c.y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE.parent/"Prezentatsiya_VKR.pptx"))
    ap.add_argument("--out")
    ap.add_argument("--only", default="solver,residuals", help="какие копии пересобрать: solver, residuals")
    ap.add_argument("--grid-only", action="store_true", help="только заменить рисунок на копии слайда решения")
    ap.add_argument("--drop-old", action="store_true", help="удалить прежний слайд о невязках (deck:lsfvp)")
    args = ap.parse_args()
    only = set(args.only.split(","))
    if args.grid_only:
        only = set()

    prs = Presentation(args.src)
    for key, orig in ((SOLVER_V2, SOLVER), (RESID_V2, RESID)):
        if key.split(":")[1].split("_")[0] not in only:
            continue
        sl, ref = by_name(prs, key), by_name(prs, orig)
        if sl is None:                              # копия создаётся после исходного слайда
            assert ref is not None, f"нет исходного слайда {orig}"
            sl = new_like(prs, ref, key)
            move_after(prs, sl, ref)
            friction = blob(ref, "eq_friction") if key == SOLVER_V2 else None
        else:                                       # исходный слайд мог быть удалён автором
            friction = blob(ref or sl, "eq_friction", "sv2:friction") if key == SOLVER_V2 else None
            clear(sl)
        build = (lambda x: solver_v2(x, friction)) if key == SOLVER_V2 else residuals_v2
        print(key, "низ колонок:", ", ".join(f"{v:.2f}" for v in build(sl)))
    if args.grid_only:
        replace_grid(by_name(prs, SOLVER_V2))
    if args.drop_old and by_name(prs, OLD_RESID) is not None:
        remove_slide(prs, by_name(prs, OLD_RESID))
        print("прежний слайд о невязках удалён")
    for i, s in enumerate(prs.slides, 1):   # имена частей по порядку (см. build_deck.py)
        s.part.partname = PackURI(f"/ppt/slides/slide{i}.xml")
    out = Path(args.out or args.src)
    prs.save(out)
    order = [s.shapes.title.name if s.shapes.title is not None else "—" for s in prs.slides]
    print(f"{out.name}: слайды {order.index(SOLVER_V2) + 1} и {order.index(RESID_V2) + 1}")


if __name__ == "__main__":
    main()
