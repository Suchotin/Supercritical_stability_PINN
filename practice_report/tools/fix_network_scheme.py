"""Исправленная копия рисунка «Нейросетевое решение на k-м временном окне» (слайд 11 презентации, image46.png):
блок «Функционал обучения» — невязки балансов и оценки погрешности вместо начальных и граничных условий и «невязок
PDE». Шрифт рисунка — PT Serif. Заголовок «Скрытые слои» по указанию автора (25.10.2026) не меняется.

Запуск из practice_report/ (25.10.2026):
    python3 tools/fix_network_scheme.py figures/network_scheme_pres.png figures/network_scheme_v2.png
Координаты блоков — в пикселях исходного рисунка 5724×2795."""
import sys
from PIL import Image, ImageFont, ImageDraw
import numpy as np
FONT = '/System/Library/Fonts/Supplemental/PTSerif.ttc'
src_path, out_path = sys.argv[1], sys.argv[2]
im = Image.open(src_path).convert('RGB')
src = im.copy()
d = ImageDraw.Draw(im)
WHITE = (255, 255, 255); BLACK = (0, 0, 0)


def text_center(text, cx, top, font):
    l, t, r, b = d.textbbox((0, 0), text, font=font)
    tmp = Image.new('L', (r - l + 40, b - t + 40), 0)
    ImageDraw.Draw(tmp).text((20 - l, 20 - t), text, font=font, fill=255)
    a = np.asarray(tmp); ys, xs = np.where(a > 100)
    iw = xs.max() - xs.min() + 1
    d.text((cx - iw / 2 - (xs.min() - 20) - l, top - (ys.min() - 20) - t), text, font=font, fill=BLACK)
    return ys.max() - ys.min() + 1


# блок «Функционал обучения»: два прямоугольника того же оформления
d.rectangle((4395, 879, 5344, 1883), fill=WHITE)
x0, x1 = 4443, 5296
top_part = src.crop((x0 - 2, 924, x1 + 3, 956))
mid_row = src.crop((x0 - 2, 956, x1 + 3, 957))
bot_part = src.crop((x0 - 2, 1150, x1 + 3, 1186))


def box(y_top, y_bot):
    im.paste(top_part, (x0 - 2, y_top - 2))
    for y in range(y_top - 2 + top_part.size[1], y_bot + 3 - bot_part.size[1]):
        im.paste(mid_row, (x0 - 2, y))
    im.paste(bot_part, (x0 - 2, y_bot + 3 - bot_part.size[1]))


A, B = (926, 1366), (1396, 1836)
box(*A); box(*B)
title_font = ImageFont.truetype(FONT, 76, index=0)
cx = (x0 + x1) / 2
mathR = src.crop((4600, 1612, 5132, 1712))   # R_{m,j}, R_{E,j}, R_p (чернила 1620–1705)
mathE = src.crop((4680, 1736, 5052, 1806))   # e_h, e_I, e_G (чернила 1743–1800)


def fill_box(rng, title, math, ink_off, ink_h, title_h=54, gap=53):
    y0, y1 = rng
    t = int(y0 + (y1 - y0 - (title_h + gap + ink_h)) / 2)
    text_center(title, cx, t, title_font)
    im.paste(math, (int(round(cx - math.size[0] / 2)), t + title_h + gap - ink_off))


fill_box(A, 'Невязки балансов', mathR, 1620 - 1612, 1705 - 1620 + 1)
fill_box(B, 'Оценки погрешности', mathE, 1743 - 1736, 1800 - 1743 + 1)
im.save(out_path, dpi=(600, 600))
