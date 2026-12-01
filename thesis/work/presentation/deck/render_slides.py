"""Миниатюры отдельных слайдов через Quick Look (копия презентации с одним слайдом -> qlmanage -t). Quick Look рисует
Times вместо Montserrat и не показывает индексы — только для проверки раскладки; помещение текста — check_fit.py.

Запуск:  uv run --no-project --with python-pptx python render_slides.py файл.pptx каталог номер [номер ...]
"""
import subprocess
import sys
from pathlib import Path

from pptx import Presentation

src, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)
for idx in map(int, sys.argv[3:]):
    prs = Presentation(src)
    lst = prs.slides._sldIdLst
    for k, sld in enumerate(list(lst), 1):
        if k != idx:
            prs.part.drop_rel(sld.rId)
            lst.remove(sld)
    f = out/f"slide{idx}.pptx"
    prs.save(f)
    try:
        subprocess.run(["qlmanage", "-t", "-s", "2000", "-o", str(out), str(f)], capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        subprocess.run(["pkill", "-f", "[q]lmanage"])
    print(idx, (out/f"slide{idx}.pptx.png").exists())
