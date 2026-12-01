"""Замена одного изображения в презентации без пересборки остальных частей (25.10.2026).

Заменяется только содержимое ppt/media/<имя> внутри архива pptx; XML слайдов, размеры и положение рисунка не
меняются, поэтому новая картинка должна иметь те же пиксельные размеры. Перед записью проверяется, что презентация не
открыта в PowerPoint (нет файла ~$<имя>), что заменяемое изображение совпадает с ожидаемым (sha1) и на него ссылается
только указанный слайд; копия исходного файла сохраняется рядом с прежними копиями в output/.

Запуск (рисунок 17 на слайде 11 — исправленная схема сети из отчёта по практике):
    python3 tools/replace_pptx_image.py /Users/suchotin/pinn/thesis/work/presentation/Prezentatsiya_VKR.pptx \
        ppt/media/image46.png figures/network_scheme_v2.png --expect-sha1 8efe6f87c7f2 --only-slide slide11.xml
"""
import argparse
import hashlib
import os
import re
import shutil
import sys
import zipfile
from datetime import date
from pathlib import Path

from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("pptx", type=Path)
ap.add_argument("media", help="путь внутри архива, например ppt/media/image46.png")
ap.add_argument("new_image", type=Path)
ap.add_argument("--expect-sha1", required=True, help="начало sha1 заменяемого изображения")
ap.add_argument("--only-slide", required=True, help="единственный слайд, который может ссылаться на изображение")
ap.add_argument("--backup-dir", type=Path, default=None)
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

pptx = args.pptx.resolve()
lock = pptx.with_name("~$" + pptx.name)
if lock.exists() and not args.dry_run:
    sys.exit(f"Презентация, похоже, открыта в PowerPoint ({lock.name}). Закройте её и запустите снова.")

new_bytes = args.new_image.read_bytes()
with zipfile.ZipFile(pptx) as z:
    old_bytes = z.read(args.media)
    if not hashlib.sha1(old_bytes).hexdigest().startswith(args.expect_sha1):
        sys.exit("Изображение в презентации уже не то, что ожидалось (sha1 не совпадает) — замена отменена.")
    target = Path(args.media).name
    users = [n for n in z.namelist() if n.endswith(".rels") and re.search(rf'Target="[^"]*/{re.escape(target)}"',
                                                                           z.read(n).decode("utf-8"))]
    if users != [f"ppt/slides/_rels/{args.only_slide}.rels"]:
        sys.exit(f"На изображение ссылаются: {users} — ожидался только {args.only_slide}.")
    with Image.open(z.open(args.media)) as a, Image.open(args.new_image) as b:
        if a.size != b.size:
            sys.exit(f"Размеры различаются: {a.size} и {b.size}.")
    infos = z.infolist()
    data = {i.filename: (new_bytes if i.filename == args.media else z.read(i.filename)) for i in infos}

print(f"{pptx.name}: {args.media} ({len(old_bytes)} байт) -> {args.new_image.name} ({len(new_bytes)} байт)")
if args.dry_run:
    sys.exit(0)

backup_dir = args.backup_dir or pptx.parent / "output"
backup = backup_dir / f"{pptx.stem}_before_network_scheme_fix_{date.today().isoformat()}.pptx"
shutil.copy2(pptx, backup)
tmp = pptx.with_name(pptx.stem + ".tmp_replace.pptx")
with zipfile.ZipFile(tmp, "w") as out:
    for i in infos:
        zi = zipfile.ZipInfo(i.filename, date_time=i.date_time)
        zi.compress_type = i.compress_type
        zi.external_attr = i.external_attr
        out.writestr(zi, data[i.filename])
with zipfile.ZipFile(tmp) as z:
    assert z.testzip() is None
    assert z.read(args.media) == new_bytes
os.replace(tmp, pptx)
print(f"Готово. Копия до замены: {backup}")
