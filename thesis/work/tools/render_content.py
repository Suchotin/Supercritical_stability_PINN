"""render_content.py <pdf> <page> <out.png> [dpi] — рендер по объединению рамок содержимого страницы."""
import sys, pymupdf
doc = pymupdf.open(sys.argv[1]); page = doc[int(sys.argv[2]) - 1]
r = pymupdf.Rect()
for d in page.get_drawings():
    r |= d["rect"]
for b in page.get_text("blocks"):
    r |= pymupdf.Rect(b[:4])
r = (r + (-6, -6, 6, 6)) & page.rect
pix = page.get_pixmap(dpi=int(sys.argv[4]) if len(sys.argv) > 4 else 120, clip=r)
pix.save(sys.argv[3]); print(sys.argv[3], pix.width, "x", pix.height, "rect", [round(v) for v in r])
