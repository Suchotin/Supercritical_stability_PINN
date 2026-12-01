"""Usage: render_crop.py <pdf> <page(1-based)> <x0> <y0> <x1> <y1> <out.png> [dpi=150]
Renders the given rectangle (PDF points, origin top-left) to PNG for visual checking.
Use x0=y0=0 and x1=y1=0 to render the whole page."""
import sys, pymupdf
pdf, pno = sys.argv[1], int(sys.argv[2])
x0, y0, x1, y1 = map(float, sys.argv[3:7]); out = sys.argv[7]
dpi = int(sys.argv[8]) if len(sys.argv) > 8 else 150
doc = pymupdf.open(pdf); page = doc[pno-1]
clip = None if (x1 == 0 and y1 == 0) else pymupdf.Rect(x0, y0, x1, y1)
pix = page.get_pixmap(dpi=dpi, clip=clip)
pix.save(out); print(out, pix.width, "x", pix.height)
