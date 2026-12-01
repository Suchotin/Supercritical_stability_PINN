"""Usage: page_layout.py <pdf> <page(1-based)>
Prints page size, raster image bboxes, clustered vector-drawing bboxes and text blocks
(with coordinates in PDF points, origin top-left) to help locate figure regions."""
import sys, pymupdf
pdf, pno = sys.argv[1], int(sys.argv[2])
doc = pymupdf.open(pdf); page = doc[pno-1]
print(f"page {pno}/{doc.page_count} size={page.rect.width:.0f}x{page.rect.height:.0f} rotation={page.rotation}")
for im in page.get_image_info():
    b = im["bbox"]; print(f"IMAGE bbox=({b[0]:.0f},{b[1]:.0f},{b[2]:.0f},{b[3]:.0f}) {im.get('width')}x{im.get('height')}px")
dr = page.get_drawings()
if dr:
    rects = [d["rect"] for d in dr if d["rect"].width < page.rect.width*0.98 or d["rect"].height < page.rect.height*0.98]
    clusters = []
    for r in rects:
        r = pymupdf.Rect(r)
        for c in clusters:
            if c.intersects(r + (-6,-6,6,6)):
                c |= r; break
        else:
            clusters.append(pymupdf.Rect(r))
    merged = True
    while merged:
        merged = False
        for i in range(len(clusters)):
            for j in range(i+1, len(clusters)):
                if clusters[i].intersects(clusters[j] + (-6,-6,6,6)):
                    clusters[i] |= clusters[j]; del clusters[j]; merged = True; break
            if merged: break
    for c in clusters:
        if c.width*c.height > 2000:
            print(f"DRAWING cluster=({c.x0:.0f},{c.y0:.0f},{c.x1:.0f},{c.y1:.0f})")
for b in page.get_text("blocks"):
    t = b[4].strip().replace("\n", " ")
    print(f"TEXT ({b[0]:.0f},{b[1]:.0f},{b[2]:.0f},{b[3]:.0f}) {t[:110]}")
