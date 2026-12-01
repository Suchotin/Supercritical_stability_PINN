import sys, pymupdf
pdf, pno, y0, y1 = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
x0 = float(sys.argv[5]) if len(sys.argv) > 5 else -1
x1 = float(sys.argv[6]) if len(sys.argv) > 6 else 1e9
doc = pymupdf.open(pdf); page = doc[pno-1]
rs = []
for d in page.get_drawings():
    r = d["rect"]
    if r.y0 >= y0 and r.y1 <= y1 and r.x0 >= x0 and r.x1 <= x1:
        rs.append(r)
for im in page.get_image_info():
    r = pymupdf.Rect(im["bbox"])
    if r.y0 >= y0 and r.y1 <= y1 and r.x0 >= x0 and r.x1 <= x1:
        rs.append(r)
# text spans too
for b in page.get_text("dict")["blocks"]:
    for l in b.get("lines", []):
        for s in l["spans"]:
            r = pymupdf.Rect(s["bbox"])
            if r.y0 >= y0 and r.y1 <= y1 and r.x0 >= x0 and r.x1 <= x1:
                rs.append(r)
if rs:
    print("n=%d extent=(%.1f,%.1f,%.1f,%.1f)" % (len(rs), min(r.x0 for r in rs), min(r.y0 for r in rs), max(r.x1 for r in rs), max(r.y1 for r in rs)))
else:
    print("none")
