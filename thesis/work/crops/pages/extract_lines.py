import sys, pymupdf
pdf, pno = sys.argv[1], int(sys.argv[2])
x0,y0,x1,y1 = map(float, sys.argv[3:7])
doc = pymupdf.open(pdf); page = doc[pno-1]
clip = pymupdf.Rect(x0,y0,x1,y1)
for d in page.get_drawings():
    if not d["rect"].intersects(clip): continue
    pts=[]
    for it in d["items"]:
        if it[0]=="l":
            pts.append((round(it[1].x,2),round(it[1].y,2))); pts.append((round(it[2].x,2),round(it[2].y,2)))
        elif it[0]=="c":
            pts.append((round(it[1].x,2),round(it[1].y,2))); pts.append((round(it[4].x,2),round(it[4].y,2)))
        elif it[0]=="re":
            r=it[1]; pts.append(("re",round(r.x0,2),round(r.y0,2),round(r.x1,2),round(r.y1,2)))
    print(d.get("color"), d.get("width"), len(d["items"]), pts[:40])
