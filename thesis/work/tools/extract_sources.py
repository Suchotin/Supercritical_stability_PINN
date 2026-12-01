import pymupdf, re, os, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
src = str(ROOT / "sources")
out = str(ROOT / "work/src_text")
caps = {}
for fn in sorted(os.listdir(src)):
    if not fn.endswith(".pdf"): continue
    code = fn.split("_")[0]
    doc = pymupdf.open(os.path.join(src, fn))
    lines = []
    caplist = []
    for i, page in enumerate(doc):
        t = page.get_text("text")
        lines.append(f"\n=== PAGE {i+1} ===\n{t}")
        for b in page.get_text("blocks"):
            x0,y0,x1,y1,txt = b[0],b[1],b[2],b[3],b[4]
            s = txt.strip().replace("\n"," ")
            if re.match(r"^(Fig\.|Figure|FIG\.|Рис\.|Рисунок|Table|Таблица)\s*\d", s):
                caplist.append({"page": i+1, "bbox": [round(x0),round(y0),round(x1),round(y1)], "text": s[:220]})
    with open(os.path.join(out, code + ".txt"), "w") as f:
        f.write("".join(lines))
    caps[code] = {"file": fn, "pages": len(doc), "size": [round(doc[0].rect.width), round(doc[0].rect.height)], "captions": caplist}
json.dump(caps, open(os.path.join(out, "captions.json"),"w"), ensure_ascii=False, indent=1)
for k,v in caps.items():
    print(k, v["pages"], "pp,", len(v["captions"]), "captions")
