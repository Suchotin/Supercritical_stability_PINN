"""Переносит заявки work/chapter1/fig_requests/*.json в словарь FIGURES скрипта репозитория."""
import json, glob, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
script = ROOT / "scripts/extract_ch1_source_figures.py"
reqs = []
for f in sorted(glob.glob(str(ROOT / "work/chapter1/fig_requests/*.json"))):
    reqs += json.load(open(f))
ids = [r["id"] for r in reqs]
assert len(ids) == len(set(ids)), "duplicate figure ids"
body = "FIGURES = {\n" + "".join(
    f'    "{r["id"]}": ("{r["file"]}", {int(r["page"])}, ({", ".join(str(round(float(v), 1)) for v in r["bbox"])}),\n'
    f'        "{r["what"].replace(chr(34), chr(39))}"),\n' for r in reqs) + "}\n"
s = script.read_text()
s = re.sub(r"FIGURES = \{.*?\n\}\n", body, s, flags=re.S)
script.write_text(s)
print(len(reqs), "figures:", ", ".join(ids))
