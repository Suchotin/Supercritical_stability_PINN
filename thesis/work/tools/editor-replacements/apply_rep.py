"""Apply exact replacements: python3 apply_rep.py file.tex reps.py  (reps.py defines REP=[(old,new),...])"""
import sys
from pathlib import Path
p = Path(sys.argv[1]); t = p.read_text()
ns = {}
exec(Path(sys.argv[2]).read_text(), ns)
bad = 0
for a, b in ns["REP"]:
    c = t.count(a)
    if c != 1:
        print(f"!! count={c}: {a[:90]!r}")
        bad += 1
        continue
    t = t.replace(a, b)
if bad:
    sys.exit("not applied")
p.write_text(t)
print("applied", len(ns["REP"]))
