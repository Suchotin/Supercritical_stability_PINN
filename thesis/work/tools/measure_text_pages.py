"""Объём основного текста по главам без рисунков, таблиц и рабочих пояснений.

Собирает копию проекта во временном каталоге с \\worknotesfalse, вырезает окружения
figure и table из parts/chapter*.tex, компилирует и печатает число страниц каждой главы
и параграфов главы N (по оглавлению). Запуск из каталога thesis:
    /Users/suchotin/pinn/.venv/bin/python work/tools/measure_text_pages.py [N]
"""
import re, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
detail = sys.argv[1] if len(sys.argv) > 1 else None
tmp = Path(tempfile.mkdtemp(prefix="vol_"))
for name in ["main.tex", ".latexmkrc"]:
    shutil.copy(ROOT / name, tmp / name)
for d in ["includes", "parts", "figures"]:
    shutil.copytree(ROOT / d, tmp / d)
main = (tmp / "main.tex").read_text()
(tmp / "main.tex").write_text(re.sub(r"(?m)^\\worknotestrue", r"\\worknotesfalse", main))
for f in (tmp / "parts").glob("chapter*.tex"):
    s = f.read_text()
    s = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", "", s, flags=re.S)
    s = re.sub(r"\\begin\{table\}.*?\\end\{table\}", "", s, flags=re.S)
    f.write_text(s)
subprocess.run(["/Library/TeX/texbin/latexmk", "main.tex"], cwd=tmp, capture_output=True)
toc = (tmp / "main.toc").read_text()
rows = re.findall(r"\\contentsline \{(section|subsection|subsubsection)\}\{\\numberline \{([0-9.]+)\}(.*?)\}\{(\d+)\}", toc)
concl = re.search(r"\\contentsline \{section\}\{Заключение\}\{(\d+)\}", toc)
end = int(concl.group(1)) if concl else None
chapters = [(n, int(p)) for lvl, n, _, p in rows if lvl == "section"]
for i, (n, p) in enumerate(chapters):
    nxt = chapters[i + 1][1] if i + 1 < len(chapters) else end
    print(f"Глава {n}: с. {p}–{nxt - 1}, {nxt - p} стр. текста")
if detail:
    sub = [(n, t, int(p)) for lvl, n, t, p in rows if n.split(".")[0] == detail]
    nxt_ch = dict(chapters).get(str(int(detail) + 1), end)
    for i, (n, t, p) in enumerate(sub):
        nxt = sub[i + 1][2] if i + 1 < len(sub) else nxt_ch
        print(f"  {n:7s} с.{p:3d} ~{nxt - p} стр.  {re.sub(r'[{}]|\\\\[a-z]+', '', t)[:55]}")
shutil.rmtree(tmp)
