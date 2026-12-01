"""Подставляет строки таблиц нейросетевого решения из tables_latex.txt (rb_latex.py) в parts/chapter3.tex
(10.10.2026, рабочий сценарий): тела таблиц tab:ch3-predev, tab:ch3-onset, tab:ch3-onset-agg, tab:ch3-fixed —
от строки после шапки (первая строка, начинающаяся с номера режима или названия величины) до \\end{tabularx}.
Запуск: /Users/suchotin/pinn/.venv/bin/python -B rb_fill.py
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEX = HERE.parents[1]/"parts/chapter3.tex"
L = (HERE/"tables_latex.txt").read_text(encoding="utf-8")


def block(start, stop):
    i = L.index(start)
    i = L.index("\n", i) + 1
    j = L.index(stop, i)
    rows = [r.strip() for r in L[i:j].strip("\n").split("\n") if r.strip() and not r.startswith("%")]
    return "\n".join("        " + r for r in rows) + "\n"


BODIES = {
    "tab:ch3-predev": block("% ---- PINN до колебаний", "% ---- PINN возникновение"),
    "tab:ch3-onset": block("% ---- PINN возникновение колебаний", "%   u_числ"),
    "tab:ch3-onset-agg": block("% ---- PINN обобщение", "% ---- постоянная мощность\n"),
    "tab:ch3-fixed": block("% ---- постоянная мощность\n", "% ---- постоянная мощность обобщение"),
}
s = TEX.read_text(encoding="utf-8")
for label, body in BODIES.items():
    i = s.index(r"\label{" + label + "}")
    j = s.index(r"\end{tabularx}", i)
    first = body.strip().split(" & ")[0]
    k = s.index("\n        " + first + " & ", i)          # первая строка тела
    if k > j:
        raise ValueError(label)
    s = s[:k + 1] + body + "    " + s[j:]
TEX.write_text(s, encoding="utf-8")
print("ok", list(BODIES))
