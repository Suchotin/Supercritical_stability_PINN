"""Сборщик второй редакции главы 1 (архивный инструмент, 27.09.2026).

Берёт первую редакцию (work/chapter1/codex-first-revision.tex), сохраняет все worknote-блоки
и заголовки дословно, заменяет авторский текст параграфов текстами из
work/chapter1/drafts/<номер>.tex, добавляет вводные абзацы (<номер>-lead.tex) и статусную памятку.

ВАЖНО: канонический текст главы теперь parts/chapter1.tex; правки вносить прямо в него.
По умолчанию результат пишется в work/chapter1/assembled-preview.tex.
Перезапись parts/chapter1.tex: --write-parts; она запрещена, если parts/chapter1.tex
изменён после последней сборки (контрольная сумма в work/chapter1/last-assembled.sha256),
если не указан --force.
"""
import hashlib, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SRC = ROOT / "work/chapter1/codex-first-revision.tex"
PARTS = ROOT / "parts/chapter1.tex"
STAMP = ROOT / "work/chapter1/last-assembled.sha256"
DST = PARTS if "--write-parts" in sys.argv else ROOT / "work/chapter1/assembled-preview.tex"
DRAFTS = ROOT / "work/chapter1/drafts"

text = SRC.read_text()
lines = text.split("\n")

# Номера параграфов в порядке появления \subsubsection; разделов — \subsection.
sec, sub = 0, 0
out = []
i = 0
marker_re = re.compile(r"^% Авторск(ий текст параграфа|ие выводы по обзору)")
pending_lead = None
worknote_depth = 0
current = None
skipping = False
old_worknotes = sum(1 for l in lines if l.strip().startswith("\\begin{worknote}"))

def draft(name):
    p = DRAFTS / f"{name}.tex"
    if not p.exists():
        if "--allow-missing" in sys.argv:
            return f"% TODO: черновик {name} ещё не готов."
        sys.exit(f"missing draft {p}")
    return p.read_text().rstrip("\n")

status = ROOT / "work/chapter1/status-worknote.tex"
inserted_status = False
for idx, line in enumerate(lines):
    s = line.strip()
    if skipping:
        # авторский текст заменяется до следующего заголовка
        if s.startswith("\\subsection") or s.startswith("\\subsubsection"):
            skipping = False
        else:
            continue
    if s.startswith("\\subsection{"):
        sec += 1; sub = 0
        pending_lead = f"1.{sec}"
    elif s.startswith("\\subsubsection{"):
        if pending_lead:
            lead = DRAFTS / f"{pending_lead}-lead.tex"
            if lead.exists():
                out.append(f"% Авторский текст раздела {pending_lead} (вводная часть).")
                out.append("")
                out.append(lead.read_text().rstrip("\n"))
                out.append("")
            pending_lead = None
        sub += 1
        current = f"1.{sec}.{sub}"
    out.append(line)
    if s == "\\end{worknote}" and not inserted_status and status.exists():
        out.append("")
        out.append(status.read_text().rstrip("\n"))
        inserted_status = True
    if marker_re.match(s):
        out.append("")
        out.append(draft(current))
        out.append("")
        skipping = True

result = "\n".join(out).rstrip("\n") + "\n"
new_worknotes = sum(1 for l in result.split("\n") if l.strip().startswith("\\begin{worknote}"))
# Проверка: все исходные worknote-блоки сохранены дословно.
orig_blocks = re.findall(r"\\begin\{worknote\}.*?\\end\{worknote\}", text, re.S)
for b in orig_blocks:
    assert b in result, "worknote block lost:\n" + b[:200]
if DST == PARTS and "--force" not in sys.argv:
    current = hashlib.sha256(PARTS.read_bytes()).hexdigest()
    if not STAMP.exists() or STAMP.read_text().strip() != current:
        sys.exit("parts/chapter1.tex изменён после последней сборки; перезапись отменена (--force, если это намеренно)")
DST.write_text(result)
if DST == PARTS:
    STAMP.write_text(hashlib.sha256(result.encode()).hexdigest() + "\n")
print(f"sections={sec} paragraphs={sub} worknotes: old={old_worknotes} new={new_worknotes}")
