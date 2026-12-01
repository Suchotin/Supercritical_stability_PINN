"""Собрать refs.bib отчёта: только записи, на которые есть ссылки \\cite в parts/*.tex.

Записи копируются без изменений из среза ВКР source_vkr_*/parts/refs.bib (или из пути --src).
Запуск из каталога practice_report/:  /Users/suchotin/pinn/.venv/bin/python tools/make_refs.py
"""
import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cited_keys(parts_dir: Path) -> list[str]:
    keys = []
    for f in sorted(parts_dir.glob("*.tex")):
        text = "\n".join(line.split("%")[0] if not line.lstrip().startswith("%") else ""
                         for line in f.read_text(encoding="utf-8").splitlines())
        for m in re.finditer(r"\\cite(?:\[[^\]]*\])?\{([^}]*)\}", text):
            for k in m.group(1).split(","):
                k = k.strip()
                if k and k not in keys:
                    keys.append(k)
    return keys


def bib_entries(text: str) -> dict[str, str]:
    res = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        brace = text.index("{", m.start())
        depth = 0
        for k in range(brace, len(text)):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
                if depth == 0:
                    break
        res[m.group(2)] = text[m.start():k + 1]
    return res


def main():
    ap = argparse.ArgumentParser()
    snap = sorted(ROOT.glob("source_vkr_*/parts/refs.bib"))
    ap.add_argument("--src", type=Path, default=snap[-1] if snap else None)
    args = ap.parse_args()
    entries = bib_entries(args.src.read_text(encoding="utf-8"))
    keys = cited_keys(ROOT / "parts")
    missing = [k for k in keys if k not in entries]
    if missing:
        raise SystemExit(f"нет записей в {args.src}: {missing}")
    head = ("% Источники отчёта по практике: только записи, на которые есть ссылки в тексте отчёта.\n"
            f"% Записи скопированы без изменений из {args.src.relative_to(ROOT)} (tools/make_refs.py).\n\n")
    (ROOT / "refs.bib").write_text(head + "\n\n".join(entries[k] for k in keys) + "\n", encoding="utf-8")
    print(f"refs.bib: {len(keys)} записей")


if __name__ == "__main__":
    main()
