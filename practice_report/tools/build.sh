#!/bin/sh
# Полная сборка отчёта по практике: список источников (только цитированные записи), PDF (XeLaTeX + Biber),
# копия PDF с понятным именем и DOCX для правок с картой абзацев.
# Запуск: sh tools/build.sh [--date ГГГГ-ММ-ДД]
set -e
cd "$(dirname "$0")/.."
PY=/Users/suchotin/pinn/.venv/bin/python
"$PY" tools/make_refs.py
xelatex -interaction=nonstopmode -halt-on-error titlepage.tex > /dev/null   # согласованный титульный лист
latexmk main.tex
cp main.pdf "Отчет_по_практике.pdf"
"$PY" tools/export_report.py "$@"
