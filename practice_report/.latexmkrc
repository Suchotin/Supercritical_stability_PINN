# Сборка отчёта по практике: XeLaTeX + Biber, настоящий Times New Roman (как у ВКР).
# Запуск из каталога practice_report/:  latexmk main.tex
$pdf_mode = 5;
$xelatex = 'xelatex -synctex=1 -interaction=nonstopmode -file-line-error -halt-on-error %O %S';
# VS Code, запущенный из Dock, может не получить PATH терминала.
if (-d '/Library/TeX/texbin') {
    $ENV{'PATH'} = '/Library/TeX/texbin:' . ($ENV{'PATH'} // '');
}
1;
