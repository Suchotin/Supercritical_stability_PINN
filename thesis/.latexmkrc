# Локальная сборка проекта: настоящий Times New Roman через XeLaTeX.
# Размеры шрифта сохраняются в includes/Thesis.cls.
$pdf_mode = 5;
$xelatex = 'xelatex -synctex=1 -interaction=nonstopmode -file-line-error -halt-on-error %O %S';
# VS Code, запущенный из Dock, может не получить PATH терминала.
if (-d '/Library/TeX/texbin') {
    $ENV{'PATH'} = '/Library/TeX/texbin:' . ($ENV{'PATH'} // '');
}
1;
