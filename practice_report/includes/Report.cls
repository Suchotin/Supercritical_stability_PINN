% Класс отчёта по производственной (преддипломной) практике.
% Оформление — по ГОСТ 7.32-2017 с теми же параметрами, что у ВКР (thesis/includes/Thesis.cls,
% thesis/docs/formatting-requirements.md): Times New Roman 12 пт через XeLaTeX, интервал 1,5, поля
% 30/15/20/20 мм, абзацный отступ 12,5 мм, номер страницы внизу по центру, подписи «Рисунок N — …» под
% рисунком и «Таблица N — …» над таблицей, пояснения к формулам со слова «где», список источников —
% biblatex-gost в порядке первого цитирования.
% Отличия от ВКР, вызванные составом отчёта:
%  - глав нет, поэтому рисунки, таблицы и формулы нумеруются сквозной нумерацией (ГОСТ 7.32-2017, пп. 6.5.5,
%    6.6.4, 6.8.4 допускают сквозную нумерацию);
%  - заголовки структурных элементов («ВВЕДЕНИЕ», «ЗАКЛЮЧЕНИЕ», «СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ») и раздела
%    «СОДЕРЖАНИЕ ВКР» — прописными буквами по центру, каждый с новой страницы (ГОСТ 7.32-2017, п. 6.2.1);
%  - титульный лист — по образцу отчёта по практике кафедры теплофизики (ИЯФиТ НИЯУ МИФИ).
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{includes/Report}

\LoadClass[a4paper, 12pt]{article}

\RequirePackage{iftex}
\ifPDFTeX
    \ClassError{Report}{This project requires XeLaTeX}{Use latexmk (XeLaTeX is set in .latexmkrc).}
\fi
\RequirePackage{fontspec}
\setmainfont{Times New Roman}
\RequirePackage[main=russian,english]{babel}
\RequirePackage{geometry}
\RequirePackage{fancyhdr}
\RequirePackage{pdfpages}
\RequirePackage{setspace}
\RequirePackage{placeins}
\RequirePackage{needspace}
\RequirePackage{float}
\RequirePackage{titlesec}
\RequirePackage{graphicx}
\RequirePackage{array}
\RequirePackage{longtable}
\RequirePackage{multirow}
\RequirePackage{indentfirst}
\RequirePackage{enumitem}
\RequirePackage{caption}
\RequirePackage{etoolbox}
\RequirePackage{tabularx,ragged2e}
\RequirePackage{makecell}
\RequirePackage{amsmath,amssymb}
\RequirePackage[dvipsnames]{xcolor}
\RequirePackage{tikz}
\usetikzlibrary{arrows.meta,decorations.pathreplacing}
\RequirePackage{csquotes}

\RequirePackage[
    backend=biber,
    bibstyle=gost-numeric,
    citestyle=gost-numeric,
    hyperref=true,
    bibencoding=utf8,
    language=auto,
    autolang=other,
    defernumbers=true,
    sorting=none,
    doi=false,
    eprint=false,
    isbn=false,
    dashed=false,
    url=false
]{biblatex}
% Короткое тире и в разделителе «. – » областей библиографического описания (в biblatex-gost по умолчанию длинное).
\renewcommand*{\newblockpunct}{\addperiod\addnbspace\textendash\space\bibsentence}
\DefineBibliographyExtras{russian}{\protected\def\bibrangedash{\textendash\penalty\hyphenpenalty}}
\DefineBibliographyExtras{english}{\protected\def\bibrangedash{\textendash\penalty\hyphenpenalty}}
\RequirePackage[unicode]{hyperref}
\hypersetup{colorlinks, citecolor=black, filecolor=black, linkcolor=black, urlcolor=black,
    pdfauthor={Сухотин О. Д.},
    pdftitle={Отчёт по производственной (преддипломной) практике}}

%% Поля, интервал, абзацный отступ (ГОСТ 7.32-2017, п. 6.1.1).
\parindent=12.5mm
\geometry{left=30mm, right=15mm, top=20mm, bottom=20mm, headheight=20mm}
\onehalfspacing

%% Номер страницы внизу по центру; титульный лист считается, но без номера (ГОСТ 7.32-2017, п. 6.3).
\pagestyle{fancy}
\fancyhf{}
\fancyfoot[C]{\thepage}
\renewcommand\headrulewidth{0pt}

%% Подписи рисунков и таблиц (ГОСТ 7.32-2017, пп. 6.5, 6.6), как в ВКР.
% 26.10.2026, по правке автора: во всём отчёте короткое тире «–» (в подписях, примечаниях, тексте и списке источников).
\DeclareCaptionLabelSeparator{endash}{ -- }
\captionsetup{justification=centering, singlelinecheck=false, labelsep=endash}
\addto\captionsrussian{\renewcommand{\figurename}{Рисунок}\renewcommand{\tablename}{Таблица}}
\renewcommand{\figurename}{Рисунок}
\captionsetup[table]{position=top, justification=raggedright, singlelinecheck=false, skip=4pt}
\captionsetup[figure]{skip=6pt}
% Заголовок графы по центру для граф, данные которых выровнены влево (как в ВКР).
\NewExpandableDocumentCommand{\tabhead}{O{c|}m}{\multicolumn{1}{#1}{\makecell{#2}}}
\renewcommand\theadfont{\normalfont\normalsize}
% Примечание к таблице (ГОСТ 7.32-2017, пп. 6.7.2, 6.7.3).
% 26.10.2026: содержимое ячеек — по центру по вертикали (X-столбцы tabularx как m-столбцы), чтобы числа не прижимались к
% верху строки, если соседняя ячейка занимает несколько строк.
\renewcommand\tabularxcolumn[1]{m{#1}}
\newcommand{\tablenote}[1]{\par\vspace{3pt}\hspace*{12.5mm}Примечание~-- #1\par}
% Подрисуночный текст перед строкой «Рисунок N — …» (ГОСТ 7.32-2017, п. 6.5.7).
\newcommand{\figexplain}[1]{\par\vspace{4pt}{\centering\setstretch{1}#1\par}\vspace{-2pt}}

%% Пояснения к формулам: «где» с абзацного отступа, каждый символ с новой строки (ГОСТ 7.32-2017, п. 6.8).
\newlist{where}{itemize}{1}
% Формула и пояснения к ней не разрываются переходом на другую страницу (иначе на новой странице между ними может
% встать плавающий рисунок): запрет разрыва перед списком, между пунктами и внутри пунктов (13.10.2026).
\setlist[where]{
    label={}, align=left,
    labelindent=\parindent, labelwidth=2.1em, labelsep=0pt,
    leftmargin=\dimexpr\parindent+2.1em\relax,
    topsep=0pt, partopsep=0pt, itemsep=0pt, parsep=0pt,
    beginpenalty=10000, midpenalty=10000, before={\interlinepenalty=10000\relax}
}

%% Списки — как в ВКР: «1)», уровни с отступом.
\setlist[enumerate,1]{label={\arabic*)}, wide=\parindent, topsep=0pt, itemsep=0pt, parsep=0pt}
\setlist[itemize,1]{label={--}, wide=\parindent, topsep=0pt, itemsep=0pt, parsep=0pt}

%% Заголовки.
% Структурный элемент: прописными, полужирным, по центру, с новой страницы, без точки (ГОСТ 7.32-2017, п. 6.2.1).
\newcommand{\structheading}[1]{%
    \clearpage
    \phantomsection
    \addcontentsline{toc}{section}{#1}%
    \begin{center}\large\bfseries #1\end{center}
    \vspace{0.5\baselineskip}%
}
% Подзаголовки введения: полужирные, с абзацного отступа (ГОСТ 7.32-2017, п. 6.2.3; правило ВКР от 11.10.2026).
% Ключ numberless задаёт оформление и для \subsection* (у titlesec оно отдельное).
\titleformat{\subsection}{\normalfont\normalsize\bfseries\raggedright}{}{0mm}{\hspace*{12.5mm}}
\titleformat{name=\subsection,numberless}{\normalfont\normalsize\bfseries\raggedright}{}{0mm}{\hspace*{12.5mm}}
\titlespacing*{\subsection}{0mm}{2.0ex plus 0.5ex minus .2ex}{0.8ex plus .2ex}
\titlespacing*{name=\subsection,numberless}{0mm}{2.0ex plus 0.5ex minus .2ex}{0.8ex plus .2ex}
\setcounter{secnumdepth}{0}

%% Подавление висячих строк.
\widowpenalty=10000
\clubpenalty=10000
% Без разрыва страницы сразу после выключной формулы: иначе пояснения «где» уходят на следующую страницу, и между
% ними и формулой может встать плавающий рисунок (13.10.2026). Разрыв перед списком «где» и внутри него запрещён
% в настройках списка where.
\postdisplaypenalty=10000

\endinput
