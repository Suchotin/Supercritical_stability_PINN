"""Формулы и схемы TikZ для слайдов 4–14 презентации (первая версия 14.10.2026).

Каждый элемент собирается отдельным документом standalone через XeLaTeX с той же преамбулой, что у отчёта по
практике (Times New Roman, стандартный математический шрифт, amsmath, TikZ), и сохраняется в assets/ как PDF и PNG
с прозрачным фоном (600 dpi). Естественный размер (дюймы при кегле 12 пт) записывается в assets/sizes.json:
build_deck.py масштабирует элементы по нему, чтобы кегль формул на слайде был задан явно.

Рисунки TikZ отчёта (practice_report/figures) только читаются.

Запуск из каталога deck/:  /Users/suchotin/pinn/.venv/bin/python tex_assets.py [имя ...]
"""
import json
import subprocess
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
OUT = HERE/"assets"
BUILD = HERE/"build_tex"
REPORT_FIG = Path("/Users/suchotin/pinn/practice_report/figures")
DPI = 600

PREAMBLE = r"""\documentclass[12pt,border=1.5pt]{standalone}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\usepackage[main=russian,english]{babel}
\usepackage{amsmath,amssymb}
\usepackage[dvipsnames]{xcolor}
\definecolor{ink}{HTML}{1E1E1E}
\definecolor{accent}{HTML}{0055BB}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,decorations.pathreplacing,positioning,calc,shapes.geometric}
\begin{document}
"""


def formula(body):
    """Формула в выключном стиле, цвет — почти чёрный."""
    return r"\color{ink}$\displaystyle " + body + "$"


def report_tikz(name):
    return r"\input{" + str(REPORT_FIG/f"{name}.tex") + "}"


# ---------------------------------------------------------------------------------------------- схемы TikZ
PINN_SCHEME = r"""
\begin{tikzpicture}[>={Stealth[length=2mm]}, font=\small, color=ink,
    box/.style={draw=ink, rounded corners=2pt, align=center, minimum height=13mm, inner sep=3pt, fill=white,
        font={\small\hyphenpenalty=10000\exhyphenpenalty=10000\relax}},
    lab/.style={font=\footnotesize, align=center}]
% область (t, x): точки коллокации и точки начального и граничных условий
\begin{scope}
    \def\W{3.2}\def\H{2.2}
    \fill[accent!6] (0,0) rectangle (\W,\H);
    \draw[ink] (0,0) rectangle (\W,\H);
    \pgfmathsetseed{7}
    \foreach \i in {1,...,70} {\fill[accent] ({0.12+rnd*(\W-0.24)},{0.12+rnd*(\H-0.24)}) circle (0.9pt);}
    \foreach \y in {0.15,0.45,...,2.1} {\node[ink, font=\scriptsize, inner sep=0pt] at (0,\y) {$\times$};}
    \foreach \x in {0.3,0.75,...,3.1} {\node[ink, font=\scriptsize, inner sep=0pt] at (\x,0) {$\times$};
                                         \node[ink, font=\scriptsize, inner sep=0pt] at (\x,\H) {$\times$};}
    \draw[->] (0,-0.35) -- (\W+0.35,-0.35) node[right] {$t$};
    \draw[->] (-0.35,0) -- (-0.35,\H+0.35) node[above] {$x$};
    \node[lab, anchor=north] at (\W/2,-0.6) {$\times$ начальные и граничные точки $(t_u^i,x_u^i)$\\
        {\color{accent}$\bullet$} точки коллокации $(t_f^i,x_f^i)$};
    \coordinate (D) at (\W+0.15,\H/2);
\end{scope}
% вычисления
\node[box, text width=27mm, anchor=west] (net) at (4.35,1.1) {Нейронная сеть\\$u_\theta(t,x)$};
\node[box, text width=37mm, right=6mm of net] (ad) {Автоматическое\\дифференцирование\\
    $\dfrac{\partial u_\theta}{\partial t},\ \dfrac{\partial u_\theta}{\partial x},\ \dfrac{\partial^2u_\theta}{\partial x^2}$};
\node[box, text width=33mm, right=6mm of ad] (loss) {Невязка $f_\theta$ в точках\\и функционал\\$\mathcal L(\theta)$};
\node[box, text width=28mm, below=9mm of ad] (opt) {Оптимизатор\\
    $\theta\leftarrow\theta-\eta\,\nabla_{\theta}\mathcal L$};
\draw[->] (D) -- node[above, lab] {$(t,x)$} (net);
\draw[->] (net) -- (ad);
\draw[->] (ad) -- (loss);
\draw[->] (loss.south) |- (opt.east);
\draw[->] (opt.west) -| node[pos=0.25, below, lab] {новые веса $\theta$} (net.south);
\end{tikzpicture}
"""

WINDOWS_SCHEME = r"""
\begin{tikzpicture}[>={Stealth[length=2mm]}, font=\small, color=ink,
    win/.style={draw=ink, fill=accent!8, minimum height=9mm, inner sep=2pt, align=center}]
\def\w{2.6}
\foreach \k/\lab in {0/{окно 1}, 1/{окно 2}, 2/{\dots}, 3/{окно $k$}, 4/{окно $k{+}1$}} {
    \node[win, minimum width=\w cm-1.5pt, anchor=south west] (w\k) at (\k*\w, 0) {\lab};
}
\draw[->] (-0.9,-0.25) -- (5*\w+0.7,-0.25) node[right] {$t$};
\foreach \k/\t in {0/t_1, 1/t_2, 2/t_3, 3/t_k, 4/t_{k+1}, 5/t_{k+2}} {
    \draw (\k*\w,-0.33) -- (\k*\w,-0.17); \node[below, font=\footnotesize] at (\k*\w,-0.3) {$\t$};
}
\draw[->, accent, thick] (-0.85,0.45) -- node[above, font=\footnotesize, text=accent, pos=0.35] {$u_0(z)$} (w0.west);
\foreach \k/\u in {0/u_1(z), 1/u_2(z), 2/u_{k-1}(z), 3/u_k(z)} {
    \draw[->, accent, thick] ($(w\k.north east)+(-0.35,0)$) to[out=60, in=120]
        node[above, font=\footnotesize, text=accent] {$\u$} ($(w\k.north east)+(0.35,0)$);
}
\end{tikzpicture}
"""

# ---- обзор невязок (слайд 8, 15.10.2026): PINN, cPINN (Jagtap et al., 2020), LSFVP-PINN (Zhang et al., 2026)
RES_PINN = r"""
\begin{tikzpicture}[>={Stealth[length=1.8mm]}, font=\small, color=ink]
\def\W{6.6}\def\H{3.0}
\fill[accent!6] (0,0) rectangle (\W,\H);
\draw[ink] (0,0) rectangle (\W,\H);
\pgfmathsetseed{11}
\foreach \i in {1,...,55} {\fill[accent] ({0.15+rnd*(\W-0.3)},{0.15+rnd*(\H-0.3)}) circle (1.1pt);}
\fill[accent] (4.3,1.45) circle (2pt);
\draw[accent, thick] (4.3,1.45) circle (5pt);
\draw[ink] (4.43,1.6) -- (4.75,2.05);
\node[fill=white, inner sep=1.5pt, font=\footnotesize, anchor=south west] at (4.62,2.0) {$R(z_i,t_i)\to0$};
\node[anchor=north west, fill=white, inner sep=1.5pt, font=\footnotesize] at (0.12,\H-0.12) {одна сеть $u_\theta(z,t)$};
\draw[->] (0,-0.3) -- (\W+0.3,-0.3) node[right] {$z$};
\draw[->] (-0.3,0) -- (-0.3,\H+0.3) node[above] {$t$};
\end{tikzpicture}
"""

RES_CPINN = r"""
\begin{tikzpicture}[>={Stealth[length=1.8mm]}, font=\small, color=ink,
    ipt/.style={diamond, fill=Goldenrod, draw=ink, line width=0.3pt, inner sep=1.2pt}]
\def\W{6.6}\def\H{3.0}
\fill[accent!6] (0,0) rectangle (2.2,\H);
\fill[OliveGreen!10] (2.2,0) rectangle (4.4,\H);
\fill[Peach!18] (4.4,0) rectangle (\W,\H);
\draw[ink] (0,0) rectangle (\W,\H);
\pgfmathsetseed{11}
\foreach \i in {1,...,50} {\fill[accent] ({0.15+rnd*(\W-0.3)},{0.15+rnd*(\H-0.3)}) circle (1.1pt);}
\foreach \x in {2.2,4.4} {
    \draw[ink, thick, dashed] (\x,0) -- (\x,\H);
    \foreach \y in {0.3,0.8,...,2.8} {\node[ipt] at (\x,\y) {};}
}
\node[font=\footnotesize, fill=white, inner sep=1pt] at (1.1,\H-0.3) {$\Omega_1$: сеть $u_1$};
\node[font=\footnotesize, fill=white, inner sep=1pt] at (3.3,\H-0.3) {$\Omega_2$: $u_2$};
\node[font=\footnotesize, fill=white, inner sep=1pt] at (5.5,\H-0.3) {$\Omega_3$: $u_3$};
\draw[->, very thick, accent] (1.4,1.55) -- (2.12,1.55);
\draw[->, very thick, BrickRed] (3.0,1.55) -- (2.28,1.55);
\node[font=\footnotesize, fill=white, inner sep=1pt, anchor=north] at (2.2,1.3) {$f(u_1)\cdot\mathbf n=f(u_2)\cdot\mathbf n$};
\draw[->] (0,-0.3) -- (\W+0.3,-0.3) node[right] {$z$};
\draw[->] (-0.3,0) -- (-0.3,\H+0.3) node[above] {$t$};
\end{tikzpicture}
"""

def _res_lsfvp_1d():
    """Панель «в» в графике рисунка автора (отчёт, рис. 6: точки — значения в центрах объёмов, штриховая — многочлен
    второй степени по методу наименьших квадратов, кружок — его значение на грани). LSFVP-PINN в одномерной постановке:
    у объёма i и у объёма i+1 свои многочлены (по пяти ближайшим точкам), и на общей грани x_{i+1/2} они дают разные
    значения потока. Числа условные, многочлены — настоящий МНК по этим точкам."""
    import numpy as np
    xs = np.arange(1, 7, dtype=float)                       # центры объёмов (частицы) 1…6; объёмы i = 3, i+1 = 4
    us = np.array([0.55, 1.05, 1.15, 1.55, 1.45, 1.95])     # значения в частицах
    pi = np.polyfit(xs[0:5], us[0:5], 2)                     # окрестность объёма i: частицы 1…5
    pj = np.polyfit(xs[1:6], us[1:6], 2)                     # окрестность объёма i+1: частицы 2…6
    w, sy, y0 = 1.05, 1.25, 0.2                              # масштаб по x, по u и сдвиг (см)
    X = lambda x: (x - 0.5)*w
    Y = lambda u: y0 + u*sy
    def curve(p, lo, hi):
        pts = " ".join(f"({X(x):.3f},{Y(np.polyval(p, x)):.3f})" for x in np.linspace(lo, hi, 30))
        return pts
    fi, fj = np.polyval(pi, 3.5), np.polyval(pj, 3.5)
    lines = [r"\begin{tikzpicture}[>={Stealth[length=1.8mm]}, font=\small, color=ink,",
             r"    pt/.style={circle, fill=ink, inner sep=0pt, minimum size=4pt},",
             r"    fc/.style={circle, draw=#1, fill=white, line width=0.9pt, inner sep=0pt, minimum size=5pt}]"]
    for xf in (2.5, 3.5, 4.5):                               # грани вокруг объёмов i и i+1
        lines.append(rf"\draw[black!45] ({X(xf):.3f},0.05) -- ({X(xf):.3f},3.0);")
    lines.append(rf"\fill[accent!10] ({X(2.5):.3f},0.05) rectangle ({X(3.5):.3f},3.0);")
    lines.append(rf"\fill[BrickRed!8] ({X(3.5):.3f},0.05) rectangle ({X(4.5):.3f},3.0);")
    for xf in (2.5, 3.5, 4.5):
        lines.append(rf"\draw[black!45] ({X(xf):.3f},0.05) -- ({X(xf):.3f},3.0);")
    lines.append(rf"\draw[accent, densely dashed, thick] plot[smooth] coordinates {{{curve(pi, 0.8, 5.2)}}};")
    lines.append(rf"\draw[BrickRed, densely dashed, thick] plot[smooth] coordinates {{{curve(pj, 1.8, 6.2)}}};")
    for x, u in zip(xs, us):
        lines.append(rf"\node[pt] at ({X(x):.3f},{Y(u):.3f}) {{}};")
    lines.append(rf"\node[fc=accent] at ({X(3.5):.3f},{Y(fi):.3f}) {{}};")
    lines.append(rf"\node[fc=BrickRed] at ({X(3.5):.3f},{Y(fj):.3f}) {{}};")
    hi_, lo_ = (fi, fj) if fi > fj else (fj, fi)
    lines += [
        rf"\node[font=\footnotesize, text=accent, anchor=south east] at ({X(3.5)-0.08:.3f},{Y(max(fi, fj))+0.1:.3f}) {{$F^{{(i)}}_{{i+1/2}}$}};",
        rf"\node[font=\footnotesize, text=BrickRed, anchor=north west] at ({X(3.5)+0.08:.3f},{Y(min(fi, fj))-0.1:.3f}) {{$F^{{(i+1)}}_{{i+1/2}}$}};",
        rf"\node[font=\footnotesize, anchor=north] at ({X(3.0):.3f},-0.05) {{$V_i$}};",
        rf"\node[font=\footnotesize, anchor=north] at ({X(4.0):.3f},-0.05) {{$V_{{i+1}}$}};",
        rf"\draw[->] (-0.3,0) -- ({X(6.5)+0.3:.3f},0) node[right] {{$x$}};",
        rf"\draw[->] (-0.3,0) -- (-0.3,3.3) node[above] {{$u$}};",
        rf"\node at ({X(3.5):.3f},-0.8) {{в)}};",
        r"\end{tikzpicture}",
    ]
    return "\n".join(lines)


RES_LSFVP = _res_lsfvp_1d()

# ---- слайд «Законы сохранения: PINN и cPINN» (15.10.2026, вторая редакция): подписи без подложек, вне точек
PINN_CPINN = r"""
\begin{tikzpicture}[>={Stealth[length=1.8mm]}, font=\small, color=ink,
    ipt/.style={diamond, fill=Goldenrod, draw=ink, line width=0.3pt, inner sep=1.3pt},
    tpt/.style={font=\scriptsize, inner sep=0pt}]
\def\W{11.0}\def\H{2.6}
% ---------- а) PINN
\begin{scope}[yshift=4.35cm]
  \node[anchor=south west, inner sep=0pt] at (0,\H+0.15) {а) PINN: одна сеть $u_\theta(z,t)$ на всю область};
  \fill[accent!6] (0,0) rectangle (\W,\H);
  \draw (0,0) rectangle (\W,\H);
  \pgfmathsetseed{3}
  \foreach \i in {1,...,80} {\fill[accent] ({0.3+rnd*(\W-0.6)},{0.25+rnd*(\H-0.5)}) circle (1.1pt);}
  \foreach \z in {0.6,1.4,...,10.5} {\node[tpt] at (\z,0) {$\times$};}
  \foreach \t in {0.45,1.0,...,2.3} {\node[tpt] at (0,\t) {$\times$}; \node[tpt] at (\W,\t) {$\times$};}
  \draw[->] (0,-0.25) -- (\W+0.35,-0.25) node[right] {$z$};
  \draw[->] (-0.25,0) -- (-0.25,\H+0.3) node[above] {$t$};
\end{scope}
% ---------- б) cPINN
\begin{scope}
  \node[anchor=south west, inner sep=0pt] at (0,\H+0.15) {б) cPINN: подобласти $\Omega_p$, в каждой своя сеть $u_p(z,t)$};
  \fill[accent!6] (0,0) rectangle (3.6,\H);
  \fill[OliveGreen!10] (3.6,0) rectangle (7.4,\H);
  \fill[Peach!18] (7.4,0) rectangle (\W,\H);
  \draw (0,0) rectangle (\W,\H);
  \pgfmathsetseed{3}
  \foreach \i in {1,...,70} {\fill[accent] ({0.3+rnd*(\W-0.6)},{0.25+rnd*(\H-0.85)}) circle (1.1pt);}
  \node[anchor=north] at (1.8,\H-0.06) {$\Omega_1$: сеть $u_1$};
  \node[anchor=north] at (5.5,\H-0.06) {$\Omega_2$: сеть $u_2$};
  \node[anchor=north] at (9.2,\H-0.06) {$\Omega_3$: сеть $u_3$};
  \foreach \z in {0.6,1.4,...,10.5} {\node[tpt] at (\z,0) {$\times$};}
  \foreach \t in {0.45,1.0,1.55} {\node[tpt] at (0,\t) {$\times$}; \node[tpt] at (\W,\t) {$\times$};}
  \foreach \x in {3.6,7.4} {
      \draw[thick, dashed] (\x,0) -- (\x,\H);
      \foreach \t in {0.3,0.75,1.2,1.65} {\node[ipt] at (\x,\t) {};}
  }
  \draw[thick] (3.6,0.75) circle (5.5pt);
  \draw[->, thick] (3.6,0.75) -- (4.45,0.75) node[above] {$n$};
  \draw[black!60] (3.47,0.62) -- (3.0,-0.62);
  \node[anchor=north east, align=right, font=\footnotesize] at (3.25,-0.55)
      {точка $(z_I,\,t^i)$ на общей границе $\Omega_1$ и $\Omega_2$:};
  \node[anchor=north west, align=left, font=\footnotesize] at (3.35,-0.55)
      {$f(u_1)\,n=f(u_2)\,n$\ \ (штраф $\mathrm{MSE}_{\mathrm{flux}}$),\quad
       $u_1=u_2=\{\!\{u\}\!\}$\ \ (штраф $\mathrm{MSE}_{u_{\mathrm{avg}}}$)};
  \draw[->] (0,-0.25) -- (\W+0.35,-0.25) node[right] {$z$};
  \draw[->] (-0.25,0) -- (-0.25,\H+0.3) node[above] {$t$};
\end{scope}
% ---------- условные обозначения
\node[anchor=north west, font=\footnotesize] at (0,-1.25)
    {{\color{accent}$\bullet$} точки невязки\qquad $\times$ начальные и граничные данные\qquad
     \tikz[baseline=-0.6ex]\node[ipt]{}; точки на границах подобластей};
\end{tikzpicture}
"""

# ---- слайд «cPINN на примере трёх подобластей» (15.10.2026, вариант для сравнения со слайдом «PINN и cPINN»)
CPINN_EXAMPLE = r"""
\begin{tikzpicture}[>={Stealth[length=1.8mm]}, font=\small, color=ink,
    ipt/.style={diamond, fill=Goldenrod, draw=ink, line width=0.3pt, inner sep=1.3pt},
    tpt/.style={font=\scriptsize, inner sep=0pt}]
\def\W{12.0}\def\H{3.4}\def\za{3.8}\def\zb{8.0}
\fill[accent!6] (0,0) rectangle (\za,\H);
\fill[OliveGreen!16] (\za,0) rectangle (\zb,\H);
\fill[Peach!18] (\zb,0) rectangle (\W,\H);
\draw (0,0) rectangle (\W,\H);
\pgfmathsetseed{4}
\foreach \i in {1,...,85} {\fill[accent] ({0.3+rnd*(\W-0.6)},{0.3+rnd*(\H-1.0)}) circle (1.1pt);}
\node[anchor=north] at ({\za/2},\H-0.08) {$\Omega_1$: сеть $u_1$};
\node[anchor=north] at ({(\za+\zb)/2},\H-0.08) {$\Omega_2$: сеть $u_2$};
\node[anchor=north] at ({(\zb+\W)/2},\H-0.08) {$\Omega_3$: сеть $u_3$};
\foreach \x in {\za,\zb} {
    \draw[thick, dashed] (\x,0) -- (\x,\H);
    \foreach \t in {0.35,0.85,1.35,1.85,2.35} {\node[ipt] at (\x,\t) {};}
}
\draw[OliveGreen!60!black, very thick] (\za,0) rectangle (\zb,\H);
\foreach \z in {0.6,1.4,...,11.5} {\node[tpt] at (\z,0) {$\times$};}
\foreach \t in {0.45,1.0,1.55,2.1} {\node[tpt] at (0,\t) {$\times$}; \node[tpt] at (\W,\t) {$\times$};}
\draw[->] (0,-0.3) -- (\W+0.35,-0.3) node[right] {$z$};
\draw[->] (-0.3,0) -- (-0.3,\H+0.3) node[above] {$t$};
\foreach \x/\l in {0/0, \za/z_1, \zb/z_2, \W/L} {\draw (\x,-0.36) -- (\x,-0.24); \node[below] at (\x,-0.36) {$\l$};}
\node[anchor=north, font=\footnotesize] at (\za,-0.82) {граница $\Omega_1|\Omega_2$};
\node[anchor=north, font=\footnotesize] at (\zb,-0.82) {граница $\Omega_2|\Omega_3$};
\node[anchor=north west, font=\footnotesize] at (0,-1.35)
    {{\color{accent}$\bullet$} невязка\qquad $\times$ начальные и граничные данные\qquad
     \tikz[baseline=-0.6ex]\node[ipt]{}; точки на границах $(z_1,t^i)$, $(z_2,t^i)$};
\end{tikzpicture}
"""

CPINN_STITCH = r"""
\begin{tikzpicture}[>={Stealth[length=1.8mm]}, font=\small, color=ink]
\def\zi{3.2}
\fill[accent!6] (0.02,0.02) rectangle (\zi,3.2);
\fill[OliveGreen!16] (\zi,0.02) rectangle (6.6,3.2);
\draw[->] (0,0) -- (6.9,0) node[right] {$z$};
\draw[->] (0,0) -- (0,3.45) node[above] {$u$};
\draw[thick, dashed] (\zi,0) -- (\zi,3.2);
\node[below] at (\zi,0) {$z_1$};
\node[anchor=north west, font=\footnotesize] at (0.1,3.15) {$\Omega_1$};
\node[anchor=north east, font=\footnotesize] at (6.5,3.15) {$\Omega_2$};
\draw[accent, very thick] plot[smooth, domain=0.25:\zi] (\x, {1.25+0.234*\x});
\draw[OliveGreen!60!black, very thick] plot[smooth, domain=\zi:6.4] (\x, {1.3-0.08*(\x-\zi)});
\fill[accent] (\zi,2.0) circle (2.3pt);
\fill[OliveGreen!60!black] (\zi,1.3) circle (2.3pt);
\node[accent, anchor=south east, font=\footnotesize] at (\zi-0.08,2.06) {$u_1(z_1,t^i)$};
\node[OliveGreen!50!black, anchor=north east, font=\footnotesize] at (\zi-0.08,1.22) {$u_2(z_1,t^i)$};
\draw[<->, thick] (\zi+0.3,1.3) -- (\zi+0.3,2.0);
\node[anchor=west, font=\footnotesize] at (\zi+0.38,1.68) {$u_1-u_2$};
\draw[->, very thick, accent] (\zi-1.0,2.75) -- (\zi+1.1,2.75) node[right, font=\footnotesize] {$f(u_1)\,n$};
\draw[->, very thick, OliveGreen!60!black] (\zi-1.0,0.4) -- (\zi+0.55,0.4) node[right, font=\footnotesize] {$f(u_2)\,n$};
\end{tikzpicture}
"""

# ---- вариант слайда «Законы сохранения: PINN и cPINN» с функционалом Ω_2 (15.10.2026)
PINN_CPINN_V2 = r"""
\begin{tikzpicture}[>={Stealth[length=1.8mm]}, font=\small, color=ink,
    ipt/.style={diamond, fill=Goldenrod, draw=ink, line width=0.3pt, inner sep=1.3pt},
    tpt/.style={font=\scriptsize, inner sep=0pt}]
\def\W{11.0}\def\H{2.6}
% ---------- а) PINN
\begin{scope}[yshift=4.35cm]
  \node[anchor=south west, inner sep=0pt] at (0,\H+0.15) {а) PINN: одна сеть $u_\theta(z,t)$ на всю область};
  \fill[accent!6] (0,0) rectangle (\W,\H);
  \draw (0,0) rectangle (\W,\H);
  \pgfmathsetseed{3}
  \foreach \i in {1,...,80} {\fill[accent] ({0.3+rnd*(\W-0.6)},{0.25+rnd*(\H-0.5)}) circle (1.1pt);}
  \foreach \z in {0.6,1.4,...,10.5} {\node[tpt] at (\z,0) {$\times$};}
  \foreach \t in {0.45,1.0,...,2.3} {\node[tpt] at (0,\t) {$\times$}; \node[tpt] at (\W,\t) {$\times$};}
  \draw[->] (0,-0.25) -- (\W+0.35,-0.25) node[right] {$z$};
  \draw[->] (-0.25,0) -- (-0.25,\H+0.3) node[above] {$t$};
\end{scope}
% ---------- б) cPINN
\begin{scope}
  \node[anchor=south west, inner sep=0pt] at (0,\H+0.15) {б) cPINN: подобласти $\Omega_p$, в каждой своя сеть $u_p(z,t)$};
  \fill[accent!6] (0,0) rectangle (3.6,\H);
  \fill[OliveGreen!10] (3.6,0) rectangle (7.4,\H);
  \fill[Peach!18] (7.4,0) rectangle (\W,\H);
  \draw (0,0) rectangle (\W,\H);
  \pgfmathsetseed{3}
  \foreach \i in {1,...,70} {\fill[accent] ({0.3+rnd*(\W-0.6)},{0.25+rnd*(\H-0.85)}) circle (1.1pt);}
  \node[anchor=north] at (1.8,\H-0.06) {$\Omega_1$: сеть $u_1$};
  \node[anchor=north] at (5.5,\H-0.06) {$\Omega_2$: сеть $u_2$};
  \node[anchor=north] at (9.2,\H-0.06) {$\Omega_3$: сеть $u_3$};
  \foreach \z in {0.6,1.4,...,10.5} {\node[tpt] at (\z,0) {$\times$};}
  \foreach \t in {0.45,1.0,1.55} {\node[tpt] at (0,\t) {$\times$}; \node[tpt] at (\W,\t) {$\times$};}
  \foreach \x in {3.6,7.4} {
      \draw[thick, dashed] (\x,0) -- (\x,\H);
      \foreach \t in {0.3,0.75,1.2,1.65} {\node[ipt] at (\x,\t) {};}
  }
  \draw[thick] (3.6,0.75) circle (5.5pt);
  \draw[->, thick] (3.6,0.75) -- (4.45,0.75) node[above] {$n$};
  \foreach \x/\l in {0/0, 3.6/z_1, 7.4/z_2, \W/L} {\draw (\x,-0.31) -- (\x,-0.19); \node[below] at (\x,-0.31) {$\l$};}
  \draw[black!60] (3.75,0.6) -- (4.3,-1.12);
  \node[anchor=west, font=\footnotesize] at (4.35,-1.18)
      {в точке $(z_1,t^i)$ требуется $f(u_1)\,n=f(u_2)\,n$ и $u_1=u_2$};
  \draw[->] (0,-0.25) -- (\W+0.35,-0.25) node[right] {$z$};
  \draw[->] (-0.25,0) -- (-0.25,\H+0.3) node[above] {$t$};
\end{scope}
% ---------- условные обозначения
\node[anchor=north west, font=\footnotesize] at (0,-1.6)
    {{\color{accent}$\bullet$} точки невязки\qquad $\times$ начальные и граничные данные\qquad
     \tikz[baseline=-0.6ex]\node[ipt]{}; точки на границах $z_1$, $z_2$};
\end{tikzpicture}
"""

def _fig_residuals():
    """Рисунок к переработанной копии слайда «PINN: невязки…» (15.10.2026): а) канал из контрольных объёмов, как на
    рисунке численной модели; точки — значения сети в центрах объёмов, кружок — на входе, стрелки — потоки через грани
    по схеме с разностями против потока, скобки — невязки балансов объёма j и уравнения импульса канала; б) моменты
    окна k, в которых вычисляются невязки: 33 равномерно, включая концы окна, и 30 узлов квадратурной формулы Гаусса
    (ВКР, п. 4.3)."""
    import numpy as np
    w = 1.9
    span = 7*w
    gauss = (np.polynomial.legendre.leggauss(30)[0] + 1)/2
    uniform = np.linspace(0, 1, 33)
    ticks = "\n".join(rf"\draw ({s*span:.3f},-3.95) -- ({s*span:.3f},-3.75);" for s in uniform)
    nodes = "\n".join(rf"\draw[accent, thick] ({s*span:.3f},-3.95) -- ({s*span:.3f},-4.15);" for s in gauss)
    return r"""
\begin{tikzpicture}[>={Stealth[length=1.8mm]}, font=\small, color=ink,
    net/.style={circle, fill=accent, inner sep=0pt, minimum size=4.6pt},
    inl/.style={circle, draw=accent, fill=white, line width=0.9pt, inner sep=0pt, minimum size=5.2pt},
    lab/.style={font=\footnotesize, inner sep=1.5pt},
    br/.style={decorate, decoration={brace, amplitude=5pt, mirror}}]
\def\w{1.9}
% ---------- а) канал: значения сети, потоки через грани, невязки
\node[anchor=west, inner sep=0pt] at (-1.25,1.85) {а) значения сети в контрольных объёмах и невязки};
\draw[thick] (-1.25,-0.9) rectangle (0,0.9);
\node[align=center, lab] at (-0.625,0.2) {вход-\\ная\\камера};
\node[lab] at (-0.625,-0.62) {$p_{\mathrm{in}}$};
\draw[thick] (7*\w,-0.9) rectangle (7*\w+1.25,0.9);
\node[align=center, lab] at (7*\w+0.625,0.2) {выход-\\ная\\камера};
\node[lab] at (7*\w+0.625,-0.62) {$p_{\mathrm{out}}$};
\fill[black!8] (3*\w,-0.6) rectangle (4*\w,0.6);
\foreach \i/\lab in {0/1, 2/{j-1}, 3/j, 4/{j+1}, 6/N} {
    \draw (\i*\w,-0.6) rectangle (\i*\w+\w,0.6);
    \node[net] at (\i*\w+\w/2,0.12) {};
    \node[anchor=north, inner sep=2pt] at (\i*\w+\w/2,0.04) {$\lab$};
}
\node at (1.5*\w,0) {$\cdots$};
\node at (5.5*\w,0) {$\cdots$};
\node[inl] at (0,0.12) {};
\foreach \x/\lab in {0/{G_{\mathrm{in}},\,h_{\mathrm{in}}}, 3/{G_{j-1},\,h_{j-1}}, 4/{G_j,\,h_j}, 7/{G_N,\,h_N}} {
    \draw[->, thick] (\x*\w-0.35,1.0) -- (\x*\w+0.35,1.0);
    \node[anchor=south, lab] at (\x*\w,1.03) {$\lab$};
}
\node[anchor=north, lab] at (3*\w,-0.62) {$j-\tfrac12$};
\node[anchor=north, lab] at (4*\w,-0.62) {$j+\tfrac12$};
\foreach \x in {0.38,0.62} {\draw[->, black!55] (3*\w+\x*\w,-1.22) -- (3*\w+\x*\w,-0.65);}
\node[anchor=north, lab] at (3.5*\w,-1.2) {$q_v$};
\draw[br] (3*\w,-1.66) -- (4*\w,-1.66);
\node[anchor=north, lab] at (3.5*\w,-1.82) {$R_{\mathrm m,j},\ R_{\mathrm E,j}$};
\draw[br] (-0.625,-2.32) -- (7*\w+0.625,-2.32);
\node[anchor=north, lab] at (3.5*\w,-2.48)
    {$R_{\mathrm p}$: уравнение импульса канала, $\Delta p=p_{\mathrm{in}}-p_{\mathrm{out}}$};
% ---------- б) моменты окна, в которых вычисляются невязки
\node[anchor=west, inner sep=0pt] at (-1.25,-3.3) {б) моменты $t_n$ окна $k$, в которых вычисляются невязки};
\draw[->] (0,-3.95) -- (7*\w+0.55,-3.95) node[right] {$t$};
""" + ticks + "\n" + nodes + r"""
\node[anchor=north, lab] at (0,-4.17) {$t_k$};
\node[anchor=north, lab] at (7*\w,-4.17) {$t_k+\Delta t_k$};
% ---------- условные обозначения
\node[anchor=north west, lab, align=left] at (-1.25,-4.6)
    {{\color{accent}$\bullet$} значения сети $G_j(t)$, $h_j(t)$ в центрах объёмов\qquad
     \tikz[baseline=-0.6ex]\node[inl]{}; $G_{\mathrm{in}}(t)$ на входе\qquad
     $\rightarrow$ потоки через грани\\[3pt]
     \tikz[baseline=-0.1ex]\draw (0,-0.04) -- (0,0.24);\ 33 момента равномерно, включая концы окна\qquad
     \tikz[baseline=-0.1ex]\draw[accent, thick] (0,-0.04) -- (0,0.24);\ 30 узлов квадратурной формулы Гаусса};
\end{tikzpicture}
"""


FIG_RESIDUALS = _fig_residuals()

def _fig_residuals_v2():
    """Рисунок к слайду «PINN: невязки и функционал обучения» (16.10.2026, указания автора): а) по рисунку прежнего
    слайда «Общий поток через внутреннюю грань» — объёмы j−1…j+2, значения сети в центрах, поток через грань j+1/2
    входит в невязки массы и энергии объёмов j и j+1 с разными знаками (без белых подложек у подписей); б) моменты окна
    k, в которых вычисляются невязки: 33 равномерно, включая концы окна, и 30 узлов квадратурной формулы Гаусса
    (ВКР, п. 4.3; прил. В)."""
    import numpy as np
    w = 3.4
    span = 4*w
    gauss = (np.polynomial.legendre.leggauss(30)[0] + 1)/2
    uniform = np.linspace(0, 1, 33)
    ticks = "\n".join(rf"\draw ({s*span:.3f},-3.7) -- ({s*span:.3f},-3.5);" for s in uniform)
    nodes = "\n".join(rf"\draw[accent, thick] ({s*span:.3f},-3.7) -- ({s*span:.3f},-3.9);" for s in gauss)
    return r"""
\begin{tikzpicture}[>={Stealth[length=1.8mm]}, font=\small, color=ink,
    net/.style={circle, fill=accent, inner sep=0pt, minimum size=4.6pt},
    lab/.style={font=\footnotesize, inner sep=1.5pt}]
\def\w{3.4}
% ---------- а) общий поток через грань j+1/2
\node[anchor=west, inner sep=0pt] at (-0.3,2.05) {а) поток через общую грань входит в невязки обоих объёмов};
\fill[black!8] (\w,-0.65) rectangle (2*\w,0.65);
\fill[accent!10] (2*\w,-0.65) rectangle (3*\w,0.65);
\foreach \i/\lab in {0/{j-1}, 1/j, 2/{j+1}, 3/{j+2}} {
    \draw (\i*\w,-0.65) rectangle (\i*\w+\w,0.65);
    \node[net] at (\i*\w+\w/2,0.0) {};
    \node[anchor=north, inner sep=2pt] at (\i*\w+\w/2,-0.08) {$\lab$};
}
\node[anchor=south, lab, text=accent] at (1.5*\w,0.1) {$G_j,\,h_j$};
\node[anchor=south, lab, text=accent] at (2.5*\w,0.1) {$G_{j+1},\,h_{j+1}$};
\draw[accent, very thick] (2*\w,-0.65) -- (2*\w,0.65);
\draw[->, thick] (\w-0.4,1.1) -- (\w+0.4,1.1);
\node[anchor=south, lab] at (\w,1.13) {$G_{j-1},\ G_{j-1}h_{j-1}$};
\draw[->, very thick, accent] (2*\w-0.45,1.1) -- (2*\w+0.45,1.1);
\node[anchor=south, lab, text=accent] at (2*\w,1.13) {$G_j,\ G_jh_j$};
\node[anchor=north, lab] at (\w,-0.67) {$j-\tfrac12$};
\node[anchor=north, lab, text=accent] at (2*\w,-0.67) {$j+\tfrac12$};
\node[anchor=north, lab, align=left] at (1.5*\w,-1.27)
    {$R_{\mathrm m,j}=\ldots+{\color{accent}G_j}$\\[2pt] $R_{\mathrm E,j}=\ldots+{\color{accent}G_jh_j}$};
\node[anchor=north, lab, align=left] at (2.5*\w,-1.27)
    {$R_{\mathrm m,j+1}=\ldots-{\color{accent}G_j}$\\[2pt] $R_{\mathrm E,j+1}=\ldots-{\color{accent}G_jh_j}$};
\draw[->] (0,-2.35) -- (4*\w+0.45,-2.35) node[right] {$z$};
% ---------- б) моменты окна, в которых вычисляются невязки
\node[anchor=west, inner sep=0pt] at (-0.3,-3.0) {б) моменты окна $k$, в которых вычисляются невязки};
\draw[->] (0,-3.7) -- (4*\w+0.45,-3.7) node[right] {$t$};
""" + ticks + "\n" + nodes + r"""
\node[anchor=north, lab] at (0,-3.92) {$t_k$};
\node[anchor=north, lab] at (4*\w,-3.92) {$t_k+\Delta t_k$};
\node[anchor=north west, lab, align=left] at (-0.3,-4.4)
    {\tikz[baseline=-0.1ex]\draw (0,-0.04) -- (0,0.24);\ 33 момента через равные промежутки, включая концы окна\\[3pt]
     \tikz[baseline=-0.1ex]\draw[accent, thick] (0,-0.04) -- (0,0.24);\ 30 узлов квадратурной формулы Гаусса: сгущаются
     к концам окна, где решение стыкуется с соседними окнами};
\end{tikzpicture}
"""


FIG_RESIDUALS_V2 = _fig_residuals_v2()

def _fig_train_points():
    """Точки обучения сети в осях z*–t* (26.10.2026, просьба автора: «рисунок в двух осях t/z, где показать точки, в
    которых обучается нейронная сеть, примерно как область для cPINN»; вторая редакция — показать сгущение узлов
    Гаусса к концам окна и сгущение по ζ). По коду V5 (executed_runner.py, BatchProblem и training_s): сеть
    вычисляется в центрах КО z_j = (j − 1/2)/128 — равномерно по z* — и при z* = 0 (только расход G_in) в 63 момента
    окна: 30 узлов Гаусса–Лежандра и 33 равномерных момента с концами. Штрихи на оси t* — все 63 момента в масштабе
    окна (третья редакция, просьба автора); ряды точек — их часть: каждый 4-й равномерный момент и 8 из 30 узлов
    Гаусса (номера 1, 4, 8, 11 и симметричные), так ряды не сливаются, а сгущение узлов к концам окна видно. На схеме
    16 КО. ζ = 2 ln(1 + 64z*)/ln 65 − 1 меняет не расположение точек, а вход сети: над областью — деления с равным
    шагом по ζ (ВКР, гл. 4)."""
    import numpy as np
    nz, W = 16, 8.8
    dz = W/nz
    y0, h = 0.42, 2.6                                     # k-е окно: t*_k … t*_k + Δt*_k
    top = y0 + h
    s_u = np.linspace(0, 1, 33)                            # моменты обучения V5 (executed_runner.py: training_s)
    s_g = (np.polynomial.legendre.leggauss(30)[0] + 1)/2
    rows = [(y0 + v*h, "pu") for v in s_u[::4]] + [(y0 + v*h, "pg") for v in s_g[[1, 4, 8, 11, 18, 21, 25, 28]]]
    ticks = "\n".join([rf"\draw[ink, line width=0.35pt] (-0.44,{y0 + v*h:.4f}) -- (-0.3,{y0 + v*h:.4f});" for v in s_u]
                      + [rf"\draw[accent, line width=0.35pt] (-0.3,{y0 + v*h:.4f}) -- (-0.16,{y0 + v*h:.4f});"
                         for v in s_g])
    pts = []
    for y, st in sorted(rows):
        pts += [rf"\node[{st}] at ({(j + 0.5)*dz:.3f},{y:.3f}) {{}};" for j in range(nz)]
        pts.append(rf"\node[pin] at (0,{y:.3f}) {{}};")
    faces = "\n".join(rf"\draw[black!15] ({i*dz:.3f},0) -- ({i*dz:.3f},{top:.3f});" for i in range(1, nz))
    yc = top + 0.22                                        # шкала ζ: равный шаг 1/8 по ζ, пересчитанный в z*
    zt = [(65**(k/16) - 1)/64 for k in range(17)]
    comb = "\n".join(rf"\draw[black!70] ({z*W:.4f},{yc:.3f}) -- ({z*W:.4f},{yc + 0.16:.3f});" for z in zt)
    xl = W + 0.95                                          # легенда справа
    return rf"""
\begin{{tikzpicture}}[>={{Stealth[length=1.6mm]}}, font=\footnotesize, color=ink,
    pg/.style={{circle, fill=accent, draw=white, line width=0.25pt, inner sep=0pt, minimum size=3.1pt}},
    pu/.style={{circle, fill=ink, draw=white, line width=0.25pt, inner sep=0pt, minimum size=2.9pt}},
    pin/.style={{diamond, fill=Goldenrod, draw=ink, line width=0.25pt, inner sep=0.95pt}}]
\fill[black!7] (0,0) rectangle ({W},{y0});
\fill[accent!6] (0,{y0}) rectangle ({W},{top:.3f});
{faces}
\draw (0,0) rectangle ({W},{top:.3f});
\draw[accent, very thick] (0,{y0}) -- ({W},{y0});
""" + "\n".join(pts) + rf"""
\node[anchor=west, text=accent, font=\scriptsize] at (0.12,{y0/2:.3f}) {{начальное условие окна выполняется точно}};
\node[anchor=east, text=black!60, font=\scriptsize] at ({W - 0.08},{y0/2:.3f}) {{($k$–1)-е окно}};
\draw[black!70] (0,{yc:.3f}) -- ({W},{yc:.3f});
{comb}
\node[anchor=south, inner sep=1.5pt] at (0,{yc + 0.16:.3f}) {{−1}};
\node[anchor=south, inner sep=1.5pt] at ({zt[8]*W:.4f},{yc + 0.16:.3f}) {{$0$}};
\node[anchor=south, inner sep=1.5pt] at ({W},{yc + 0.16:.3f}) {{$1$}};
\node[anchor=west] at ({W + 0.25},{yc + 0.08:.3f}) {{$\zeta$}};
\draw[->] (-0.3,0) -- (-0.3,{top + 0.14:.3f});
{ticks}
\node[anchor=east] at (-0.5,{y0 + h/2:.3f}) {{$t^*$}};
\node[anchor=east] at (-0.46,{y0}) {{$t^*_k$}};
\node[anchor=east] at (-0.46,{top:.3f}) {{$t^*_k+\Delta t^*_k$}};
\draw[->] (0,-0.3) -- ({W + 0.4},-0.3) node[right] {{$z^*$}};
\draw (0,-0.37) -- (0,-0.23) node[pos=0, below] {{$0$}};
\draw ({W},-0.37) -- ({W},-0.23) node[pos=0, below] {{$1$}};
\node[anchor=west, align=left] at ({xl:.3f},{y0 + 0.45*h:.3f})
    {{\tikz[baseline=-0.6ex]\node[pg]{{}}; узлы Гаусса (30)\\[3pt]
     \tikz[baseline=-0.6ex]\node[pu]{{}}; равномерные моменты (33)\\[3pt]
     \tikz[baseline=-0.6ex]\node[pin]{{}}; вход $z^*=0$: расход $G_{{\mathrm{{in}}}}$\\[3pt]
     \tikz[baseline=-0.6ex]\draw[black!30, line width=0.8pt] (0,-0.13) -- (0,0.13);\ \,грани КО (всего 128)\\[3pt]
     \tikz[baseline=-0.6ex]{{\draw (0,-0.15) -- (0,0.15);
         \foreach \y in {{-0.12,-0.04,0.04,0.12}} {{\draw[ink, line width=0.35pt] (-0.1,\y) -- (0,\y);}}
         \foreach \y in {{-0.14,-0.1,0.1,0.14}} {{\draw[accent, line width=0.35pt] (0,\y) -- (0.1,\y);}}}}\
     на оси $t^*$ – все 63 момента}};
\end{{tikzpicture}}
"""


FIG_TRAIN_POINTS = _fig_train_points()

# ---- рисунок контрольных объёмов для копии слайда «Численное решение модели» (15.10.2026, по просьбе автора: «более
# красивый, похожий по цветовой палитре» на рисунок невязок): та же геометрия, что у fig_residuals, точки в центрах
# объёмов не налезают на номера, над гранями — переносимые через них величины (из объёма выше по потоку)
FIG_GRID_V2 = r"""
\begin{tikzpicture}[>={Stealth[length=1.8mm]}, font=\small, color=ink,
    cvpt/.style={circle, fill=accent, inner sep=0pt, minimum size=4.6pt},
    lab/.style={font=\footnotesize, inner sep=1.5pt}]
\def\w{1.9}
\draw[thick] (-1.25,-0.9) rectangle (0,0.9);
\node[align=center, lab] at (-0.625,0) {вход-\\ная\\камера};
\draw[thick] (7*\w,-0.9) rectangle (7*\w+1.25,0.9);
\node[align=center, lab] at (7*\w+0.625,0) {выход-\\ная\\камера};
\fill[black!8] (3*\w,-0.65) rectangle (4*\w,0.65);
\fill[accent!10] (4*\w,-0.65) rectangle (5*\w,0.65);
\foreach \i/\lab in {0/1, 2/{j-1}, 3/j, 4/{j+1}, 6/N} {
    \draw (\i*\w,-0.65) rectangle (\i*\w+\w,0.65);
    \node[cvpt] at (\i*\w+\w/2,0.08) {};
    \node[anchor=north, inner sep=2pt] at (\i*\w+\w/2,0.0) {$\lab$};
}
\node[anchor=south, lab, text=accent] at (3.5*\w,0.17) {$h_j,\,G_j$};
\node at (1.5*\w,0) {$\cdots$};
\node at (5.5*\w,0) {$\cdots$};
\foreach \x/\lab in {0/{G_{\mathrm{in}},\,h_{\mathrm{in}}}, 3/{G_{j-1},\,h_{j-1}}, 4/{G_j,\,h_j}, 7/{G_N,\,h_N}} {
    \draw[->, thick] (\x*\w-0.35,1.3) -- (\x*\w+0.35,1.3);
    \node[anchor=south, lab] at (\x*\w,1.33) {$\lab$};
}
\node[anchor=north, lab] at (3*\w,-0.67) {$j-\tfrac12$};
\node[anchor=north, lab] at (4*\w,-0.67) {$j+\tfrac12$};
\foreach \x in {0.38,0.62} {\draw[->, black!55] (3*\w+\x*\w,-1.27) -- (3*\w+\x*\w,-0.7);}
\node[anchor=north, lab] at (3.5*\w,-1.25) {$q_v$};
\draw[<->, black!70] (6*\w,-0.85) -- (7*\w,-0.85) node[midway, below, lab] {$\Delta z$};
\draw[->] (0,-1.75) -- (7*\w+0.55,-1.75) node[right] {$z$};
\end{tikzpicture}
"""

# пояснение к eq_sep на слайде «Нейросетевое решение на временных окнах» (26.10.2026, просьба автора; формулировки — ВКР,
# гл. 4): слова — шрифтом слайда (Montserrat, цвет текста слайда #404040), формулы — как остальные формулы
MONT = str(HERE/"fonts") + "/"
SEP_WHERE = (r"""\definecolor{body}{HTML}{404040}\newcommand{\mt}[1]{{\fontspec{Montserrat-Regular.ttf}[Path="""
             + MONT + r"""]\color{body}#1}}\color{ink}\begin{tabular}{@{}l@{\ \ }l@{}}
    \mt{где} & $\boldsymbol\xi=\bigl(\zeta,\ \hat h_{k-1},\ \rho^*_{k-1}/2,\ \chi_{k-1}/2\bigr)$
        \mt{– вектор входов подсети координаты;}\\[1pt]
    & $\zeta=2\ln(1+64z^*)/\ln65-1$ \mt{– преобразованная координата}
    \end{tabular}""")

# Копия слайда «Нейросетевое решение при постоянной мощности» с формулами, по которым на самом деле найдены инкремент,
# период и DR (просьба автора 29.10.2026; вместо определения DR = A_{n+1}/A_n): способ полуволн — ВКР, п. 6.1,
# формула (6.1) с пояснениями; work/chapter3_rb/rb_lib.py decay_by_halfwaves (σ̂ = polyfit(t_j, ln a_j, 1), P = 2τ̄,
# DR = exp(σ̂P)); rb_analysis.py fixed_power (δ_ст = G_in/G_s − 1, анализ с 2 с).
HW_WHERE = (r"""\definecolor{body}{HTML}{404040}\newcommand{\mt}[1]{{\fontspec{Montserrat-Regular.ttf}[Path="""
            + MONT + r"""]\color{body}#1}}\color{ink}\begin{tabular}{@{}l@{\ \ }l@{}}
    \mt{где} & $j$ \mt{– номер полуволны: участка} $\delta_{\text{ст}}$ \mt{между переходами через нуль;}\\[1pt]
    & $t_j$ \mt{– момент наибольшего} $|\delta_{\text{ст}}|$ \mt{в полуволне; черта – среднее по} $j$\mt{;}\\[1pt]
    & $\bar\tau$ \mt{– средняя длительность полуволны;}\\[1pt]
    & $\hat\sigma$ \mt{– инкремент: наклон прямой, проведённой по точкам} $(t_j,\ln a_j)$\\[1pt]
    & \mt{методом наименьших квадратов}
    \end{tabular}""")

ASSETS = {
    # ---- обзор невязок: общий закон сохранения и три вида невязок
    "fig_res_pinn": RES_PINN,
    "fig_res_cpinn": RES_CPINN,
    "fig_res_lsfvp": RES_LSFVP,
    "eq_cl": formula(r"""\frac{\partial u}{\partial t}+\frac{\partial f(u)}{\partial z}=0"""),
    "eq_r_pinn": formula(r"""\begin{gathered}
        R_i=\Bigl(\frac{\partial u_\theta}{\partial t}+\frac{\partial f(u_\theta)}{\partial z}\Bigr)_{(z_i,\,t_i)},\\[2pt]
        \mathcal L_r=\frac{1}{N_r}\sum_{i=1}^{N_r}R_i^2
        \end{gathered}"""),
    "eq_r_cpinn": formula(r"""\begin{gathered}
        \mathcal L_p=\mathrm{MSE}_{u}+\mathrm{MSE}_{\mathcal F}+\mathrm{MSE}_{\mathrm{flux}}+\mathrm{MSE}_{u_{\mathrm{avg}}},\\[2pt]
        \mathrm{MSE}_{\mathrm{flux}}=\frac{1}{N_I}\sum_{i=1}^{N_I}\bigl|f(u_p)\cdot\mathbf n-f(u_{p^+})\cdot\mathbf n\bigr|^2
        \end{gathered}"""),
    "eq_r_lsfvp": formula(r"""\begin{gathered}
        R_i=\frac{du_{\theta,i}}{dt}+\frac{1}{|V_i|}\sum_{f\in\partial V_i}F_f\,n_f\,S_f,\\[2pt]
        F_f=f\bigl(p_f(z_f)\bigr),\qquad\mathcal L=\frac{1}{N_r}\sum_{i=1}^{N_r}R_i^2
        \end{gathered}"""),
    # ---- слайды «Законы сохранения»: PINN и cPINN (Jagtap et al., 2020, формулы (1), (3)); LSFVP-PINN (Zhang et al.,
    # 2026, формулы (18)–(19), (22)–(25), (29), одномерная запись в точке грани, как на рисунке автора)
    "fig_pinn_cpinn": PINN_CPINN,
    "eq8_law": formula(r"""\frac{\partial u}{\partial t}+\frac{\partial f(u)}{\partial z}=q,\qquad z\in\Omega,\quad
        t\in(0,T]"""),
    "eq8_pinn": formula(r"""R(z_i,t_i)=\Bigl(\frac{\partial u_\theta}{\partial t}+\frac{\partial f(u_\theta)}{\partial z}
        -q\Bigr)_{(z_i,\,t_i)},\qquad i=1,\dots,N_r"""),
    "eq8_cpinn_L": formula(r"""\mathcal L(\Theta_p)=W_u\,\mathrm{MSE}_{u_p}+W_{\mathcal F}\,\mathrm{MSE}_{\mathcal F_p}
        +W_I\bigl(\mathrm{MSE}_{\mathrm{flux}}+\mathrm{MSE}_{u_{\mathrm{avg}}}\bigr)"""),
    "eq8_cpinn_terms": formula(r"""\begin{aligned}
        \mathrm{MSE}_{\mathcal F_p}&=\frac{1}{N_{\mathcal F_p}}\sum_{i=1}^{N_{\mathcal F_p}}
            \bigl|\mathcal F_p(z^i,t^i)\bigr|^2,\qquad
            \mathcal F_p=\frac{\partial u_p}{\partial t}+\frac{\partial f(u_p)}{\partial z}-q,\\
        \mathrm{MSE}_{\mathrm{flux}}&=\frac{1}{N_{I_p}}\sum_{i=1}^{N_{I_p}}
            \bigl|f(u_p)\,n-f(u_{p^+})\,n\bigr|^2_{(z_I,\,t^i)},\\
        \mathrm{MSE}_{u_{\mathrm{avg}}}&=\frac{1}{N_{I_p}}\sum_{i=1}^{N_{I_p}}
            \bigl|u_p-\{\!\{u\}\!\}\bigr|^2_{(z_I,\,t^i)},\qquad\{\!\{u\}\!\}=\frac{u_p+u_{p^+}}{2}
        \end{aligned}"""),
    "eq9_balance": formula(r"""\frac{du_i}{dt}\,|V_i|+\sum_{f\in\partial V_i}F_f\,n_f\,S_f=q_i\,|V_i|"""),
    "eq9_poly": formula(r"""p_f(z)=a_0+a_1\eta+a_2\eta^2,\qquad\eta=\frac{z-z_f}{r_s}"""),
    "eq9_ls": formula(r"""\mathbf a_f=\arg\min_{\mathbf a}\sum_{k\in\Lambda_f}\omega_{fk}\bigl[p_f(z_k)-u_{\theta,k}\bigr]^2,
        \qquad\omega_{fk}=\Bigl(1-\frac{|z_k-z_f|}{r_e}\Bigr)^2"""),
    "eq9_face": formula(r"""u_f=a_0,\qquad\Bigl(\frac{\partial u}{\partial z}\Bigr)_f=\frac{a_1}{r_s},\qquad
        F_f=f(u_f)"""),
    "eq9_res": formula(r"""r_i=\frac{du_{\theta,i}}{dt}+\frac{1}{|V_i|}\sum_{f\in\partial V_i}F_f\,n_f\,S_f-q_i,\qquad
        \mathcal L_{\mathrm{phys}}(\theta)=\frac{1}{N_r}\sum_{i=1}^{N_r}r_i^2"""),
    # ---- слайд «cPINN на примере трёх подобластей»: функционал средней подобласти Ω_2 (формула (3) Jagtap et al.)
    "fig_cpinn_example": CPINN_EXAMPLE,
    "fig_cpinn_stitch": CPINN_STITCH,
    "eq_cpinn_ex": formula(r"""\begin{aligned}
        \mathcal L(\Theta_2)=\;&W_u\,\frac{1}{N_u}\sum_{i}\bigl(u_2(z^i,0)-u_0(z^i)\bigr)^2
            &&\text{начальное условие на }[z_1,z_2]\\
        +\;&W_{\mathcal F}\,\frac{1}{N_{\mathcal F}}\sum_{i}\Bigl(\frac{\partial u_2}{\partial t}
            +\frac{\partial f(u_2)}{\partial z}-q\Bigr)^2_{(z^i,\,t^i)}
            &&\text{уравнение в точках внутри }\Omega_2\\
        +\;&W_I\,\frac{1}{N_I}\Bigl[\sum_{i}\bigl(f(u_2)-f(u_1)\bigr)^2_{(z_1,\,t^i)}
            +\sum_{i}\bigl(f(u_2)-f(u_3)\bigr)^2_{(z_2,\,t^i)}\Bigr]
            &&\mathrm{MSE}_{\mathrm{flux}}:\ \text{потоки на границах}\\
        +\;&W_I\,\frac{1}{N_I}\Bigl[\sum_{i}\frac{(u_2-u_1)^2}{4}\Big|_{(z_1,\,t^i)}
            +\sum_{i}\frac{(u_2-u_3)^2}{4}\Big|_{(z_2,\,t^i)}\Bigr]
            &&\mathrm{MSE}_{u_{\mathrm{avg}}}:\ \text{разность решений на границах}
        \end{aligned}"""),
    "fig_pinn_cpinn_v2": PINN_CPINN_V2,
    "eq_cpinn_ex2": formula(r"""\begin{aligned}
        \mathcal L(\Theta_2)=\;&W_u\,\frac{1}{N_u}\sum_{i}\bigl(u_2(z^i,0)-u_0(z^i)\bigr)^2&&(1)\\
        +\;&W_{\mathcal F}\,\frac{1}{N_{\mathcal F}}\sum_{i}\Bigl(\frac{\partial u_2}{\partial t}
            +\frac{\partial f(u_2)}{\partial z}-q\Bigr)^2_{(z^i,\,t^i)}&&(2)\\
        +\;&W_I\,\frac{1}{N_I}\Bigl[\sum_{i}\bigl(f(u_2)-f(u_1)\bigr)^2_{(z_1,\,t^i)}
            +\sum_{i}\bigl(f(u_2)-f(u_3)\bigr)^2_{(z_2,\,t^i)}\Bigr]&&(3)\\
        +\;&W_I\,\frac{1}{N_I}\Bigl[\sum_{i}\frac{(u_2-u_1)^2}{4}\Big|_{(z_1,\,t^i)}
            +\sum_{i}\frac{(u_2-u_3)^2}{4}\Big|_{(z_2,\,t^i)}\Bigr]&&(4)
        \end{aligned}"""),
    # ---- рисунки отчёта
    "fig_channel": report_tikz("channel_feedback"),
    "fig_fvm_lsfvp": report_tikz("fvm_vs_lsfvp"),
    "fig_grid_fvm": report_tikz("fv_grid_fvm"),
    "fig_grid_pinn": report_tikz("fv_grid_pinn"),
    "fig_network": report_tikz("network_scheme"),
    # ---- новые схемы
    "fig_pinn_scheme": PINN_SCHEME,
    "fig_windows": WINDOWS_SCHEME,
    # ---- слайд «Математическая модель» (Ambrosini, 2011; формулы (1), (2) отчёта)
    "eq_ambrosini": formula(r"""\begin{gathered}
        \frac{\partial\rho}{\partial t}+\frac{\partial(\rho w)}{\partial z}=0,\\[2pt]
        \frac{\partial(\rho w)}{\partial t}+\frac{\partial(\rho w^2)}{\partial z}+\frac{\partial p}{\partial z}
        =-\rho g-\Bigl[\frac{\xi}{D_{\mathrm h}}+K_{\mathrm{in}}\,\delta_{\mathrm d}(z)
        +K_{\mathrm{out}}\,\delta_{\mathrm d}(z-L)\Bigr]\frac{\rho w^2}{2},\\[2pt]
        \frac{\partial(\rho h)}{\partial t}+\frac{\partial(\rho hw)}{\partial z}=q''\,\frac{\Pi_{\mathrm h}}{A}
        \end{gathered}"""),
    "eq_bc": formula(r"""p(0,t)-p(L,t)=\Delta p=\mathrm{const},\qquad h(0,t)=h_{\mathrm{in}},\qquad
        \rho=\rho(h)\Big|_{p\,=\,25\ \text{МПа}}"""),
    "eq_numbers": formula(r"""N_{\mathrm{SPC}}=\frac{\beta_{\mathrm{pc}}}{c_{p,\mathrm{pc}}}\,
        (h_{\mathrm{pc}}-h_{\mathrm{in}}),\qquad
        N_{\mathrm{TPC}}=\frac{\beta_{\mathrm{pc}}}{c_{p,\mathrm{pc}}}\,\frac{\dot Q}{G}"""),
    "eq_power": formula(r"""\dot Q(t)=\begin{cases}\dot Q_1\,\dfrac{t-t_0}{t_1-t_0}, & t_0<t\le t_1,\\[6pt]
        \dot Q_1+v_Q\,(t-t_1), & t>t_1,\end{cases}\qquad v_Q=21{,}3\ \text{Вт/с}"""),
    # ---- слайд PINN (Raissi et al., 2019; пример — уравнение Бюргерса из статьи)
    "eq_burgers": formula(r"""\frac{\partial u}{\partial t}+u\,\frac{\partial u}{\partial x}
        -\frac{0{,}01}{\pi}\,\frac{\partial^2u}{\partial x^2}=0,\qquad x\in[-1,1],\quad t\in[0,1]"""),
    "eq_burgers_res": formula(r"""f_\theta(t,x)=\frac{\partial u_\theta}{\partial t}
        +u_\theta\,\frac{\partial u_\theta}{\partial x}-\frac{0{,}01}{\pi}\,\frac{\partial^2u_\theta}{\partial x^2}"""),
    "eq_pinn_loss": formula(r"""\mathcal L(\theta)=
        \underbrace{\frac{1}{N_u}\sum_{i=1}^{N_u}\bigl|u_\theta(t_u^i,x_u^i)-u^i\bigr|^2}_{\text{начальное и граничные
        условия}}
        +\underbrace{\frac{1}{N_f}\sum_{i=1}^{N_f}\bigl|f_\theta(t_f^i,x_f^i)\bigr|^2}_{\text{уравнение в точках
        коллокации}}\ \to\ \min_\theta"""),
    # ---- слайд «длительные интервалы» (Lagaris et al., 1998; формула (3) главы 2 отчёта)
    "eq_window_simple": formula(r"""u(z,t)=u_{k-1}(z)+(t-t_k)\,N_{\theta_k}(z,t),\qquad t\in[t_k,\,t_{k+1}]"""),
    # ---- слайд о невязках (формулы (5) и LSFVP-PINN отчёта)
    "eq_res_point": formula(r"""R(z_i,t)=\frac{\partial(\rho h)}{\partial t}+\frac{\partial(\rho hw)}{\partial z}
        -q''\,\frac{\Pi_{\mathrm h}}{A}\,\Big|_{\,z=z_i}"""),
    "eq_res_fv": formula(r"""R_j=A\Delta z\,\frac{d(\rho_jh_j)}{dt}+G_{j+1/2}\,h_{j+1/2}-G_{j-1/2}\,h_{j-1/2}
        -q_vA\Delta z"""),
    "eq_res_lsfvp": formula(r"""\mathcal L_{\mathrm{phys}}(\theta)=\frac{1}{N_r}\sum_{i=1}^{N_r}
        \Bigl\|\frac{\mathrm du_{\theta,i}}{\mathrm dt}
        +\frac{1}{|V_i|}\sum_{f\in\partial V_i}\mathbf F_f\cdot\mathbf n_f\,S_f\Bigr\|^2"""),
    "eq_res_sum": formula(r"""\sum_{j=1}^{N}R_j=\frac{d}{dt}\int_0^L\!\rho hA\,dz
        +G_{\mathrm{out}}h_{\mathrm{out}}-G_{\mathrm{in}}h_{\mathrm{in}}-\dot Q"""),
    # ---- слайд «Численное решение» (формулы (5), (6), (8) отчёта)
    "eq_fv": formula(r"""\begin{aligned}
        &A\Delta z\,\frac{d\rho_j}{dt}+G_{j+1/2}-G_{j-1/2}=0,\\
        &A\Delta z\,\frac{d(\rho_jh_j)}{dt}+G_{j+1/2}h_{j+1/2}-G_{j-1/2}h_{j-1/2}=q_vA\Delta z
        \end{aligned}"""),
    "eq_momentum": formula(r"""\frac{1}{A}\,\frac{dI}{dt}=\Delta p-\bigl(\Delta p_{\text{нив}}+\Delta p_{\text{тр}}
        +\Delta p_{\text{м}}+\Delta p_{\text{уск}}\bigr),\qquad I=\int_0^L G\,dz"""),
    "eq_ode": formula(r"""\begin{gathered}
        \frac{d\mathbf U}{dt}=\mathbf F(\mathbf U,t),\qquad\mathbf U=\bigl(h_1,\dots,h_N,\ I\bigr)^{\mathsf T},\\[2pt]
        \frac{dh_j}{dt}=\frac{1}{\rho_j}\Bigl[q_v-\frac{G_{j-1}}{A}\,\frac{h_j-h_{j-1}}{\Delta z}\Bigr],\qquad
        \frac{dI}{dt}=A\bigl(\Delta p-\Delta p_{\mathrm{ch}}\bigr)
        \end{gathered}"""),
    "eq_friction": formula(r"""\xi=\frac{1}{\bigl(1{,}82\lg\mathrm{Re}-1{,}64\bigr)^2}
        \Bigl(\frac{\bar\rho}{\rho}\Bigr)^{0{,}74}"""),
    # ---- слайд о нейросетевом решении (формулы (9), (10), (11) отчёта)
    "eq_win": formula(r"""\mathbf u(z^*,t^*)=\mathbf u_{k-1}(z^*)+\Delta t^*_k\,s\,\kappa_k\,
        \mathbf c_{\theta_k}(z^*,s),\qquad s=\frac{t^*-t^*_k}{\Delta t^*_k}\in[0,1]"""),
    "eq_sep": formula(r"""c_{\theta,f}(z^*,s)=\frac{1}{\sqrt r}\sum_{m=1}^{r}a_{f,m}(\boldsymbol\xi)\,b_m(2s-1),
        \qquad f\in\{G,h\},\quad r=8"""),
    # пояснение к eq_sep (26.10.2026, просьба автора; формулировки — ВКР, гл. 4, п. о разделённой сети)
    "eq_sep_where": SEP_WHERE,
    "eq_loss": formula(r"""\mathcal L(\theta)=\frac{\mathcal L_r(\theta)}{\mathcal L_{r,\mathrm{acc}}}
        +\Bigl(\frac{e_h}{10^{-3}\,\Delta\hat h_k}\Bigr)^2
        +\Bigl(\frac{e_I}{10^{-3}\,\Delta\hat I_k}\Bigr)^2
        +\Bigl(\frac{e_G}{\varepsilon_G}\Bigr)^2"""),
    # ---- результаты
    "eq_dr": formula(r"""\mathrm{DR}=\frac{A_{n+1}}{A_n}=e^{\sigma P}"""),
    "eq_hw": formula(r"""\begin{gathered}
        \delta_{\text{ст}}(t)=G_{\mathrm{in}}(t)/G_{\mathrm s}-1,\qquad a_j=\bigl|\delta_{\text{ст}}(t_j)\bigr|,\\[2pt]
        \hat\sigma=\frac{\sum_j(t_j-\bar t)\,(\ln a_j-\overline{\ln a})}{\sum_j(t_j-\bar t)^2},\qquad
        P=2\bar\tau,\qquad \mathrm{DR}=e^{\hat\sigma P}
        \end{gathered}"""),
    "eq_hw_where": HW_WHERE,
    # копия слайда «Нейросетевое решение при увеличении мощности» (просьба автора 29.10.2026): формулы, по которым
    # найдены величины табл. 4 — δ (ВКР (6.x) ch3-delta, rb_analysis.pinn_ramp: СКО = sqrt(mean δ²) от 20 с до более
    # раннего t_on), t_on по dN_TPC/dt = 0 (ВКР ch1-ph-tempa-onset; первый максимум N_TPC после 20 с), P — среднее трёх
    # первых интервалов между максимумами N_TPC (verify_tempa.period_near_onset), местный DR = A_{k+1}/A_k (rb_local.cycles:
    # σ_k P_k = ln(A_{k+1}/A_k)), отклонения E (rb_tables, rb_local_pairs)
    # 29.10, 14:20, автор: «убери из формул СКО, E_t и E_X» — сокращённый вариант (δ, условие t_on, P, местный DR)
    "eq_ramp_short": formula(r"""\begin{gathered}
        \delta(t)=G_{\mathrm{in},\theta}(t)/G_{\mathrm{in}}(t)-1,\qquad \frac{dN_{\mathrm{TPC}}}{dt}\bigg|_{t_{\mathrm{on}}}=0,\\[3pt]
        P=\frac{t_4-t_1}{3},\qquad \mathrm{DR}_k=\frac{A_{k+1}}{A_k}
        \end{gathered}"""),
    "eq_ramp_def": formula(r"""\begin{gathered}
        \delta(t)=G_{\mathrm{in},\theta}(t)/G_{\mathrm{in}}(t)-1,\qquad \text{СКО}=\sqrt{\overline{\delta^{2}}},\\[3pt]
        \frac{dN_{\mathrm{TPC}}}{dt}\bigg|_{t_{\mathrm{on}}}=0,\qquad P=\frac{t_4-t_1}{3},\qquad
        \mathrm{DR}_k=\frac{A_{k+1}}{A_k},\\[3pt]
        E_t=t_{\mathrm{on},\theta}-t_{\mathrm{on}},\qquad E_X=\frac{X_\theta}{X}-1
        \end{gathered}"""),
    "eq_shift": formula(r"""\int_{t_{\mathrm{on}}-\Delta t}^{t_{\mathrm{on}}}\sigma(t)\,dt=\ln K_A"""),
    # ---- переработанные копии слайдов «Численное решение модели» и «PINN: невязки…» (15.10.2026; ВКР, формулы
    # (3.x) балансов, граней, импульса и нормальной формы; невязки и слагаемое функционала — п. 4.3, в размерном виде)
    "fig_residuals": FIG_RESIDUALS,
    "fig_grid_v2": FIG_GRID_V2,
    "fig_residuals_v2": FIG_RESIDUALS_V2,
    "fig_train_points": FIG_TRAIN_POINTS,
    # слайд «PINN и законы сохранения» (25.10.2026): главное слагаемое cPINN — равенство потоков на границе подобластей
    # (Jagtap и др., 2020, формула (3); как eq8_cpinn_terms, одна строка)
    "eq11_flux": formula(r"""\mathrm{MSE}_{\mathrm{flux}}=\frac{1}{N_I}\sum_{i=1}^{N_I}
        \bigl|f(u_p)\,n-f(u_{p^+})\,n\bigr|^2_{(z_I,\,t^i)}"""),
    # невязки системы в нормальной форме и согласования расходов (ВКР, п. 4.3; прил. В, формула (В.1)), в размерном виде
    "eq13_nf": formula(r"""\begin{gathered}
        \mathbf r_U=\frac{d\mathbf U}{dt}-\mathbf F(\mathbf U,t),\qquad
        \mathbf U=\bigl(h_1,\dots,h_N,\ I\bigr),\\[4pt]
        r_{G,j}=G_j-G_j(\mathbf U),\qquad j=0,\dots,N
        \end{gathered}"""),
    # ---- слайд «Опорные расчёты по программе ТЕМПА-СК» (16.10.2026): возникновение колебаний — первый локальный
    # максимум N_TPC(t), вычисляемого по мощности и расходу на входе (ВКР, п. 3.1, формулы (3.2)–(3.3))
    "eq6_onset": formula(r"""\begin{gathered}
        N_{\mathrm{TPC}}(t)=\frac{\beta_{\mathrm{pc}}}{c_{p,\mathrm{pc}}}\,\frac{\dot Q(t)}{G_{\mathrm{in}}(t)},\\[4pt]
        \frac{dN_{\mathrm{TPC}}}{dt}\bigg|_{t_{\mathrm{on}}}=0,\qquad
        \frac{d^2N_{\mathrm{TPC}}}{dt^2}\bigg|_{t_{\mathrm{on}}}<0
        \end{gathered}"""),
    "eq10_fv": formula(r"""\begin{aligned}
        &A\Delta z\,\frac{d\rho_j}{dt}+G_{j+1/2}-G_{j-1/2}=0,\\
        &A\Delta z\,\frac{d(\rho_jh_j)}{dt}+G_{j+1/2}h_{j+1/2}-G_{j-1/2}h_{j-1/2}=q_vA\Delta z,
        \end{aligned}\qquad
        \begin{gathered}\rho_j=\rho(h_j),\\[4pt]q_v=\frac{\dot Q(t)}{AL}\end{gathered}"""),
    "eq10_faces": formula(r"""G_{j+1/2}=G_j,\qquad h_{j+1/2}=h_j,\qquad G_{1/2}=G_{\mathrm{in}},\qquad
        h_{1/2}=h_{\mathrm{in}}"""),
    "eq10_mom": formula(r"""\frac{1}{A}\,\frac{dI}{dt}=\Delta p-\Delta p_{\mathrm{ch}},\qquad
        \Delta p_{\mathrm{ch}}=\Delta p_{\text{нив}}+\Delta p_{\text{тр}}+\Delta p_{\text{м}}+\Delta p_{\text{уск}},\qquad
        I=\Delta z\sum_{j=1}^{N}G_j"""),
    "eq10_ode": formula(r"""\begin{gathered}
        \frac{d\mathbf U}{dt}=\mathbf F(\mathbf U,t),\qquad\mathbf U=\bigl(h_1,\dots,h_N,\ I\bigr)^{\mathsf T},\\[2pt]
        \frac{dh_j}{dt}=\frac{1}{\rho_j}\Bigl[q_v-\frac{G_{j-1}}{A}\,\frac{h_j-h_{j-1}}{\Delta z}\Bigr],\qquad
        \frac{dI}{dt}=A\bigl(\Delta p-\Delta p_{\mathrm{ch}}\bigr),\\[2pt]
        G_j=G_{j-1}-A\Delta z\,\rho'(h_j)\,\frac{dh_j}{dt},\qquad G_0\equiv G_{\mathrm{in}},\quad h_0\equiv h_{\mathrm{in}}
        \end{gathered}"""),
    "eq11_res": formula(r"""\begin{aligned}
        R_{\mathrm m,j}&=A\Delta z\,\rho'(h_j)\,\frac{dh_j}{dt}+G_j-G_{j-1},\\
        R_{\mathrm E,j}&=A\Delta z\,\bigl[\rho_j+h_j\,\rho'(h_j)\bigr]\frac{dh_j}{dt}+G_jh_j-G_{j-1}h_{j-1}
            -q_vA\Delta z,\\
        R_{\mathrm p}&=\frac{\Delta z}{A}\sum_{j=1}^{N}\frac{dG_j}{dt}-\Delta p+\Delta p_{\mathrm{ch}}
        \end{aligned}"""),
    "eq11_lr": formula(r"""\mathcal L_r=\frac{1}{n_t}\sum_{n=1}^{n_t}\Bigl[\frac{w_{\mathrm m}}{N}\sum_{j=1}^{N}R_{\mathrm m,j}^2
        +\frac{w_{\mathrm E}}{N}\sum_{j=1}^{N}R_{\mathrm E,j}^2+w_{\mathrm p}R_{\mathrm p}^2\Bigr]_{t=t_n}"""),
}


def build(name, body):
    BUILD.mkdir(exist_ok=True)
    tex = BUILD/f"{name}.tex"
    tex.write_text(PREAMBLE + body + "\n\\end{document}\n", encoding="utf-8")
    r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=BUILD,
                       capture_output=True, text=True)
    pdf = BUILD/f"{name}.pdf"
    if r.returncode != 0 or not pdf.exists():
        log = (BUILD/f"{name}.log").read_text(encoding="utf-8", errors="replace")
        err = [l for l in log.splitlines() if l.startswith("!")][:5]
        raise SystemExit(f"{name}: ошибка XeLaTeX: {err}")
    doc = pymupdf.open(pdf)
    page = doc[0]
    w, h = page.rect.width/72, page.rect.height/72
    page.get_pixmap(dpi=DPI, alpha=True).save(OUT/f"{name}.png")
    doc.save(OUT/f"{name}.pdf")
    return w, h


def main():
    OUT.mkdir(exist_ok=True)
    sizes_file = OUT/"sizes.json"
    sizes = json.loads(sizes_file.read_text()) if sizes_file.exists() else {}
    names = sys.argv[1:] or list(ASSETS)
    for name in names:
        w, h = build(name, ASSETS[name])
        sizes[name] = [round(w, 4), round(h, 4)]
        print(f"{name}: {w:.2f} x {h:.2f} дюйма")
    sizes_file.write_text(json.dumps(sizes, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
