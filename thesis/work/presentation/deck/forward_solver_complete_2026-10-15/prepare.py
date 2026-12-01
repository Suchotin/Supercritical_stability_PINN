from pathlib import Path
import subprocess,json
from pypdf import PdfReader
ROOT=Path(__file__).resolve().parent;D=ROOT/'assets'
PRE=r'''\documentclass[12pt,border=1.5pt]{standalone}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\usepackage{unicode-math}
\setmathfont{Cambria.ttc}[Path=/Applications/Microsoft Word.app/Contents/Resources/DFonts/,FontIndex=1]
\usepackage[main=russian,english]{babel}
\usepackage{amsmath,xcolor}
\definecolor{ink}{HTML}{262626}
\begin{document}
\color{ink}$\displaystyle
'''
EQ={
'definitions':r'G>0,\quad \Delta z=\frac LN,\quad q_v(t)=\frac{\dot Q(t)}{AL},\quad \rho_j=\rho(h_j;p_0),\quad \chi_j=\left.\frac{\partial\rho}{\partial h}\right|_{p_0,h_j},\quad p_0=25\ \text{МПа}',
'faces':r'''\begin{aligned}
G_{j-1/2}&=G_{j-1},&h_{j-1/2}&=h_{j-1},\\[2pt]
G_{j+1/2}&=G_j,&h_{j+1/2}&=h_j,\\[2pt]
G_0&=G_{\rm in},\quad h_0=h_{\rm in},&G_N&=G_{\rm out},\quad h_N=h_{\rm out}.
\end{aligned}''',
'balances':r'''\begin{aligned}
A\Delta z\,\frac{d\rho_j}{dt}+G_{j+1/2}-G_{j-1/2}&=0,\\[5pt]
A\Delta z\,\frac{d(\rho_jh_j)}{dt}+G_{j+1/2}h_{j+1/2}-G_{j-1/2}h_{j-1/2}&=q_vA\Delta z.
\end{aligned}''',
'coefficients':r'c_j=1+\frac{\chi_j}{\rho_j}(h_j-h_{j-1}),\qquad d_j=-\frac{\chi_j}{\rho_j}q_vA\Delta z',
'recurrence':r'''\begin{aligned}
a_0&=1,\quad b_0=0,\\
a_j&=c_ja_{j-1},\qquad b_j=c_jb_{j-1}+d_j.
\end{aligned}''',
'flows':r'''\begin{aligned}
G_0&=\frac{I/\Delta z-\sum\nolimits_{j=1}^{N}b_j}{\sum\nolimits_{j=1}^{N}a_j},\qquad G_j=a_jG_0+b_j,\\[4pt]
I&=\Delta z\sum\nolimits_{j=1}^{N}G_j,\qquad \sum\nolimits_{j=1}^{N}a_j\ne0.
\end{aligned}''',
'state':r'\mathbf U=(h_1,\ldots,h_N,I)^{\mathsf T},\qquad \mathbf U(0)=\mathbf U_0',
'ode':r'''\begin{aligned}
\frac{dh_j}{dt}&=\frac1{\rho_j}\left[q_v-\frac{G_{j-1}(h_j-h_{j-1})}{A\Delta z}\right],\\[5pt]
\frac{dI}{dt}&=A\bigl(\Delta p-\Delta p_{\rm ch}\bigr).
\end{aligned}''',
'pressure':r'''\begin{aligned}
\Delta p_{\rm ch}={}&g\Delta z\sum\nolimits_{j=1}^{N}\rho_j
+\frac{\Delta z}{2A^2D_h}\sum\nolimits_{j=1}^{N}\frac{\xi_jG_j^2}{\rho_j}\\[3pt]
&+\frac1{A^2}\left[\frac{(K_{\rm in}+1)G_0^2}{2\rho_{\rm in}}+
\frac{(K_{\rm out}-1)G_N^2}{2\rho_N}+\frac{G_N^2}{\rho_N}-\frac{G_0^2}{\rho_{\rm in}}\right].
\end{aligned}''',
'friction':r'''\xi_j=\frac{(\bar\rho_j/\rho_j)^{0.74}}{(1.82\lg\mathrm{Re}_j-1.64)^2},\qquad \mathrm{Re}_j=\frac{G_jD_h}{A\mu_j}''',
}
for name,body in EQ.items():(D/f'eq_{name}.tex').write_text(PRE+body+'$\n\\end{document}\n')
figure=r'''\documentclass[border=2pt]{standalone}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\usepackage{unicode-math}
\setmathfont{Cambria.ttc}[Path=/Applications/Microsoft Word.app/Contents/Resources/DFonts/,FontIndex=1]
\usepackage[main=russian,english]{babel}
\usepackage{tikz}
\usetikzlibrary{arrows.meta}
\definecolor{ink}{HTML}{262626}
\definecolor{blue}{HTML}{0055BB}
\definecolor{cyan}{HTML}{00BBEE}
\definecolor{orange}{HTML}{FF5000}
\begin{document}
\begin{tikzpicture}[x=1cm,y=1cm,>=Stealth,
 every node/.style={inner sep=0pt,font=\fontsize{12}{14}\selectfont},line width=.7pt,color=ink]
\path[use as bounding box] (-.5,-1.3) rectangle (17.1,3.7);
% Constant-area channel, partitioned into fixed control volumes.
\fill[blue!3] (1.2,1) rectangle (3.0,2.3);
\fill[blue!4] (5.2,1) rectangle (7.2,2.3);
\fill[blue!15] (7.2,1) rectangle (9.2,2.3);
\fill[cyan!7] (9.2,1) rectangle (11.2,2.3);
\fill[blue!3] (13.4,1) rectangle (15.2,2.3);
\foreach \l/\r in {1.2/3.0,5.2/7.2,7.2/9.2,9.2/11.2,13.4/15.2}
 {\draw[black!45] (\l,1) rectangle (\r,2.3);}
\draw[blue,line width=1.2pt] (7.2,1)--(7.2,2.3);
\draw[blue,line width=1.2pt] (9.2,1)--(9.2,2.3);
\filldraw[fill=blue!4,draw=blue,line width=.85pt] (-.4,.7) rectangle (1.2,2.6);
\filldraw[fill=blue!4,draw=blue,line width=.85pt] (15.2,.7) rectangle (16.8,2.6);
\node[align=center,text=blue,font=\fontsize{10}{12}\selectfont] at (.4,1.65) {Входная\\камера};
\node[align=center,text=blue,font=\fontsize{10}{12}\selectfont] at (16.0,1.65) {Выходная\\камера};
\foreach \x/\lab in {2.1/1,6.2/{j-1},8.2/j,10.2/{j+1},14.3/N}
 {\fill[blue] (\x,1.61) circle (2.3pt);\node at (\x,1.23) {$\lab$};}
\node[text=blue] at (8.2,2.02) {$h_j,\;G_j$};
\node at (4.1,1.65) {$\cdots$};\node at (12.3,1.65) {$\cdots$};
% Signed-positive axial fluxes; their face locations are explicit.
\foreach \x/\lab in {1.2/{G_{\rm in}},7.2/{G_{j-1/2}},9.2/{G_{j+1/2}},15.2/{G_{\rm out}}}
 {\draw[->,blue,line width=1pt] ({\x-.43},2.68)--({\x+.43},2.68);
 \node[text=blue] at (\x,3.13) {$\lab$};}
\node[text=blue,font=\fontsize{11}{13}\selectfont] at (.4,.34) {$h_{\rm in}$};
\node[text=blue,font=\fontsize{11}{13}\selectfont] at (16.0,.34) {$h_{\rm out}$};
\node at (6.86,.64) {$j-\tfrac12$};
\node at (9.56,.64) {$j+\tfrac12$};
\draw[->,orange,line width=1pt] (7.85,.02)--(7.85,.92);
\draw[->,orange,line width=1pt] (8.55,.02)--(8.55,.92);
\node[text=orange] at (8.2,-.22) {$q_v$};
\draw[<->,black!65] (13.4,.45)--(15.2,.45);
\node at (14.3,.16) {$\Delta z$};
\draw[->,black!65,line width=.7pt] (1.25,-.82)--(15.4,-.82);
\node at (15.64,-.82) {$z$};
\end{tikzpicture}
\end{document}
'''
(D/'grid.tex').write_text(figure)
dims={}
for tex in sorted(D.glob('*.tex')):
 r=subprocess.run(['/Library/TeX/texbin/xelatex','-interaction=nonstopmode','-halt-on-error',tex.name],cwd=D,capture_output=True,text=True)
 if r.returncode:raise RuntimeError(tex.name+'\n'+r.stdout[-4000:])
 pdf=tex.with_suffix('.pdf');p=PdfReader(pdf).pages[0];dims[tex.stem]=[float(p.mediabox.width)/72,float(p.mediabox.height)/72]
 subprocess.run(['/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm','-png','-singlefile','-r','400',str(pdf),str(tex.with_suffix(''))],check=True,capture_output=True)
(D/'sizes.json').write_text(json.dumps(dims,indent=2));print(json.dumps(dims))
