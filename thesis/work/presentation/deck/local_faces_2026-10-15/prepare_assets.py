from pathlib import Path
import json, subprocess
import numpy as np
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
D = ROOT / 'assets'
PRE = r'''\documentclass[12pt,border=1.5pt]{standalone}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\usepackage{unicode-math}
\setmathfont{Cambria.ttc}[Path=/Applications/Microsoft Word.app/Contents/Resources/DFonts/,FontIndex=1]
\usepackage[main=russian,english]{babel}
\usepackage{amsmath,xcolor,tikz}
\usetikzlibrary{arrows.meta}
\definecolor{ink}{HTML}{262626}
\definecolor{accent}{HTML}{0055BB}
\definecolor{muted}{HTML}{9B9B9B}
\definecolor{second}{HTML}{C87500}
\begin{document}
'''
EQ = {
 'polynomial': r'p_f(z)=a_0+a_1\eta+a_2\eta^2,\qquad\eta=\frac{z-z_f}{r_s}',
 'fit': r'\mathbf a_f=\arg\min_{\mathbf a}\sum_{k\in\Lambda_f}\omega_{fk}\bigl[p_f(z_k)-u_{\theta,k}\bigr]^2',
 'estimates': r'u_f=a_0,\qquad\left(\frac{\partial u}{\partial z}\right)_f\approx\frac{a_1}{r_s}',
 'flux': r'F_f\approx-\nu\frac{a_1}{r_s}\quad\text{(пример диффузии)}',
 'residual': r'r_i=\frac{du_{\theta,i}}{dt}+\frac1{|V_i|}\sum_{f\in\partial V_i}\mathbf F_f\!\cdot\!\mathbf n_f S_f-s_i',
 'loss': r'\mathcal L_{\mathrm{phys}}(\theta)=N_r^{-1}\sum\nolimits_{i=1}^{N_r}|r_i|^2',
}
for name, body in EQ.items():
 (D/f'eq_{name}.tex').write_text(PRE+'\\color{ink}$\\displaystyle '+body+'$\n\\end{document}\n')

# Local faces are shown separately; no tessellation or shared interface is asserted.
approved=json.loads((ROOT.parent/'narrative_copy_2026-10-14/assets/actual_profile.json').read_text())
z=np.array([-3.5,-2.5,-1.5,-.5,.5,1.5,2.5,3.5])
u6=(np.array(approved['G_kg_s'])-.051948)/(.051972-.051948)*2.1
base=np.polyfit(z[1:-1],u6,2)
u=np.r_[np.polyval(base,z[0]),u6,np.polyval(base,z[-1])]
xf=lambda zz:7.5+1.7*zz
yf=lambda uu:4.7+uu
faces=[(-.8,'accent','i'),(-.1,'second','j')]
coeffs={}
for f,color,name in faces:
 eta=z-f;w=np.maximum(1-np.abs(eta)/2.4,0)**2;P=np.column_stack([np.ones(len(z)),eta,eta**2])
 coeffs[name]=np.linalg.solve(P.T@(w[:,None]*P),P.T@(w*u))
t=[PRE,r'''\begin{tikzpicture}[x=1cm,y=1cm,color=ink,>=Stealth,
 every node/.style={inner sep=0pt,font=\fontsize{14}{17}\selectfont}]
\path[use as bounding box] (0,-.08) rectangle (15.3,8.45);
\draw[->,line width=.65pt] (1,4.7)--(14.5,4.7);
\draw[->,line width=.65pt] (1,4.7)--(1,7.7);

\node at (.65,7.9) {$u$};
\node at (14.75,4.7) {$z$};
''']
for f,color,name in faces:
 x=xf(f);left=xf(f-2.4);right=xf(f+2.4);top=8.15 if name=='i' else 7.73
 t.append(r'\draw[%s,densely dashed,line width=.65pt] (%.5f,4.7)--(%.5f,%.5f)--(%.5f,%.5f)--(%.5f,4.7);'%(color,left,left,top,right,top,right))
 t.append(r'\draw[<->,%s,line width=.8pt] (%.5f,%.5f)--(%.5f,%.5f);'%(color,x,top-.08,right,top-.08))
 t.append(r'\node[text=%s,fill=white,inner sep=1.5pt,font=\fontsize{12}{15}\selectfont] at (%.5f,%.5f) {$r_e$};'%(color,(x+right)/2,top-.08))
 a=coeffs[name];zz=np.linspace(f-2.4,f+2.4,121);vv=zz-f;uu=a[0]+a[1]*vv+a[2]*vv**2
 t.append(r'\draw[%s,%s,line width=1.1pt] plot coordinates {'%(color,'solid' if name=='i' else 'densely dashed')+' '.join(f'({xf(k):.5f},{yf(v):.5f})' for k,v in zip(zz,uu))+'};')
 t.append(r'\draw[%s,fill=white,line width=1.2pt] (%.5f,%.5f) circle (4pt);'%(color,x,yf(a[0])))
 t.append(r'\draw[%s,densely dashed,line width=.7pt] (%.5f,%.5f)--(%.5f,%.5f);'%(color,x,3.2 if name=='i' else 1.95,x,top))
for zz,uu in zip(z,u):t.append(r'\fill[%s] (%.5f,%.5f) circle (2.9pt);'%('muted' if abs(zz)>3 else 'ink',xf(zz),yf(uu)))
t.append(r'''
\node at (4.5,7.12) {$u_{\theta,k}$};

\node[text=accent,fill=white,inner sep=1pt] at (4.02,5.3) {$p_{f_i}(z)$};

\node[text=second,fill=white,inner sep=1pt] at (10.7,5.3) {$p_{f_j}(z)$};
% Vertical separation is typographical, not a second spatial coordinate.
\fill[accent!7] (3.76,3.2) rectangle (6.14,4.05);
\draw[ink,dashed,line width=.75pt] (3.76,3.2) rectangle (6.14,4.05);
\draw[accent,line width=1.7pt] (6.14,3.2)--(6.14,4.05);
\fill[ink] (4.95,3.62) circle (3pt);

\node at (4.35,3.8) {$V_i$};
\node at (4.95,2.98) {$z_i$};
\draw[accent,fill=white,line width=1.1pt] (6.14,3.62) circle (3.6pt);

\node[text=accent] at (6.14,4.29) {$f_i$};
\draw[->,accent,line width=1pt] (6.3,3.62)--(7.18,3.62);

\node[text=accent,fill=white,inner sep=1pt] at (7.6,3.62) {$n_{f_i}$};
\fill[second!7] (7.33,1.95) rectangle (9.37,2.8);
\draw[ink,dashed,line width=.75pt] (7.33,1.95) rectangle (9.37,2.8);
\draw[second,line width=1.7pt] (7.33,1.95)--(7.33,2.8);
\fill[ink] (8.35,2.37) circle (3pt);

\node at (8.95,2.56) {$V_j$};
\node at (8.35,1.73) {$z_j$};
\draw[second,fill=white,line width=1.1pt] (7.33,2.37) circle (3.6pt);

\node[text=second] at (7.33,3.04) {$f_j$};
\draw[->,second,line width=1pt] (7.15,2.37)--(6.22,2.37);

\node[text=second] at (5.76,2.37) {$n_{f_j}$};
\fill[black!4] (10.56,.7) rectangle (12.94,1.55);
\draw[ink,dashed,line width=.75pt] (10.56,.7) rectangle (12.94,1.55);
\fill[ink] (11.75,1.12) circle (3pt);

\node at (11.1,1.32) {$V_k$};
\node at (11.75,.48) {$z_k$};
\draw[->,line width=.6pt] (13.2,.95)--(14.5,.95);

\node at (14.75,.95) {$z$};

\node[font=\fontsize{11}{14}\selectfont] at (7.5,.07) {Объёмы разнесены по вертикали для наглядности};
\end{tikzpicture}
\end{document}
''')
(D/'multiple_volumes.tex').write_text('\n'.join(t))
dims={}
for tex in sorted(D.glob('*.tex')):
 result=subprocess.run(['/Library/TeX/texbin/xelatex','-interaction=nonstopmode','-halt-on-error',tex.name],cwd=D,capture_output=True,text=True)
 if result.returncode:raise RuntimeError(tex.name+'\n'+result.stdout[-6000:])
 pdf=tex.with_suffix('.pdf');pg=PdfReader(pdf).pages[0]
 dims[tex.stem]=[float(pg.mediabox.width)/72,float(pg.mediabox.height)/72]
 subprocess.run(['/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm','-png','-singlefile','-r','400',str(pdf),str(tex.with_suffix(''))],check=True,capture_output=True)
(D/'sizes.json').write_text(json.dumps(dims,indent=2))
print(json.dumps(dims))
