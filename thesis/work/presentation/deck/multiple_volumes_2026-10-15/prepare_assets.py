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
\begin{document}
'''
EQ = {
 'polynomial': r'p_f(z)=a_0+a_1\eta+a_2\eta^2,\qquad\eta=\frac{z-z_f}{r_s}',
 'fit': r'\mathbf a_f=\arg\min_{\mathbf a}\sum_{k\in\Lambda_f}\omega_{fk}\bigl[p_f(z_k)-u_{\theta,k}\bigr]^2',
 'estimates': r'u_f=a_0,\qquad\left(\frac{\partial u}{\partial z}\right)_f\approx\frac{a_1}{r_s}',
 'flux': r'\Phi_f=A F_f\approx-A\nu\frac{a_1}{r_s}\quad\text{(диффузия)}',
 'residual': r'r_i=\frac{du_{\theta,i}}{dt}+\frac{\Phi_{i,+}-\Phi_{i,-}}{|V_i|}-s_i',
 'loss': r'\mathcal L_{\mathrm{phys}}(\theta)=\frac1{N_r}\sum_{i=1}^{N_r}|r_i|^2',
 'cancellation': r'\Phi_f^{(i)}=\Phi_f^{(i+1)}\quad\Longrightarrow\quad+\Phi_f^{(i)}-\Phi_f^{(i+1)}=0',
}
for name, body in EQ.items():
 (D/f'eq_{name}.tex').write_text(PRE+'\\color{ink}$\\displaystyle '+body+'$\n\\end{document}\n')

# A schematic scalar field preserves the approved curve's shape. It is not a channel solution.
approved=json.loads((ROOT.parent/'narrative_copy_2026-10-14/assets/actual_profile.json').read_text())
z=np.array([-2.5,-1.5,-.5,.5,1.5,2.5])
u=(np.array(approved['G_kg_s'])-.051948)/(.051972-.051948)*(2.6/1.13)
weights=(1-abs(z)/3.1)**2
P=np.column_stack([np.ones(6),z,z*z])
coef=np.linalg.solve(P.T@(weights[:,None]*P), P.T@(weights*u))
xf=lambda zz:7.5+1.7*zz
yf=lambda uu:4.05+1.13*uu
t=[PRE,r'''\begin{tikzpicture}[x=1cm,y=1cm,color=ink,>=Stealth,
 every node/.style={inner sep=0pt,font=\fontsize{14}{17}\selectfont}]
\path[use as bounding box] (0,-.15) rectangle (15.3,7.7);
% MLS support is independent of the virtual-volume widths.
\fill[accent!3] (2.23,4.05) rectangle (12.77,7.45);
\draw[accent,densely dashed,line width=.7pt] (2.23,4.05)--(2.23,7.45)--(12.77,7.45)--(12.77,4.05);
\draw[<->,accent,line width=.85pt] (7.5,7.10)--(12.77,7.10);
\node[text=accent,fill=accent!3,inner sep=2pt] at (10.135,7.1) {$r_e$};
\draw[->,line width=.65pt] (1.0,4.05)--(14.45,4.05);
\draw[->,line width=.65pt] (1.0,4.05)--(1.0,7.25);
\node at (.67,7.4) {$u$};\node at (14.7,4.05) {$z$};
\draw[accent,densely dashed,line width=.75pt] (7.5,1.67)--(7.5,7.45);
''']
zz=np.linspace(-3.1,3.1,141);uu=coef[0]+coef[1]*zz+coef[2]*zz**2
t.append(r'\draw[accent,line width=1.2pt] plot coordinates {'+' '.join(f'({xf(k):.5f},{yf(v):.5f})' for k,v in zip(zz,uu))+'};')
for k,v in zip(z,u):t.append(r'\fill[ink] (%.5f,%.5f) circle (3pt);'%(xf(k),yf(v)))
for k in [-3.5,3.5]:t.append(r'\fill[muted] (%.5f,%.5f) circle (3pt);'%(xf(k),yf(coef[0]+coef[1]*k+coef[2]*k*k)))
t.append(r'\draw[accent,fill=white,line width=1.2pt] (7.5,%.5f) circle (4pt);'%yf(coef[0]))
t.append(r'''\node at (4.95,6.65) {$u_{\theta,k}$};
\node[text=accent] at (11.65,6.14) {$p_f(z)$};
\node[text=accent,fill=white,inner sep=2pt] at (9.37,4.95) {$u_f=p_f(z_f)$};
\node at (2.23,3.69) {$z_f-r_e$};\node at (12.77,3.69) {$z_f+r_e$};
% Contiguous equal intervals are an explicitly schematic 1D construction.
% The paper does not prescribe a volume geometry, and no mismatch is asserted here.
''')
labels=[r'V_{i-2}',r'V_{i-1}',r'V_i',r'V_{i+1}',r'V_{i+2}',r'V_{i+3}']
for k,lab in zip(z,labels):
 x=xf(k)
 t.append(r'\fill[%s] (%.5f,1.67) rectangle (%.5f,3.00);'%('accent!8' if abs(k)==.5 else 'black!3',x-.85,x+.85))
 t.append(r'\draw[ink,dashed,line width=.65pt] (%.5f,1.67) rectangle (%.5f,3.00);'%(x-.85,x+.85))
 t.append(r'\node at (%.5f,2.71) {$%s$};'%(x,lab))
t.append(r'''\draw[->,line width=.65pt] (.95,2.15)--(14.45,2.15);
\node at (14.7,2.15) {$z$};
\draw[accent,line width=1.8pt] (7.5,1.67)--(7.5,3.00);
''')
for k in [-3.5,-2.5,-1.5,-.5,.5,1.5,2.5,3.5]:
 t.append(r'\fill[%s] (%.5f,2.15) circle (2.9pt);'%('muted' if abs(k)>3.1 else 'ink',xf(k)))
t.append(r'''\draw[accent,fill=white,line width=1.1pt] (7.5,2.15) circle (3.8pt);
\node at (6.65,1.32) {$z_i$};\node at (8.35,1.32) {$z_{i+1}$};
\node[text=accent] at (7.5,3.26) {$f,\ z_f$};
% Links identify terms in equations, not directions of physical fluid motion.
\draw[->,accent,line width=.7pt] (7.43,1.63)--(7.05,.76)--(6.45,.76);
\draw[->,accent,line width=.7pt] (7.57,1.63)--(7.95,.76)--(8.55,.76);
\node[text=accent,anchor=east] at (6.27,.76) {$+\Phi_f^{(i)}$};
\node[text=accent,anchor=west] at (8.73,.76) {$-\Phi_f^{(i+1)}$};
\node[font=\fontsize{12}{15}\selectfont] at (7.5,.15) {вклады одной грани в два соседних баланса};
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
