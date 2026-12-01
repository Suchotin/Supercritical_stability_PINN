from pathlib import Path
import subprocess,json,numpy as np
from pypdf import PdfReader
ROOT=Path(__file__).resolve().parent
D=ROOT/'assets'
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
'polynomial':r'p_f(z)=a_0+a_1\eta+a_2\eta^2,\qquad \eta=\dfrac{z-z_f}{r_s}',
'fit':r'\mathbf a_f=\arg\min_{\mathbf a}\sum_{k\in\Lambda_f}\omega_{fk}\bigl[p_f(z_k)-u_{\theta,k}\bigr]^2',
'estimates':r'u_f\approx a_0,\qquad \left(\dfrac{\partial u}{\partial z}\right)_f\approx\dfrac{a_1}{r_s}',
'diffusion':r'F_f=-\nu\left(\dfrac{\partial u}{\partial z}\right)_f\approx-\nu\dfrac{a_1}{r_s}',
'residual':r'r_i=\dfrac{du_{\theta,i}}{dt}+\dfrac1{|V_i|}\sum_{f\in\partial V_i}\mathbf F_f\!\cdot\!\mathbf n_f S_f',
'loss':r'\mathcal L_{\mathrm{phys}}(\theta)=N_r^{-1}\!\sum\nolimits_{i=1}^{N_r}\|r_i\|^2',
}
for name,body in EQ.items():
 (D/f'eq_{name}.tex').write_text(PRE+body+'$\n\\end{document}\n')
pre=(ROOT.parent/'pinn_flow_structure_2026-10-14/assets/plot_reconstruction.tex').read_text().split('\\begin{tikzpicture}')[0]
# Preserve the previously approved curve shape; normalized u is illustrative, not a result from Zhang.
approved=json.loads((ROOT.parent/'narrative_copy_2026-10-14/assets/actual_profile.json').read_text())
z=np.array([-2.5,-1.5,-.5,.5,1.5,2.5]);u=(np.array(approved['G_kg_s'])-.051948)/(.051972-.051948)*(3.2/1.13)
w=(1-abs(z)/3.1)**2;P=np.column_stack([np.ones(6),z,z*z]);a=np.linalg.solve(P.T@(w[:,None]*P),P.T@(w*u))
x=lambda zz:7.3+1.5*zz
y=lambda uu:3.15+1.13*uu
T=[pre,r'''\begin{tikzpicture}[x=1cm,y=1cm,color=ink,>=Stealth,
 every node/.style={inner sep=0pt,font=\fontsize{14}{17}\selectfont}]
\path[use as bounding box] (0,-.15) rectangle (15,7.5);
\fill[accent!3] (2.65,3.15) rectangle (11.95,7.14);
\draw[accent,densely dashed,line width=.7pt] (2.65,3.15)--(2.65,7.14)--(11.95,7.14)--(11.95,3.15);
\draw[<->,accent,line width=.7pt] (7.3,6.78)--(11.95,6.78);
\node[text=accent,fill=accent!3,inner sep=2pt] at (9.625,6.78) {$r_e$};
\draw[->,line width=.65pt] (1.0,3.15)--(14.25,3.15);
\draw[->,line width=.65pt] (1.0,3.15)--(1.0,7.0);
\node at (.7,7.24) {$u$};
\node at (14.5,3.15) {$z$};
\draw[accent,densely dashed,line width=.7pt] (7.3,1.05)--(7.3,7.14);
''']
zz=np.linspace(-3.1,3.1,121);uu=a[0]+a[1]*zz+a[2]*zz**2
coords=' '.join(f'({x(k):.6f},{y(v):.6f})' for k,v in zip(zz,uu))
T.append(r'\draw[accent,line width=1.15pt] plot coordinates {'+coords+'};')
for k,v in zip(z,u):T.append(r'\fill[ink] (%.6f,%.6f) circle (3.1pt);'%(x(k),y(v)))
for k in (-3.5,3.5):T.append(r'\fill[muted] (%.6f,%.6f) circle (3.1pt);'%(x(k),y(a[0]+a[1]*k+a[2]*k*k)))
T.append(r'\draw[accent,fill=white,line width=1.2pt] (7.3,%.6f) circle (4pt);'%y(a[0]))
T.append(r'''\node[text=accent] at (10.65,5.58) {$p_f(z)$};
\node at (4.65,6.17) {$u_{\theta,k}$};
\node[text=accent,fill=white,inner sep=2pt] at (8.8,4.45) {$u_f=p_f(z_f)=a_0$};
\node at (2.65,2.79) {$z_f-r_e$};
\node at (11.95,2.79) {$z_f+r_e$};
% Only V_i is shown. Its schematic geometry is not attributed to a specific construction in Zhang.
\fill[black!7] (5.8,1.05) rectangle (7.3,2.36);
\draw[ink,dashed,line width=.7pt] (5.8,1.05) rectangle (7.3,2.36);
\draw[accent,line width=1.5pt] (7.3,1.05)--(7.3,2.36);
\node at (6.55,2.06) {$V_i$};
\draw[->,ink,line width=.6pt] (.9,1.59)--(14.25,1.59);
\node at (14.5,1.59) {$z$};
''')
for k in (-3.5,-2.5,-1.5,-.5,.5,1.5,2.5,3.5):T.append(r'\fill[%s] (%.6f,1.59) circle (2.8pt);'%('muted' if abs(k)>3.1 else 'ink',x(k)))
T.append(r'''\draw[ink,fill=white,line width=.8pt] (5.8,1.59) circle (3pt);
\draw[accent,fill=white,line width=1pt] (7.3,1.59) circle (3.5pt);
\draw[->,accent,line width=1.15pt] (7.52,2.08)--(9.08,2.08);
\node[text=accent,anchor=west,font=\fontsize{13}{16}\selectfont] at (9.24,2.08) {$\mathbf F_f\cdot\mathbf n_fS_f$};
\node at (6.55,.68) {$z_i$};
\node[text=accent] at (7.58,.68) {$z_f$};
\fill[ink] (.55,.02) circle (2.7pt);
\node[anchor=west,font=\fontsize{12}{14}\selectfont] at (.84,.02) {значения сети};
\draw[accent,line width=1.1pt] (5.03,.02)--(5.65,.02);
\node[anchor=west,font=\fontsize{12}{14}\selectfont] at (5.86,.02) {полином МНК};
\draw[accent,fill=white,line width=1pt] (10.0,.02) circle (3pt);
\node[anchor=west,font=\fontsize{12}{14}\selectfont] at (10.3,.02) {оценка на грани};
\end{tikzpicture}
\end{document}
''')
(D/'reconstruction.tex').write_text('\n'.join(T))
dims={}
for tex in sorted(D.glob('*.tex')):
 r=subprocess.run(['/Library/TeX/texbin/xelatex','-interaction=nonstopmode','-halt-on-error',tex.name],cwd=D,capture_output=True,text=True)
 if r.returncode:raise RuntimeError(tex.name+'\n'+r.stdout[-5000:])
 pdf=tex.with_suffix('.pdf');p=PdfReader(pdf).pages[0];dims[tex.stem]=[float(p.mediabox.width)/72,float(p.mediabox.height)/72]
 subprocess.run(['/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm','-png','-singlefile','-r','400',str(pdf),str(tex.with_suffix(''))],check=True,capture_output=True)
(D/'sizes.json').write_text(json.dumps(dims,indent=2))
(D/'schematic-data.json').write_text(json.dumps({'purpose':'Previously approved curve shape, rescaled as a schematic field u for Type-B; not numerical data from Zhang.','z':z.tolist(),'u':u.tolist(),'coefficients':a.tolist()},indent=2))
print(json.dumps(dims))
