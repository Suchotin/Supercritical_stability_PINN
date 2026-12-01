from pathlib import Path
from zipfile import ZipFile
from lxml import etree as E
import shutil, subprocess, json, posixpath
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent
ASSETS=ROOT/'assets'; ASSETS.mkdir(exist_ok=True)
SOURCE=ROOT.parents[1]/'Prezentatsiya_VKR.pptx'
shutil.copy2(SOURCE,ROOT/'source-original.pptx')
node_modules=ROOT/'node_modules'
if not node_modules.exists(): node_modules.symlink_to('/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules',target_is_directory=True)

PRE=r'''\documentclass[12pt,border=1.2pt]{standalone}
\usepackage{fontspec}\setmainfont{Times New Roman}
\usepackage{amsmath,amssymb,xcolor}
\definecolor{ink}{HTML}{252525}
\begin{document}\color{ink}$\displaystyle
'''
EQ={
'data':r'''V=A\Delta z,\quad \Delta z=L/N,\quad \rho_j=\rho(h_j),\quad\chi_j=\rho'(h_j)''',
'boundary':r'''h_0=h_{\mathrm L}(t),\quad h_{N+1}=h_{\mathrm R}(t),\quad q_v=\frac{\dot Q(t)}{AL}''',
'upwind':r'''h^{\mathrm{up}}_{k+1/2}=\begin{cases}h_k,&G_{k+1/2}\geq0,\\h_{k+1},&G_{k+1/2}<0,\end{cases}\qquad\Phi_{k+1/2}=G_{k+1/2}h^{\mathrm{up}}_{k+1/2},\quad k=0,\ldots,N''',
'face':r'''\bar G_j=\frac{G_{j-1/2}+G_{j+1/2}}{2},\qquad \rho^{\mathrm b}_{0}=\rho(h^{\mathrm{up}}_{1/2}),\quad\rho^{\mathrm b}_{N}=\rho(h^{\mathrm{up}}_{N+1/2})''',
'psi':r'''\Psi_j=\frac{q_vV-\Phi_{j+1/2}+\Phi_{j-1/2}+h_j(G_{j+1/2}-G_{j-1/2})}{\rho_jV}''',
'dynamics':r'''\dot h_j=\Psi_j,\qquad\dot I=A\bigl[\Delta p(t)-\Delta p_{\mathrm{ch}}\bigr]''',
'constraints':r'''\begin{aligned}G_{j+1/2}-G_{j-1/2}+V\chi_j\Psi_j&=0,\quad j=1,\ldots,N,\\[7pt]I-\Delta z\sum\nolimits_{j=1}^{N}\bar G_j&=0.\end{aligned}''',
'pressure':r'''\Delta p_{\mathrm{ch}}=g\Delta z\sum\nolimits_{j=1}^{N}\rho_j
+\frac{\Delta z}{2D_h A^2}\sum\nolimits_{j=1}^{N}\frac{\xi_j\bar G_j|\bar G_j|}{\rho_j}
+\frac{K_0^{\mathrm{dir}}G_{1/2}|G_{1/2}|-G_{1/2}^2}{2A^2\rho_0^{\mathrm b}}
+\frac{K_N^{\mathrm{dir}}G_{N+1/2}|G_{N+1/2}|+G_{N+1/2}^2}{2A^2\rho_N^{\mathrm b}}''',
}
dims={}
for name,body in EQ.items():
    tex=ASSETS/f'{name}.tex'; tex.write_text(PRE+body+'$\n\\end{document}\n')
    cp=subprocess.run(['/Library/TeX/texbin/xelatex','-interaction=nonstopmode','-halt-on-error',tex.name],cwd=ASSETS,capture_output=True,text=True)
    if cp.returncode: raise RuntimeError(cp.stdout[-4000:])
    pdf=tex.with_suffix('.pdf'); page=PdfReader(pdf).pages[0]
    dims[name]=[float(page.mediabox.width)/72,float(page.mediabox.height)/72]
    subprocess.run(['/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm','-png','-singlefile','-r','400',str(pdf),str(ASSETS/name)],check=True,capture_output=True)
(ASSETS/'sizes.json').write_text(json.dumps(dims,indent=2))
print('Prepared source copy and',len(EQ),'equations')
