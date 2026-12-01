from pathlib import Path
import subprocess, json
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent
ASSETS=ROOT/'assets'
PREAMBLE=r'''\documentclass[12pt,border=1.5pt]{standalone}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\usepackage[main=russian,english]{babel}
\usepackage{amsmath,amssymb}
\usepackage{xcolor}
\definecolor{ink}{HTML}{1E1E1E}
\begin{document}
\color{ink}$\displaystyle
'''
EQ={
'paper_loss':r'''\mathcal L_{\mathrm{phys}}(\theta)=\frac1{N_r}\sum_{i=1}^{N_r}\left\|\underbrace{\frac{du_{\theta,i}}{dt}+\frac1{|V_i|}\sum_{f\in\partial V_i}\mathbf F_f\!\cdot\!\mathbf n_f S_f}_{r_i\,:\;\text{невязка баланса}}\right\|^2''',
'energy_residual':r'''r_j=\frac{d(\rho_jh_j)}{dt}+\frac{\Phi_{j+1/2}-\Phi_{j-1/2}}{A\Delta z}-q_v''',
'energy_map':r'''u=\rho h,\qquad\Phi_f=G_fh_f,\qquad r_j=\frac{R_j}{A\Delta z}''',
}
dimensions={}
for name,body in EQ.items():
    tex=ASSETS/f'eq_{name}.tex'
    tex.write_text(PREAMBLE+body+'$\n\\end{document}\n')
    result=subprocess.run(['/Library/TeX/texbin/xelatex','-interaction=nonstopmode','-halt-on-error',tex.name],cwd=ASSETS,capture_output=True,text=True)
    if result.returncode: raise RuntimeError(result.stdout[-4000:])
    pdf=tex.with_suffix('.pdf')
    page=PdfReader(pdf).pages[0]
    dimensions[name]=[float(page.mediabox.width)/72,float(page.mediabox.height)/72]
    subprocess.run(['/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm','-png','-singlefile','-r','400',str(pdf),str(ASSETS/f'eq_{name}')],check=True,capture_output=True)
(ASSETS/'equation-sizes.json').write_text(json.dumps(dimensions,indent=2))
print(json.dumps(dimensions))
