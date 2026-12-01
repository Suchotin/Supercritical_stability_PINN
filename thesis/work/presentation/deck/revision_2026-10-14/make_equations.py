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
EQUATIONS={
 'eq_res_point':r'''R(z_i,t)=\left[\frac{\partial(\rho h)}{\partial t}+\frac{\partial(\rho hw)}{\partial z}-q''\frac{\Pi_{\mathrm h}}{A}\right]_{z=z_i}''',
 'eq_res_fv':r'''R_j=A\Delta z\frac{d(\rho_jh_j)}{dt}+G_{j+1/2}h_{j+1/2}-G_{j-1/2}h_{j-1/2}-q_vA\Delta z''',
 'eq_source':r'''q_v=\frac{q''\Pi_{\mathrm h}}{A},\qquad\dot Q=q_vAL\quad\text{(равномерный нагрев)}''',
 'eq_res_sum':r'''\sum_{j=1}^{N}R_j=\frac{d}{dt}\left(A\Delta z\sum_{j=1}^{N}\rho_jh_j\right)+G_{\mathrm{out}}h_{\mathrm{out}}-G_{\mathrm{in}}h_{\mathrm{in}}-\dot Q''',
 'eq_res_lsfvp':r'''\mathcal L_{\mathrm{phys}}(\theta)=\frac{1}{N_r}\sum_{i=1}^{N_r}\left\|\frac{\mathrm du_{\theta,i}}{\mathrm dt}+\frac{1}{|V_i|}\sum_{f\in\partial V_i}\mathbf F_f\cdot\mathbf n_f S_f\right\|^2'''
}
dimensions={}
for name,body in EQUATIONS.items():
    tex=ASSETS/f'{name}.tex'
    tex.write_text(PREAMBLE+body+'$\n\\end{document}\n')
    result=subprocess.run(['/Library/TeX/texbin/xelatex','-interaction=nonstopmode','-halt-on-error',tex.name],cwd=ASSETS,capture_output=True,text=True)
    if result.returncode: raise RuntimeError(result.stdout[-3000:])
    pdf=tex.with_suffix('.pdf')
    page=PdfReader(pdf).pages[0]
    dimensions[name]=[float(page.mediabox.width)/72,float(page.mediabox.height)/72]
    subprocess.run(['/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm','-png','-singlefile','-r','400',str(pdf),str(ASSETS/name)],check=True,capture_output=True)
(ASSETS/'sizes.json').write_text(json.dumps(dimensions,indent=2))
print('Equations compiled:',', '.join(dimensions))
