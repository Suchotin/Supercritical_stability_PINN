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
'poly_local':r'''p_f(z)=a_0+a_1\eta+a_2\eta^2,\qquad \eta=\frac{z-z_f}{r_s}''',
'lsq_short':r'''\mathbf a_f=\arg\min_{\mathbf a}\sum_k\omega_k\big[p_f(z_k)-G_k\big]^2''',
'face_estimate':r'''\widetilde G_f=p_f(z_f)=a_0''',
'point':r'''r_E(z_i,t)=\left[\frac{\partial(\rho h)}{\partial t}+\frac{1}{A}\frac{\partial(Gh)}{\partial z}-q_v\right]_{z=z_i}''',
'fv':r'''R_j=A\Delta z\,\frac{d(\rho_jh_j)}{dt}+\Phi_{j+1/2}-\Phi_{j-1/2}-q_vA\Delta z''',
'definitions':r'''\Phi_f=G_fh_f,\qquad q_v=\frac{\dot Q(t)}{AL},\qquad\Delta z=\frac{L}{N}''',
'global':r'''\sum_{j=1}^{N}R_j=\frac{d}{dt}\left(\sum_{j=1}^{N}\rho_jh_jA\Delta z\right)+\Phi_{\mathrm{out}}-\Phi_{\mathrm{in}}-\dot Q(t)''',
'generic_residual':r'''r_i=\frac{du_{\theta,i}}{dt}+\frac{1}{|V_i|}\sum_{f\in\partial V_i}\mathbf F_f\!\cdot\!\mathbf n_fS_f-\bar s_i''',
'generic_loss':r'''\mathcal L_{\mathrm{phys}}(\theta)=\frac{1}{N_r}\sum_{i=1}^{N_r}\|r_i\|^2''',
'mapping':r'''\begin{aligned}u&=\rho h,\qquad\bar s_i=q_v,\qquad r_i=\frac{R_i}{A\Delta z},\\[5pt]\mathbf F_E&=\frac{Gh}{A}\,\mathbf e_z,\qquad\Phi_f=G_fh_f.\end{aligned}''',
'poly':r'''p_f(\eta)=a_0+a_1\eta+a_2\eta^2,\qquad \widetilde G_f=p_f(0)=a_0''',
'lsq':r'''\mathbf a_f=\arg\min_{\mathbf a}\sum_{|z_k-z_f|<r_e}\omega_k\big[a_0+a_1\eta_k+a_2\eta_k^2-G_k\big]^2''',
'weights':r'''\widetilde G_f=a_0,\qquad\eta_k=\frac{z_k-z_f}{r_s},\qquad\omega_k=\left(1-\frac{|z_k-z_f|}{r_e}\right)^2''',
'donor':r'''(G_f,\Phi_f)=\begin{cases}(G_j,\,G_jh_j),&\widetilde G_f\ge0,\\[2pt](G_{j+1},\,G_{j+1}h_{j+1}),&\widetilde G_f<0,\end{cases}\quad f=j+\tfrac12''',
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
