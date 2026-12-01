from pathlib import Path
from zipfile import ZipFile
from lxml import etree as E
import subprocess, json, shutil, posixpath
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent
A=ROOT/'assets'
NS={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
with ZipFile(ROOT/'source-original.pptx') as z:
    slide=E.fromstring(z.read('ppt/slides/slide10.xml'))
    rels={r.get('Id'):r.get('Target') for r in E.fromstring(z.read('ppt/slides/_rels/slide10.xml.rels'))}
    for name in ['fig_grid_fvm','eq_friction']:
        pic=slide.xpath(f'.//p:pic[p:nvPicPr/p:cNvPr[@name="{name}"]]',namespaces=NS)[0]
        rid=pic.find('.//a:blip',NS).get('{'+NS['r']+'}embed')
        part=posixpath.normpath(posixpath.join('ppt/slides',rels[rid]))
        (A/f'{name}.png').write_bytes(z.read(part))
for name in ['diagram_shared','plot_reconstruction']:
    shutil.copy2(ROOT.parent/'pinn_flow_structure_2026-10-14/assets'/f'{name}.png',A/f'{name}.png')

PRE=r'''\documentclass[12pt,border=1.5pt]{standalone}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\usepackage[main=russian,english]{babel}
\usepackage{amsmath,amssymb,xcolor}
\definecolor{ink}{HTML}{1E1E1E}
\begin{document}\color{ink}$\displaystyle
'''
EQ={
'balances':r'''\begin{aligned}A\Delta z\,\frac{d\rho_j}{dt}+G_{j+1/2}-G_{j-1/2}&=0,\\[7pt]A\Delta z\,\frac{d(\rho_jh_j)}{dt}+\Phi_{j+1/2}-\Phi_{j-1/2}&=q_vA\Delta z.\end{aligned}''',
'fluxdefs':r'''\Phi_f=G_fh_f,\quad q_v=\frac{\dot Q(t)}{AL},\quad\Delta z=\frac{L}{N}''',
'momentum':r'''\frac{1}{A}\frac{dI_N}{dt}=\Delta p-\Delta p_{\mathrm{ch}},\qquad I_N=\Delta z\sum_{j=1}^{N}G_j''',
'forward':r'''G_{j+1/2}=G_j,\quad \Phi_{j+1/2}=G_jh_j\qquad(G>0)''',
'ode_state':r'''\frac{d\mathbf U}{dt}=\mathbf F(\mathbf U,t),\qquad\mathbf U=(h_1,\ldots,h_N,I_N)^{\mathsf T}''',
'ode':r'''\begin{aligned}\frac{dh_j}{dt}&=\frac{1}{\rho_j}\left[q_v-\frac{G_{j-1}}{A}\,\frac{h_j-h_{j-1}}{\Delta z}\right],\\[9pt]\frac{dI_N}{dt}&=A\bigl(\Delta p-\Delta p_{\mathrm{ch}}\bigr).\end{aligned}''',
'recurrence':r'''G_j=G_{j-1}-A\Delta z\,\rho'(h_j)\frac{dh_j}{dt},\qquad G_0=G_{\mathrm{in}}''',
'rm':r'''R_{\mathrm m,j}=A\Delta z\,\frac{d\rho_j}{dt}+G_{j+1/2}-G_{j-1/2}''',
're':r'''R_{\mathrm E,j}=A\Delta z\,\frac{d(\rho_jh_j)}{dt}+\Phi_{j+1/2}-\Phi_{j-1/2}-q_vA\Delta z''',
'rp':r'''R_{\mathrm p}=\frac{1}{A}\frac{dI_N}{dt}-\Delta p+\Delta p_{\mathrm{ch}},\qquad I_N=\Delta z\sum_{j=1}^{N}G_j''',
'balance_loss':r'''\begin{aligned}\mathcal L_r={}&2\langle\widehat r_{\mathrm m}^{\,2}\rangle+0{,}5\langle\widehat r_{\mathrm E}^{\,2}\rangle\\&+20\langle\widehat r_{\mathrm p}^{\,2}\rangle\end{aligned}''',
'global_m':r'''\sum_{j=1}^{N}R_{\mathrm m,j}=\frac{d}{dt}\left(\sum_{j=1}^{N}\rho_jA\Delta z\right)+G_{\mathrm{out}}-G_{\mathrm{in}}''',
'global_e':r'''\sum_{j=1}^{N}R_{\mathrm E,j}=\frac{d}{dt}\left(\sum_{j=1}^{N}\rho_jh_jA\Delta z\right)+\Phi_{\mathrm{out}}-\Phi_{\mathrm{in}}-\dot Q(t)''',
'bc':r'''p(0,t)-p(L,t)=\Delta p=\mathrm{const},\qquad h(0,t)=h_{\mathrm{in}}''',
'energy_residual':r'''r_{\mathrm E,j}=\frac{d(\rho_jh_j)}{dt}+\frac{\Phi_{j+1/2}-\Phi_{j-1/2}}{A\Delta z}-q_v''',
'energy_map':r'''u=\rho h,\qquad\Phi_f=G_fh_f,\qquad r_{\mathrm E,j}=\frac{R_{\mathrm E,j}}{A\Delta z}''',
}
dims={}
for name,body in EQ.items():
    tex=A/f'eq_{name}.tex';tex.write_text(PRE+body+'$\n\\end{document}\n')
    result=subprocess.run(['/Library/TeX/texbin/xelatex','-interaction=nonstopmode','-halt-on-error',tex.name],cwd=A,capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stdout[-3000:])
    pdf=tex.with_suffix('.pdf');page=PdfReader(pdf).pages[0]
    dims[name]=[float(page.mediabox.width)/72,float(page.mediabox.height)/72]
    subprocess.run(['/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm','-png','-singlefile','-r','400',str(pdf),str(A/f'eq_{name}')],check=True,capture_output=True)
(A/'equation-sizes.json').write_text(json.dumps(dims,indent=2))
print('Prepared',len(EQ),'formula assets and preserved source diagrams')
