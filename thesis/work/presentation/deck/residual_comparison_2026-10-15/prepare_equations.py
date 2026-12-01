from pathlib import Path
import subprocess, json
from pypdf import PdfReader
ROOT=Path(__file__).resolve().parent
D=ROOT/"assets"
PRE=r"""\documentclass[12pt,border=1.5pt]{standalone}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\usepackage{unicode-math}
\setmathfont{Cambria.ttc}[Path=/Applications/Microsoft Word.app/Contents/Resources/DFonts/,FontIndex=1]
\usepackage[main=russian,english]{babel}
\usepackage{amsmath,xcolor}
\definecolor{ink}{HTML}{262626}
\begin{document}
"""
eqs={
 "point":r"r_i=\left[\frac{\partial u_\theta}{\partial t}+\nabla\!\cdot\!\mathbf F_\theta-q\right]_{(\mathbf x_i,t_i)}",
 "loss":r"\mathcal L_{\mathrm{phys}}(\theta)=\frac{1}{N_r}\sum_{i=1}^{N_r}\|r_i\|^2",
 "interface":r"\mathbf F_{\theta,a}\!\cdot\!\mathbf n=\mathbf F_{\theta,b}\!\cdot\!\mathbf n",
 "volume":r"r_i=\frac{du_{\theta,i}}{dt}+\frac{1}{|V_i|}\sum_{f\in\partial V_i}\mathbf F_f\!\cdot\!\mathbf n_f S_f-q_i",
}
sizes={}
for key,body in eqs.items():
 p=D/f"eq_{key}.tex";p.write_text(PRE+r"\color{ink}$\displaystyle "+body+"$\n"+r"\end{document}")
 r=subprocess.run(["/Library/TeX/texbin/xelatex","-interaction=nonstopmode","-halt-on-error",p.name],cwd=D,capture_output=True,text=True)
 if r.returncode:raise RuntimeError(r.stdout[-4000:])
 pdf=p.with_suffix(".pdf");page=PdfReader(pdf).pages[0]
 sizes[key]=[float(page.mediabox.width)/72,float(page.mediabox.height)/72]
 subprocess.run(["/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm","-png","-singlefile","-r","400",str(pdf),str(p.with_suffix(""))],check=True,capture_output=True)
(D/"sizes.json").write_text(json.dumps(sizes))
print(sizes)
