from pathlib import Path
import json
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT.parent.parent / "narrative_copy_2026-10-14/assets/actual_profile.json").read_text())
z = np.array([-3.5, -2.5, -1.5, -.5, .5, 1.5, 2.5, 3.5])
u_inner = (np.array(data["G_kg_s"]) - .051948) / (.051972 - .051948) * 2.1
base = np.polyfit(z[1:-1], u_inner, 2)
u = np.r_[np.polyval(base, z[0]), u_inner, np.polyval(base, z[-1])]
xf = lambda v: 8 + 1.8 * v
yf = lambda v: 4.35 + v
radius = 2.4
faces = [(-.8, "blue", "i", 8.72), (-.1, "amber", "j", 7.95)]

pre = r"""\documentclass[12pt,border=5pt]{standalone}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\usepackage{unicode-math}
\setmathfont{Cambria.ttc}[Path=/Applications/Microsoft Word.app/Contents/Resources/DFonts/,FontIndex=1]
\usepackage[main=russian,english]{babel}
\usepackage{tikz,xcolor}
\usetikzlibrary{arrows.meta}
\definecolor{blue}{HTML}{145DB5}
\definecolor{amber}{HTML}{BA7613}
\definecolor{ink}{HTML}{282828}
\definecolor{grey}{HTML}{A6A6A6}
\begin{document}
\begin{tikzpicture}[x=1cm,y=1cm,>=Stealth,color=ink,
  every node/.style={font=\fontsize{15}{18}\selectfont,inner sep=1.5pt}]
\path[use as bounding box] (.45,-.1) rectangle (16.3,8.95);
"""
t = [pre]

# Restore the support regions directly over the graph, without duplicate dots.
# The radius spans exactly from the target face to its region boundary.
for f, color, name, top in faces:
    x, left, right = xf(f), xf(f-radius), xf(f+radius)
    t.append(r"\fill[%s,opacity=.025] (%.4f,4.35) rectangle (%.4f,%.4f);"%(color,left,right,top))
for f, color, name, top in faces:
    x, left, right = xf(f), xf(f-radius), xf(f+radius)
    t.append(r"\draw[%s!75,dash pattern=on 3pt off 3pt,line width=.65pt] (%.4f,4.35)--(%.4f,%.4f)--(%.4f,%.4f)--(%.4f,4.35);"%(color,left,left,top,right,top,right))
    low = 3.35 if name == "i" else 1.83
    t.append(r"\draw[%s!50,densely dotted,line width=.65pt] (%.4f,%.4f)--(%.4f,%.4f);"%(color,x,low,x,top))
    a,b = (x,right) if name == "i" else (left,x)
    arrow_y = top-.6
    t.append(r"\draw[<->,%s,line width=.8pt] (%.4f,%.4f)--(%.4f,%.4f);"%(color,a,arrow_y,b,arrow_y))
    t.append(r"\node[text=%s,font=\fontsize{13}{16}\selectfont] at (%.4f,%.4f) {$r_e$};"%(color,(a+b)/2,arrow_y+.28))

t.append(r"""
\draw[->,ink!70,line width=.65pt] (1.05,4.35)--(15.65,4.35);
\draw[->,ink!70,line width=.65pt] (1.05,4.35)--(1.05,6.95);
\node at (.75,7.02) {$u$};
\node at (15.95,4.35) {$z$};
""")

for f,color,name,y in faces:
    eta=z-f
    weights=np.maximum(1-np.abs(eta)/radius,0)**2
    P=np.column_stack([np.ones(len(z)),eta,eta**2])
    a=np.linalg.solve(P.T@(weights[:,None]*P),P.T@(weights*u))
    zz=np.linspace(f-radius,f+radius,160)
    uu=a[0]+a[1]*(zz-f)+a[2]*(zz-f)**2
    style="solid" if name=="i" else "dash pattern=on 4pt off 3pt"
    coords=" ".join(f"({xf(k):.5f},{yf(v):.5f})" for k,v in zip(zz,uu))
    t.append(r"\draw[%s,%s,line width=1.2pt] plot coordinates {%s};"%(color,style,coords))
    t.append(r"\draw[%s,fill=white,line width=1.3pt] (%.4f,%.4f) circle (4pt);"%(color,xf(f),yf(a[0])))
for zz,uu in zip(z,u):
    in_support = any(abs(zz-f) < radius-1e-10 for f,_,_,_ in faces)
    color="ink" if in_support else "grey"
    t.append(r"\fill[%s] (%.4f,%.4f) circle (2.8pt);"%(color,xf(zz),yf(uu)))
t.append(r"""
\node at (4.7,6.62) {$u_{\theta,k}$};
\node[text=blue] at (4.7,4.9) {$p_{f_i}(z)$};
\node[text=amber] at (13.45,4.82) {$p_{f_j}(z)$};
""")

# Two selected local volumes; the third particle stays grey without a volume.
# The selected face positions are exactly those used in the upper plot.
volumes=[
    ("i","blue",xf(-1.5),xf(-.8),3.35,True),
    ("j","amber",xf(.5),xf(-.1),1.83,False),
]
for name,color,center,face,y,right in volumes:
    half=abs(face-center) if face is not None else 1.15
    left,right_x=center-half,center+half
    t.append(r"\fill[%s!5] (%.4f,%.4f) rectangle (%.4f,%.4f);"%(color,left,y-.43,right_x,y+.43))
    t.append(r"\draw[ink!65,dash pattern=on 4pt off 3pt,line width=.65pt] (%.4f,%.4f) rectangle (%.4f,%.4f);"%(left,y-.43,right_x,y+.43))
    t.append(r"\fill[ink] (%.4f,%.4f) circle (3pt);"%(center,y))
    # Volume labels sit beside their centre dots, safely inside the contour.
    label_x = center + .64 if name == "j" else center - .7
    t.append(r"\node at (%.4f,%.4f) {$V_%s$};"%(label_x,y,name))
    if name != "k":
        t.append(r"\node[font=\fontsize{13}{16}\selectfont] at (%.4f,%.4f) {$z_%s$};"%(center,y-.8,name))
    if face is None:
        continue
    t.append(r"\draw[%s,line width=1.7pt] (%.4f,%.4f)--(%.4f,%.4f);"%(color,face,y-.43,face,y+.43))
    t.append(r"\draw[%s,fill=white,line width=1.2pt] (%.4f,%.4f) circle (3.6pt);"%(color,face,y))
    sign=1 if right else -1
    start,end=face+sign*.15,face+sign*1.15
    t.append(r"\draw[->,%s,line width=.95pt] (%.4f,%.4f)--(%.4f,%.4f);"%(color,start,y,end,y))
    # Face labels lie next to the contour, not on the vertical guide.
    anchor = "west"
    label_face_x = face + .2
    t.append(r"\node[text=%s,anchor=%s,font=\fontsize{13}{16}\selectfont] at (%.4f,%.4f) {$f_%s$};"%(color,anchor,label_face_x,y+(.88 if name == "j" else .67),name))
    t.append(r"\node[text=%s] at (%.4f,%.4f) {$n_{f_%s}$};"%(color,face+sign*.8,y-.36,name))
t.append(r"""
\fill[grey] (12.5,.31) circle (3pt);
\draw[->,ink!65,line width=.6pt] (14.0,.31)--(15.65,.31);
\node at (15.95,.31) {$z$};
\end{tikzpicture}
\end{document}
""")
tex=ROOT/"LSFVP_local_faces_clean.tex"
tex.write_text("\n".join(t))
r=subprocess.run(["/Library/TeX/texbin/xelatex","-interaction=nonstopmode","-halt-on-error",tex.name],cwd=ROOT,capture_output=True,text=True)
if r.returncode:
    raise RuntimeError(r.stdout[-5000:])
pdf=tex.with_suffix(".pdf")
subprocess.run(["/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm",
    "-png","-singlefile","-r","400",str(pdf),str(tex.with_suffix(""))],check=True,capture_output=True)
print(tex.with_suffix(".png"))
