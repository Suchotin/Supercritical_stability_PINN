from pathlib import Path
import numpy as np,json,subprocess,hashlib
ROOT=Path(__file__).resolve().parent
BASE=Path('/Users/suchotin/pinn')
p=BASE/'Supercritical_stability_PINN/nonmodal_precision_20261005/enriched_restart_20261008/v5_guard_verified_accelerated_20261009_retry/outputs/K20_N1p5/state_trace.npz'
data=np.load(p);idx=int(np.argmin(abs(data['t']-1154)));scale=.03773770952612329
G=data['G'][idx]*scale;f=50;n=128;L=4.27;re=3.1/n;rs=.2/n
ks=np.arange(f-3,f+3);z=(ks+.5)/n;zf=f/n;eta=(z-zf)/rs;weights=(1-abs(z-zf)/re)**2
P=np.column_stack([np.ones(6),eta,eta**2]);coef=np.linalg.solve(P.T@(weights[:,None]*P)+1e-12*np.eye(3),P.T@(weights*G[ks]))
x=lambda d:7.7+1.5*d
y=lambda g:3.5+(g-.051948)/(.051972-.051948)*4.0
T=[]
def add(s):T.append(s)
source=ROOT.parent/'pinn_flow_structure_2026-10-14/assets/plot_reconstruction.tex'
pre=source.read_text().split('\\begin{tikzpicture}')[0]
add(pre+r'''\begin{tikzpicture}[x=1cm,y=1cm,color=ink,>=Stealth,
 every node/.style={inner sep=0pt,font=\fontsize{14}{17}\selectfont}]
\path[use as bounding box] (0,-.15) rectangle (15.0,8.8);
\node at (7.5,8.47) {Фрагмент профиля PINN при $t=1156{,}008$ с};
\fill[accent!3] (3.05,3.5) rectangle (12.35,7.92);
\draw[accent,densely dashed,line width=.7pt] (3.05,3.5)--(3.05,7.92)--(12.35,7.92)--(12.35,3.5);
\draw[<->,accent,line width=.7pt] (7.7,7.6)--(12.35,7.6);
\node[text=accent,fill=accent!3,inner sep=2pt] at (10.025,7.6) {$r_e$};
\draw[->,ink,line width=.65pt] (2.05,3.5)--(14.1,3.5);
\draw[->,ink,line width=.65pt] (2.05,3.5)--(2.05,7.78);
\node at (1.7,8.02) {$G$, кг/с};
\node at (14.33,3.5) {$z$};
\draw[accent,densely dashed,line width=.75pt] (7.7,1.35)--(7.7,7.92);
''')
for val in [.05195,.05196,.05197]:
 add(r'\draw[line width=.4pt] (1.98,%.6f)--(2.12,%.6f);'%(y(val),y(val)))
 add(r'\node[anchor=east,font=\fontsize{11}{13}\selectfont] at (1.86,%.6f) {%s};'%(y(val),f'{val:.5f}'.replace('.',',')))
delta=np.linspace(-3.1,3.1,121);et=delta/.2;poly=coef[0]+coef[1]*et+coef[2]*et**2
coords=' '.join(f'({x(d):.7f},{y(g):.7f})' for d,g in zip(delta,poly))
add(r'\draw[accent,line width=1.15pt] plot coordinates {'+coords+'};')
for k in range(f-4,f+4):
 color='ink' if k in ks else 'muted';add(r'\fill[%s] (%.7f,%.7f) circle (3pt);'%(color,x(k+.5-f),y(G[k])))
add(r'\node[text=accent] at (11.2,6.55) {$p_f(z)$};')
add(r'\node at (4.7,7.28) {$G_k$};')
add(r'\draw[accent,fill=white,line width=1.2pt] (7.7,%.7f) circle (4pt);'%y(coef[0]))
add(r'''\node[anchor=west,text=accent,fill=white,inner sep=2pt] at (7.97,5.2) {$\widetilde G_f=p_f(z_f)$};
\node at (3.05,3.15) {$z_f-r_e$};
\node at (12.35,3.15) {$z_f+r_e$};
''')
# All displayed nodes have fixed adjacent cells. Only the pair around f is emphasized.
for k in range(f-4,f+4):
 xl=x(k-f);xr=x(k+1-f)
 add(r'\fill[black!2] (%.4f,1.35) rectangle (%.4f,2.65);'%(xl,xr))
 add(r'\draw[black!25,dashed,line width=.45pt] (%.4f,1.35) rectangle (%.4f,2.65);'%(xl,xr))
add(r'''\fill[black!7] (6.2,1.35) rectangle (7.7,2.65);
\fill[accent!6] (7.7,1.35) rectangle (9.2,2.65);
\draw[ink,dashed,line width=.65pt] (6.2,1.35) rectangle (7.7,2.65);
\draw[ink,dashed,line width=.65pt] (7.7,1.35) rectangle (9.2,2.65);
\draw[accent,line width=1.5pt] (7.7,1.35)--(7.7,2.65);
\node at (6.95,2.36) {$V_j$};
\node at (8.45,2.36) {$V_{j+1}$};
\draw[->,ink,line width=.6pt] (1.4,1.9)--(14.1,1.9);
\node at (14.33,1.9) {$z$};
''')
for k in range(f-4,f+4):
 color='ink' if k in ks else 'muted';add(r'\fill[%s] (%.7f,1.9) circle (2.7pt);'%(color,x(k+.5-f)))
add(r'''\draw[accent,fill=white,line width=1pt] (7.7,1.9) circle (3.1pt);
\node at (6.75,1.01) {$z_j$};
\node at (8.65,1.01) {$z_{j+1}$};
\node[text=accent] at (7.7,.51) {$z_f=z_{j+1/2}$};
\fill[ink] (.75,-.02) circle (2.7pt);
\node[anchor=west,font=\fontsize{12}{14}\selectfont] at (1,-.02) {значения PINN};
\draw[accent,line width=1.1pt] (5.05,-.02)--(5.67,-.02);
\node[anchor=west,font=\fontsize{12}{14}\selectfont] at (5.9,-.02) {полином МНК};
\draw[accent,fill=white,line width=1pt] (9.7,-.02) circle (3.1pt);
\node[anchor=west,font=\fontsize{12}{14}\selectfont] at (9.98,-.02) {оценка на грани};
\end{tikzpicture}
\end{document}
''')
assets=ROOT/'assets';tex=assets/'actual_profile.tex';tex.write_text('\n'.join(T))
r=subprocess.run(['/Library/TeX/texbin/xelatex','-interaction=nonstopmode','-halt-on-error',tex.name],cwd=assets,capture_output=True,text=True)
if r.returncode:raise RuntimeError(r.stdout[-3000:])
subprocess.run(['/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm','-png','-singlefile','-r','400',str(tex.with_suffix('.pdf')),str(assets/'actual_profile')],check=True,capture_output=True)
record={'source':str(p),'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'case':'K20_N1p5','n':n,'row':idx,'tau_s':float(data['t'][idx]),'t_presentation_s':float(data['t'][idx])+2,'time_origin':'tau=0 is Churkin t=2 s; manifest.json','flow_scale_kg_s':scale,'face_index':f,'face_z_m':zf*L,'node_indices_zero_based':ks.tolist(),'node_z_m':(z*L).tolist(),'G_kg_s':G[ks].tolist(),'re_star':re,'rs_star':rs,'weights':weights.tolist(),'coefficients_kg_s':coef.tolist(),'Gtilde_kg_s':float(coef[0]),'reconstruction':'Type-B regularized weighted least squares, epsilon=1e-12','visual':'Enlarged local segment; numeric G axis; all displayed control volumes shown.'}
(assets/'actual_profile.json').write_text(json.dumps(record,indent=2,ensure_ascii=False))
print(json.dumps(record,ensure_ascii=False))
