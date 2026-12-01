"""Рисунки новых локальных перезапусков и смены ведущей спектральной ветви."""
from pathlib import Path
import sys,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'figures'
sys.path.insert(0,'/Users/suchotin/pinn/thesis/scripts');from vkr_style import *

def nice(ax,which,n=5):
 lo,hi=(ax.get_xlim() if which=='x' else ax.get_ylim());pad=(hi-lo)*(.08 if which=='y' else 0)
 tick=MaxNLocator(n).tick_values(lo-pad,hi+pad)
 (ax.set_xlim if which=='x' else ax.set_ylim)(tick[0],tick[-1]);(ax.set_xticks if which=='x' else ax.set_yticks)(tick)

def save(fig,name):
 fig.savefig(OUT/(name+'.png'),dpi=300);fig.savefig(OUT/(name+'.pdf'));plt.close(fig)

fig,aa=plt.subplots(2,1,figsize=(TEXT_W,130*MM))
for i,t0 in enumerate([1430,1440]):
 z=np.load(ROOT/'experiments'/f'K20_N2p5_{t0:.3f}.npz');ax=aa[i]
 ax.plot(z['t'],z['reference_reduced'],**ENTITY['num'])
 ax.plot(z['t'],z['pinn_reduced'],**ENTITY['pinn'])
 ax.plot(z['t'],z['restart'],color='#D55E00',ls=DOTTED,lw=1.6)
 axis_quantity(ax,'x','$t$','с',decimals=0);axis_quantity(ax,'y',r'$\dot m_{in}$','кг/с',decimals=None)
 ax.set_xlim(t0,t0+5);ax.set_xticks(np.arange(t0,t0+6));nice(ax,'y',5);panel_letter(ax,i,'inside')
legend_below(fig,[line('num'),line('pinn'),mpl.lines.Line2D([],[],color='#D55E00',ls=DOTTED,lw=1.6)],['Опорное решение','PINN','Перезапуск из PINN'],3)
save(fig,'N2p5_restart_curves')

fig,aa=plt.subplots(2,1,figsize=(TEXT_W,130*MM))
for t0,sty in zip([1430,1440],SERIES):
 z=np.load(ROOT/'experiments'/f'K20_N2p5_{t0:.3f}.npz');dt=z['t']-z['t'][0]
 st={k:v for k,v in sty.items() if k not in ['marker','mfc']}
 aa[0].plot(dt,z['pinn_reduced']-z['reference_reduced'],label=f'$t_0={t0}$ с',**st)
 # Multiplying by1000 is an axis-scale change, all labels still kg/s.
 aa[1].plot(dt,1000*(z['pinn_reduced']-z['restart']),label=f'$t_0={t0}$ с',**st)
for i,ax in enumerate(aa):
 axis_quantity(ax,'x',r'$t-t_0$','с',decimals=0);ax.set_xlim(0,5);ax.set_xticks(np.arange(6));ax.axhline(0,**AUX);nice(ax,'y',5);panel_letter(ax,i,'inside')
axis_quantity(aa[0],'y',r'$e_{total}$','кг/с',decimals=None)
axis_quantity(aa[1],'y',r'$e_{local}$',r'$10^{-3}$ кг/с',decimals=3)
legend_below(fig,aa[0].get_lines()[:2],[r'$t_0=1430$ с',r'$t_0=1440$ с'],2)
save(fig,'N2p5_restart_errors')

q=json.load(open(ROOT/'spectral_literature_audit.json'))['late_top8']['K20_N2p5']['branch_tracking']
t=np.array(q['times']);b=np.array(q['branches']);k=(t>=1280)&(t<=1448);t=t[k];b=b[k]
fig,aa=plt.subplots(2,1,figsize=(TEXT_W,130*MM))
for j,sty in zip([0,1],SERIES):
 st={k:v for k,v in sty.items() if k not in ['marker','mfc']}
 aa[0].plot(t,b[:,j,0],**st);aa[1].plot(t,2*np.pi/abs(b[:,j,1]),**st)
leader=np.argmax(b[:,:,0],axis=1);period=2*np.pi/abs(b[np.arange(len(t)),leader,1])
# Mark sparse leading samples without drawing an artificial continuous jump between branches.
aa[1].plot(t[::4],period[::4],'o',ms=3.5,mfc='white',mec='black',ls='')
for i,ax in enumerate(aa):
 ax.axvspan(1314,1316,color='.85',zorder=-5)
 ax.axvline(1403.636385984982,**AUX)
 ax.set_xlim(1280,1450);ax.set_xticks([1280,1320,1360,1400,1450]);axis_quantity(ax,'x','$t$','с',decimals=0);nice(ax,'y',5);panel_letter(ax,i,'inside')
aa[0].axhline(0,**AUX);axis_quantity(aa[0],'y',r'$\sigma$',r'с$^{-1}$',decimals=1);axis_quantity(aa[1],'y','$P$','с',decimals=0);aa[1].set_ylim(0,30);aa[1].set_yticks([0,6,12,18,24,30])
legend_below(fig,[mpl.lines.Line2D([],[],color=SERIES[j]['color'],ls=SERIES[j]['ls']) for j in [0,1]]+[mpl.lines.Line2D([],[],color='black',marker='o',mfc='white',ls='')],['Медленная ветвь','Быстрая ветвь','Ведущая мода'],3)
save(fig,'N2p5_spectral_branches')
print('saved experiments figures')
