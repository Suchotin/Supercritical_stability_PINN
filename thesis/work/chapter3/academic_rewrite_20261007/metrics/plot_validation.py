"""Рисунки с натуральной шириной165мм и шрифтом Times New Roman."""
from pathlib import Path
import sys,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));from validate_series import load,CASES,DATA,H_SCALE,metrics
sys.path.insert(0,'/Users/suchotin/pinn/thesis/scripts');from vkr_style import *
OUT=HERE/'figures';OUT.mkdir(exist_ok=True)
D=load();R=json.load(open(HERE/'metrics.json'))
NAMES={'pinn':'PINN','reference':'Численное решение','tempa':'ТЕМПА-СК'}
STYLE={'pinn':ENTITY['pinn'],'reference':ENTITY['num'],'tempa':ENTITY['tempa']}

def label(c):
 d=D[c];return f"$K_{{out}}={d['K']}$, $N_{{SPC}}={str(d['N']).replace('.', '{,}')}$"

def nice(ax,which,n=5):
 lo,hi=(ax.get_xlim() if which=='x' else ax.get_ylim());pad=(hi-lo)*(.07 if which=='y' else 0)
 tick=MaxNLocator(n).tick_values(lo-pad,hi+pad);tick=tick[np.isfinite(tick)]
 (ax.set_xlim if which=='x' else ax.set_ylim)(tick[0],tick[-1]);(ax.set_xticks if which=='x' else ax.set_yticks)(tick)

def axes(ax,ysym=r'$\dot m$',unit='кг/с',dec=None):
 axis_quantity(ax,'x','$t$','с',decimals=0);axis_quantity(ax,'y',ysym,unit,decimals=dec)
 nice(ax,'x',5);nice(ax,'y',5)

def save(fig,name):
 fig.savefig(OUT/(name+'.png'),dpi=300);fig.savefig(OUT/(name+'.pdf'));plt.close(fig)

def flow(ax,c,a,b,allcurves=True):
 d=D[c]
 for name in ['reference','pinn','tempa']:
  x=d[name];k=(x['t']>=a)&(x['t']<=b);ax.plot(x['t'][k],x['m'][k],label=NAMES[name],**STYLE[name])
 ax.set_xlim(a,b);axes(ax)

for c,_,_ in CASES:
 d=D[c];e=R['cases'][c]['common_end'];fullend=max(x['t'][-1] for x in [d['pinn'],d['reference'],d['tempa']])
 fig,aa=plt.subplots(2,1,figsize=(TEXT_W,130*MM))
 flow(aa[0],c,0,fullend+max(10,fullend*.01));aa[0].set_title(label(c))
 aa[0].axvspan(e-60,e,color='.92',zorder=-3)
 flow(aa[1],c,e-60,e)
 for i,ax in enumerate(aa):panel_letter(ax,i,'inside')
 handles=[line('num'),line('pinn'),line('tempa')];legend_below(fig,handles,[NAMES[x] for x in ['reference','pinn','tempa']],3)
 save(fig,'case_'+c)

# Simple overview: final60s RMS and bias, no hidden long stable startup averaging.
fig,ax=plt.subplots(figsize=(TEXT_W,95*MM));yy=np.arange(8)
vals=[];bias=[]
for c,_,_ in CASES:
 q=next(x for x in R['cases'][c]['comparisons'] if x['pair']=='pinn_reference' and x['interval']=='last_60');vals.append(q['rms_percent']);bias.append(abs(q['bias_percent']))
ax.barh(yy,vals,color='white',edgecolor='black',height=.7,label='Полная ошибка')
ax.barh(yy,bias,color='.55',height=.35,label='Модуль смещения среднего')
ax.set_yticks(yy,[f"K={D[c]['K']}; N={str(D[c]['N']).replace('.',',')}" for c,_,_ in CASES]);ax.invert_yaxis()
axis_quantity(ax,'x','$E_2$, $|b|$','%',decimals=0);ax.set_xlim(0,9);ax.set_xticks([0,2,4,6,8]);ax.legend(loc='lower right',fontsize=10)
save(fig,'late_error_summary')

c='K20_N2p5';d=D[c];fig,aa=plt.subplots(2,1,figsize=(TEXT_W,130*MM))
flow(aa[0],c,1400,1470)
for name in ['PINN','grid128','TEMPA']:
 ev=R['N2p5']['events'][name]
 for i,x in enumerate(e for e in ev if e['kind']=='maximum'):
  if i>1:continue
  col={'PINN':STYLE['pinn']['color'],'grid128':'black','TEMPA':STYLE['tempa']['color']}[name]
  aa[0].plot(x['t'],x['flow_kg_s'],'o',color=col,mfc='white',ms=4)

t=np.linspace(1400,1449.8,2500);e=np.interp(t,d['pinn']['t'],d['pinn']['m'])-np.interp(t,d['reference']['t'],d['reference']['m'])
aa[1].plot(t,e,color=STYLE['pinn']['color']);aa[1].axhline(0,**AUX);aa[1].set_xlim(1400,1450);axes(aa[1],r'$\Delta\dot m$','кг/с',3)
for i,ax in enumerate(aa):panel_letter(ax,i,'inside')
legend_below(fig,[line('num'),line('pinn'),line('tempa')],['Численное решение','PINN','ТЕМПА-СК'],3)
save(fig,'N2p5_events_and_error')

fig,aa=plt.subplots(2,1,figsize=(TEXT_W,130*MM))
for n,sty in zip([64,128,256,512],SERIES):
 q=d['grids'][n];k=(q['t']>=1420)&(q['t']<=1452)
 st={k:v for k,v in sty.items() if k not in ['marker','mfc']};aa[0].plot(q['t'][k],q['m'][k],label=f'$N_z={n}$',**st)
 # Mark final saved state, do not imply continuation beyond certified domain.
 aa[0].plot(q['t'][-1],q['m'][-1],marker=sty['marker'],color=sty['color'],mfc='white',ms=5,ls='')
aa[0].set_xlim(1420,1452);axes(aa[0]);aa[0].legend(ncol=2,fontsize=10,loc='lower center',bbox_to_anchor=(.5,1.01))
# h field error in dimensional units at fixed instants.
z=np.load(DATA/'ramp_modal_all/K20_N2p5.npz');t=z['tau']+2;zz=(np.arange(128)+.5)/128
for tx,sty in zip([1433.12,1439.23,1443.95,1448.8],SERIES):
 j=abs(t-tx).argmin();dh=(z['U_P'][j,:128]-z['U_int'][j,:128])*H_SCALE/1000
 st={k:v for k,v in sty.items() if k not in ['marker','mfc']};aa[1].plot(zz,dh,label=f"{tx:.2f} с".replace('.',','),**st)
axis_quantity(aa[1],'x','$z/L$',decimals=1);axis_quantity(aa[1],'y',r'$\Delta h$','кДж/кг',decimals=0);aa[1].set_xlim(0,1);aa[1].axhline(0,**AUX);aa[1].legend(ncol=2,fontsize=10,loc='lower center',bbox_to_anchor=(.5,1.01));nice(aa[1],'y',5)
for i,ax in enumerate(aa):panel_letter(ax,i,'inside')
save(fig,'N2p5_grid_and_fields')

# Error progression N2.5 without dividing by vanishing instantaneous flow.
fig,ax=plt.subplots(figsize=(TEXT_W,73*MM))
b=1449.8;scale=R['cases'][c]['scale_kg_s'];Ls=[2,5,10,30,60,120]
y=[metrics(d['pinn'],d['reference'],b-L,b,scale)['rms_percent'] for L in Ls]
ax.plot(Ls,y,'o-',color='black',mfc='white');axis_quantity(ax,'x',r'$\Delta t$','с',decimals=0);axis_quantity(ax,'y','$E_2$','%',decimals=0)
ax.set_xlim(0,120);ax.set_xticks([0,30,60,90,120]);ax.set_ylim(0,12);ax.set_yticks([0,3,6,9,12]);save(fig,'N2p5_interval_sensitivity')

# All-case errors for inlet and external model on final60s, three panels per pair would be cluttered; two quantities.
fig,aa=plt.subplots(2,1,figsize=(TEXT_W,130*MM));xx=np.arange(8)
for ax,pair,lab,sty in [(aa[0],'pinn_reference','PINN − численное решение',SERIES[0]),(aa[1],'reference_tempa','Численное решение − ТЕМПА-СК',SERIES[1])]:
 for L,line_st in zip([30,60,120],[SOLID,DASHED,DOTTED]):
  q=[next(x for x in R['cases'][c]['comparisons'] if x['pair']==pair and x['interval']==f'last_{L}')['rms_percent'] for c,_,_ in CASES]
  ax.plot(xx,q,ls=line_st,marker='o',mfc='white',color=sty['color'],label=f'Последние {L} с',ms=4)
 ax.set_xticks(xx,[str(i+1) for i in xx]);ax.set_xlim(-.3,7.3);ax.set_xlabel('Номер режима');axis_quantity(ax,'y','$E_2$','%',decimals=0);ax.set_title(lab);ax.legend(ncol=3,fontsize=10,loc='lower center',bbox_to_anchor=(.5,1.09));nice(ax,'y',5)
for i,ax in enumerate(aa):panel_letter(ax,i,'inside')
save(fig,'all_case_interval_sensitivity')
print('Saved',len(list(OUT.glob('*.png'))),'figures')
