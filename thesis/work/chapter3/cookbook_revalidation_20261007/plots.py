"""Figures in ordinary physical units for the reader's guide."""
import os
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,MaxNLocator
import numpy as np,json
from revalidate import load,DATA,CASES
D=load();R=json.load(open(HERE/'results.json'));OUT=HERE/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,
    'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,
    'axes.formatter.useoffset':False,'axes.grid':True,'grid.color':'.91','grid.linewidth':.6})
STYLE={'pinn':dict(color='#1769aa',lw=1.4,label='PINN'),
       'reference':dict(color='#171717',lw=1.25,ls='--',label='Наша модель численно'),
       'tempa':dict(color='#c45f14',lw=1.2,ls=':',label='ТЕМПА-СК')}
def title(c):
    d=D[c];return f"K_out = {d['K']}, N_SPC = {str(d['N']).replace('.',',')}"
def neat(ax):
    ax.ticklabel_format(useOffset=False,style='plain',axis='both')
    ax.yaxis.set_major_locator(MaxNLocator(4));ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
def finish(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=210,facecolor='white');plt.close(fig)
def curves(ax,d,lo,hi,show_th=False):
    for who in ['reference','tempa','pinn']:
        x=d[who];k=(x['t']>=lo)&(x['t']<=hi)
        ax.plot(x['t'][k],1000*x['m'][k],**STYLE[who])
    ax.set_xlim(lo,hi);ax.set_xlabel('Время от начала файла, с');ax.set_ylabel('Расход на входе, г/с');neat(ax)
    if show_th:
        th=d['eigs'][128].get('threshold')
        if th and lo<th['t']<hi:ax.axvline(th['t'],color='#666',lw=.8,ls='-.')
def case_fig(c):
    d=D[c];r=R['cases'][c];fig=plt.figure(figsize=(6.5,5.6));gs=fig.add_gridspec(2,2,height_ratios=[1,1],hspace=.62,wspace=.4)
    ax=fig.add_subplot(gs[0,:]);end=max(x['t'][-1] for x in [d['pinn'],d['reference'],d['tempa']]);curves(ax,d,0,end*1.025,True)
    ax.set_title('Вся сохранённая история')
    lowest=min(float(np.min(d[who]['m'])) for who in ['pinn','reference','tempa'])*1000
    ax.set_ylim(bottom=min(0.,lowest*1.05))
    # Explicit end markers; never extend a curve past its saved data.
    for who in ['pinn','reference','tempa']:
        x=d[who];ax.plot(x['t'][-1],1000*x['m'][-1],marker='x',ms=6,color=STYLE[who]['color'],mew=1)
    if c=='K02_N1p5':
        ranges=[(2,20,'Начало нагрева'),(end-100,end,'Последние 100 секунд')]
    elif c=='K20_N2p5':
        ranges=[(1385,1450,'Падение расхода и колебания'),(1428,1450,'Общий участок трёх расчётов')]
    elif c=='K20_N0p5':
        ranges=[(2465,2496,'Колебания нашей модели'),(2520,2551.1,'Поздние колебания ТЕМПА-СК')]
    else:
        ep=r['events']['pinn']['0.01'];et=r['events']['tempa']['0.01'];er=r['events']['reference']['0.01']
        center=ep['t'];span=max(18,5*ep['period'])
        center2=min(er['t'],et['t']);end2=max(er['confirmed_at'],et['confirmed_at'])
        ranges=[(center-2*ep['period'],center+span,'Когда колеблется PINN'),(center2-5,end2+5,'Когда колеблются\nопорные расчёты')]
    for j,(lo,hi,name) in enumerate(ranges):
        a=fig.add_subplot(gs[1,j]);curves(a,d,lo,hi);a.set_title(name,fontsize=9.2)
        a.set_xlabel('Время, с');a.set_ylabel('Расход, г/с');a.xaxis.set_major_locator(MaxNLocator(3))
    handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.005),frameon=False,fontsize=8.5)
    fig.subplots_adjust(left=.12,right=.99,top=.88,bottom=.095)
    finish(fig,c)
for c,_,_ in CASES:case_fig(c)

# Power ramps, all eight cases, with data endpoints rather than invented continuations.
fig,axes=plt.subplots(4,2,figsize=(6.5,6.8));
for ax,(c,_,_) in zip(axes.flat,CASES):
    t=D[c]['tempa'];ax.plot(t['t'],t['power']/1000,color='#694d91',lw=1.2)
    ax.set_title(title(c),fontsize=9.5);ax.set_xlabel('Время, с',fontsize=9);ax.set_ylabel('Мощность, кВт',fontsize=9);neat(ax)
fig.tight_layout(h_pad=1.25,w_pad=1.8);finish(fig,'power_all')

# Teaching illustration, explicitly not a computed trajectory.
t=np.linspace(0,12,600);m=50+5*np.cos(2*np.pi*t/4)
fig,ax=plt.subplots(figsize=(6.5,2.9));ax.plot(t,m,color=STYLE['pinn']['color'],lw=1.8);ax.axhline(50,color='.4',ls='--',lw=.8)
ax.annotate('',xy=(4,56),xytext=(8,56),arrowprops=dict(arrowstyle='<->',color='black'))
ax.text(6,56.5,'Период 4 с',ha='center')
ax.annotate('',xy=(9,50),xytext=(9,55),arrowprops=dict(arrowstyle='<->',color='#1769aa'))
ax.text(9.2,53.7,'Амплитуда\n5 г/с',fontsize=9)
ax.annotate('',xy=(.5,45),xytext=(.5,55),arrowprops=dict(arrowstyle='<->',color='#c45f14'))
ax.text(.8,46,'Размах 10 г/с',fontsize=9);ax.text(6,50.6,'Средний уровень 50 г/с',ha='center',fontsize=9)
ax.set(xlim=(0,12),ylim=(43,59),xlabel='Время, с',ylabel='Расход, г/с');neat(ax);fig.tight_layout();finish(fig,'amplitude_lesson')

# Early accuracy, with separate scales for the two fundamentally different comparisons.
fig,axes=plt.subplots(1,2,figsize=(6.5,3.6));labs=[f"K{k} / N{str(n).replace('.',',')}" for c,k,n in CASES]
for ax,key,col,ttl in [(axes[0],'pinn_vs_reference','#1769aa','Ошибка PINN относительно\nнашей численной модели'),(axes[1],'reference_vs_tempa','#c45f14','Различие нашей модели\nи ТЕМПА-СК')]:
    vals=[R['cases'][c]['early'][key]['mae_pct'] for c,_,_ in CASES];ax.barh(range(8),vals,color=col,height=.65);ax.invert_yaxis()
    ax.set_yticks(range(8),labs,fontsize=8.5);ax.set_title(ttl,fontsize=10);ax.set_xlabel('Среднее абсолютное отклонение, %',fontsize=8.5)
    ax.xaxis.set_major_locator(MaxNLocator(3));ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'.replace('.',',')))
fig.tight_layout(w_pad=2);finish(fig,'early_errors')

# Demonstration of threshold versus detection, in the physically same ramp.
c='K20_N1p5';scan=D[c]['eigs'][128]['scan'];ts=np.array([x['t'] for x in scan]);sg=np.array([x['sigma'] for x in scan])
fig,axes=plt.subplots(2,1,figsize=(6.5,4.4),sharex=True,gridspec_kw={'height_ratios':[1,1.2]})
axes[0].plot(ts,sg,color='black');axes[0].axhline(0,color='.5',lw=.8);axes[0].set_ylabel('Инкремент модели, 1/с')
for who in ['reference','tempa','pinn']:
    cyc=R['cases'][c]['cycles'][who]
    axes[1].semilogy([r['t'] for r in cyc],[100*r['relative'] for r in cyc],marker='.',ms=4,**STYLE[who])
axes[1].axhline(1,color='.4',ls='--',lw=.8);axes[1].text(900,1.12,'Порог обнаружения 1 %',fontsize=9)
for ax in axes:
    ax.axvline(R['cases'][c]['threshold']['t'],color='#777',ls='-.',lw=1)
    ax.set_xlim(900,1180)
axes[0].set_ylim(-.20,.28)
axes[0].yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'.replace('.',',')))
axes[0].text(1007,-.11,'Граница устойчивости\n998,2 с',fontsize=9,va='top')
axes[1].set(ylim=(.01,100),xlabel='Время, с',ylabel='Амплитуда расхода, %')
axes[1].set_yticks([.01,.1,1,10,100],['0,01','0,1','1','10','100'])
axes[1].legend(loc='upper left',fontsize=8,frameon=False)
fig.tight_layout();finish(fig,'threshold_detection')

# Fresh direct tiny-pulse reference versus the actual retained neural calculation.
fresh=np.load(HERE/'fresh_checks/fixed_amp5e-05_step0.05.npz');zero=np.load(HERE/'fresh_checks/fixed_amp0_step0.05.npz')
old=np.load(DATA/'fixed/FK_K20_N1p5_960_n128.npz');us=old['u_s'];w=old['yl_re']+1j*old['yl_im']
p=np.load(DATA/'pinn_fixed_960/p5e-5/state_trace.npz');tz=p['t'];az=(np.c_[p['h'],p['G'].mean(1)]-us)@w.conj()
tr=np.load(DATA/'pinn_fixed_960/p5e-5/trace.npz')['trace'];flow0=float(fresh['mdot_in'][0])
fig,axes=plt.subplots(2,1,figsize=(6.5,4.5),sharex=True)
axes[0].plot(fresh['t'],1e6*(fresh['mdot_in']-flow0),**STYLE['reference']);axes[0].plot(tr[:,0],1e6*(tr[:,1]-flow0),**STYLE['pinn'])
axes[0].set_ylabel('Отклонение расхода,\nмг/с');axes[0].set_title('Одинаковый малый импульс мощности 0,005 %',fontsize=11)
axes[1].semilogy(fresh['t'],abs(fresh['a']),**STYLE['reference']);axes[1].semilogy(tz,abs(az),**STYLE['pinn'])
axes[1].axvspan(2,12,color='#eee',zorder=-2);axes[1].text(6,1.8e-2,'Интервал оценки\nроста 2–12 с',ha='center',fontsize=9)
axes[1].set(xlim=(0,30),ylim=(1e-4,4e-2),xlabel='Время после начала теста, с',ylabel='Сила выбранной моды,\nусл. ед.')
axes[1].set_yticks([1e-4,1e-3,1e-2],['0,0001','0,001','0,01'])
axes[0].legend(frameon=False,fontsize=9);fig.tight_layout();finish(fig,'fixed_test')

# Mesh convergence at a common early interval, not at moving onset peaks.
fig,ax=plt.subplots(figsize=(6.5,3.2));c='K20_N1p5';row=R['cases'][c]['space_flow'];ns=np.array([128,256,512]);vals=np.array(row['values'])*1000
ax.plot(1/ns,vals,'o-',color='black');ax.scatter([0],[1000*row['limit']],marker='x',s=60,color='#c45f14',label='Оценка при бесконечном числе объёмов')
for x,y,n in zip(1/ns,vals,ns):ax.annotate(str(n)+' объёмов',(x,y),xytext=(-10,9),textcoords='offset points',ha='center',fontsize=9)
ax.axhline(1000*row['limit'],color='#c45f14',ls=':',lw=1);ax.set_xlabel('Относительная длина объёма 1/N');ax.set_ylabel('Средний расход за 20–600 с, г/с')
ax.margins(.2,.25);ax.legend(fontsize=8,frameon=False,loc='lower right');neat(ax);fig.tight_layout();finish(fig,'grid_convergence')
print('Figures saved:',len(list(OUT.glob('*.png'))))
