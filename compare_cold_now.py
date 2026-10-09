from pathlib import Path
import json
import numpy as np
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v13_physics_base import load_v13
ns=load_v13();f=ns['forcing']
def read(path):
 a=np.load(path)['trace'];t,ix=np.unique(a[:,0],return_index=True);return t,a[ix,1],a[ix,2]
a=read('cold_compare_main.npz');b=read('cold_compare_refined.npz')
lo=1750.;hi=float(min(a[0][-1],b[0][-1]));grid=np.arange(lo,hi+1e-7,.05)
series={'PINN: основное окно 1 с':np.interp(grid,a[0],a[1]),'PINN: контроль 0,5 с':np.interp(grid,b[0],b[1]),'Исходный ряд Чуркина':np.interp(grid,f.tau,f.flow_in)}
colors=['#2266bb','#e87916','#349453'];metrics={};osc={}
fig,axes=plt.subplots(3,1,figsize=(12,10),layout='constrained')
for (name,y),color in zip(series.items(),colors):
 trend=np.polyval(np.polyfit(grid-lo,y,2),grid-lo);r=y-trend;osc[name]=r
 peaks,_=find_peaks(r,distance=40,prominence=max(np.ptp(r)*.015,1e-7))
 troughs,_=find_peaks(-r,distance=40,prominence=max(np.ptp(r)*.015,1e-7))
 valid=peaks[(grid[peaks]>=1764)&(grid[peaks]>grid[troughs[0]])&(grid[peaks]<grid[troughs[-1]])] if len(troughs)>1 else np.array([],dtype=int)
 amp=(y[valid]-np.interp(grid[valid],grid[troughs],y[troughs]))/2 if len(valid) else np.array([])
 keep=amp>0;valid=valid[keep];amp=amp[keep]
 growth=float(np.polyfit(grid[valid]-lo,np.log(amp),1)[0]) if len(valid)>=3 else None
 metrics[name]=dict(period_seconds=float(np.median(np.diff(grid[peaks]))) if len(peaks)>=3 else None,
  effective_growth_per_second=growth,peak_times=grid[peaks].tolist(),amplitude_times=grid[valid].tolist(),amplitudes_kgs=amp.tolist(),last_complete_cycle_amplitude_kgs=float(amp[-1]) if len(amp) else None)
 axes[0].plot(grid,y,color=color,label=name,ls='--' if 'Чуркина' in name else '-')
 axes[1].plot(grid,r*1000,color=color,label=name,ls='--' if 'Чуркина' in name else '-')
 if len(valid):axes[2].semilogy(grid[valid],amp*1000,'o-',color=color,label=name)
# Direct errors use raw flow on a common time grid. No phase alignment.
x,y=list(series.values())[:2];ref=list(series.values())[2]
metrics['comparison']=dict(start=lo,end=hi,main_available_end=float(a[0][-1]),refined_available_end=float(b[0][-1]),
 max_abs_inlet_difference_kgs=float(np.max(np.abs(x-y))),rms_inlet_difference_kgs=float(np.sqrt(np.mean((x-y)**2))),
 mean_inlet_difference_kgs=float(np.mean(x-y)),
 main_vs_source_rms_kgs=float(np.sqrt(np.mean((x-ref)**2))),refined_vs_source_rms_kgs=float(np.sqrt(np.mean((y-ref)**2))))
p1=np.array(metrics[list(series)[0]]['peak_times']);p2=np.array(metrics[list(series)[1]]['peak_times']);count=min(len(p1),len(p2))
metrics['comparison']['peak_time_shifts_main_minus_refined_seconds']=(p1[:count]-p2[:count]).tolist()
axes[0].set(ylabel='Входной расход, кг/с',title=f'Холодный старт: общий интервал τ = {lo:.0f}–{hi:.2f} с')
axes[1].set(ylabel='После удаления тренда, г/с',title='Квадратичный тренд удалён отдельно из каждого ряда только для анализа')
axes[2].set(ylabel='Амплитуда цикла, г/с',title='Завершённые циклы: половина разности пика и интерполированных соседних минимумов')
for ax in axes:
 ax.grid(alpha=.2);ax.legend(fontsize=9);ax.set_xlabel('Время от начала рампы, с (Excel: +2 с)')
fig.savefig('cold_comparison_now.png',dpi=160)
Path('cold_comparison_now.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2));print(json.dumps(metrics,ensure_ascii=False,indent=2))
