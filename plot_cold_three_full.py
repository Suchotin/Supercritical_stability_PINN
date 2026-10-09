"""Full cold-start inlet/outlet comparison; no extrapolation of TEMPA SC flow."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v13_physics_base import load_v13
ns=load_v13();f=ns['forcing']
def read(path):
 raw=np.load(path)['trace'];rows=[]
 # Resume logs can contain superseded future samples: keep the latest branch.
 for row in raw:
  while rows and rows[-1][0]>=row[0]-1e-8:rows.pop()
  rows.append(row)
 a=np.asarray(rows)
 assert np.isfinite(a).all() and np.all(np.diff(a[:,0])>0)
 return a[:,0]+2.,a[:,1],a[:,2]
main=read('cold_full_main.npz');refined=read('cold_full_refined.npz')
end=max(main[0][-1],refined[0][-1]);start=2.
style=[dict(color='#292929',linestyle='--',linewidth=1.55),dict(color='#1675c8',linestyle='-',linewidth=1.8),dict(color='#e87916',linestyle=(0,(4,2)),linewidth=1.6)]
labels=['TEMPA SC (исходный Excel)','PINN — основной прогон','PINN — контроль, окно 0,5 с']
series=[(f.time,f.flow_in,f.flow_out),main,refined]
fig,axes=plt.subplots(2,1,figsize=(12,8),sharex=True,layout='constrained')
for k,(ax,title) in enumerate(zip(axes,['Расход на входе','Расход на выходе']),start=1):
 for data,label,st in zip(series,labels,style):
  m=(data[0]>=start-1e-7)&(data[0]<=end)
  ax.plot(data[0][m],data[k][m],label=label,**st)
 ax.set(title=title,ylabel='Расход, кг/с',xlim=(0,end));ax.grid(alpha=.22);ax.legend(loc='lower left',fontsize=9)
axes[-1].set_xlabel('Время по шкале Чуркина, с')
fig.suptitle('Холодный старт: TEMPA SC и два нейросетевых прогона',fontsize=15)
fig.savefig('cold_three_full_flows.png',dpi=180)
fig.savefig('cold_three_full_flows.pdf')
metadata=dict(time_axis='Churkin / Excel seconds; neural tau + 2',cold_start_seconds=2.,
 main_end_seconds=float(main[0][-1]),refined_end_seconds=float(refined[0][-1]),
 tempa_available_end_seconds=float(f.time[-1]),source_excel='Churkin-Kout20-Nspc2.0-Transient-Water-Vertical.xlsx',
 note='TEMPA SC flow is shown only over its recorded range; no extrapolation. Neural runs share history until tau=1750 (Excel=1752). Superseded trace entries at restart rollbacks are removed; no smoothing.')
Path('cold_three_full_flows.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2));print(metadata)
