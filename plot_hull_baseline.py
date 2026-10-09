import os,json
from pathlib import Path
os.environ['MPLCONFIGDIR']='/tmp/pinn_mpl_cache'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent;d=json.loads((root/'hull_baseline_latest.json').read_text())
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
for j,label in enumerate(['inlet','outlet']):
 fig,axs=plt.subplots(2,4,figsize=(15,7),layout='constrained')
 for ax,curve in zip(axs.flat,d['curves']):
  row=curve['row'];t=np.array(curve['tau']);truth=np.array(curve['truth'])[:,j];pred=np.array(curve['prediction'])[:,j]
  m=next(m for m in d['metrics'] if m['file']==row['file'] and m['channel']==label)
  ax.plot(t,truth*1000,color='#263442',lw=2,label='TEMPA SC');ax.plot(t,pred*1000,color='#13856b',lw=2,ls='--',label='PINN')
  ax.set_title(f"N = {row['nspc']:g}; K = {row['kout']:g}\nСредняя ошибка {m['relative_L1']*100:.2f}%",fontsize=11)
  ax.set_xlabel('После начала нагрева, с');ax.set_ylabel('Расход, г/с');ax.grid(alpha=.2);ax.set_xlim(0,d['elapsed'])
 handles,labels=axs.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncols=2)
 channel='Входной' if j==0 else 'Выходной'
 fig.suptitle(f'{channel} расход: PINN и восемь случаев Чуркина\nПринятая история до {d["elapsed"]:.3f} с; точки эталона до ≈5,40 с',fontsize=16)
 fig.savefig(root/f'hull_baseline_{label}.png',dpi=150);fig.savefig(root/f'hull_baseline_{label}.pdf');plt.close(fig)
print('plots written')
for m in d['metrics']:
 print(m['file'],m['channel'],round(m['relative_L1']*100,3),round((m['initial_prediction']/m['initial_reference']-1)*100,3))
