"""Latest accepted cold-run flows, with a detailed oscillation view."""
import runpy
import numpy as np
ns=runpy.run_path('plot_cold_three_full.py')
plt=ns['plt'];series=ns['series'];styles=ns['style']
labels=['TEMPA SC','PINN — основной','PINN — уточнённый']
fig,axes=plt.subplots(2,1,figsize=(12,7.5),sharex=True,layout='constrained')
for k,ax in enumerate(axes,1):
 vals=[]
 for data,label,style in zip(series,labels,styles):
  mask=(data[0]>=1750)&(data[0]<=1803.5+1e-7)
  ax.plot(data[0][mask],1000*data[k][mask],label=label,**style)
  vals.extend((1000*data[k][mask]).tolist())
 low,high=min(vals),max(vals);pad=(high-low)*.08
 ax.set(ylabel='Расход, г/с',title='Вход' if k==1 else 'Выход',ylim=(low-pad,high+pad),xlim=(1750,1804))
 ax.grid(alpha=.22);ax.legend(loc='upper left',fontsize=10)
axes[-1].set_xlabel('Время Чуркина, с')
fig.suptitle('Последние принятые окна: основной до 1803,50 с; уточнённый до 1803,00 с\nTEMPA SC: данные заканчиваются на 1799,80 с',fontsize=13)
fig.savefig('cold_latest_oscillations.png',dpi=170)
fig.savefig('cold_latest_oscillations.pdf')
