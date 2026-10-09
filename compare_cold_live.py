import numpy as np,json
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(2,1,figsize=(11,7),layout='constrained')
report={}
for file,label in [('cold_live_trace.npz','Окно 1 с'),('cold_refined_live_trace.npz','Окно 0,5 с')]:
 a=np.load(file)['trace'];t,idx=np.unique(a[:,0],return_index=True);g=a[idx,1];m=t>=1750;t=t[m];g=g[m]
 residual=g-np.polyval(np.polyfit(t-t[0],g,2),t-t[0])
 peaks,_=find_peaks(residual,prominence=max(np.ptp(residual)*.01,1e-7),distance=max(1,int(2/np.median(np.diff(t)))))
 troughs,_=find_peaks(-residual,prominence=max(np.ptp(residual)*.01,1e-7),distance=max(1,int(2/np.median(np.diff(t)))))
 ax[0].plot(t,g,label=label)
 ax[1].plot(t,residual*1000,label=label);ax[1].plot(t[peaks],residual[peaks]*1000,'o',ms=4)
 report[label]=dict(end=float(t[-1]),peaks=t[peaks].tolist(),troughs=t[troughs].tolist(),period_median=float(np.median(np.diff(t[peaks]))) if len(peaks)>1 else None,
                    detrended_range=float(np.ptp(residual)))
ax[0].set(ylabel='Входной расход, кг/с',title='Холодный старт: два продолжения из общего профиля на 1750 с')
ax[1].set(xlabel='Время от начала рампы, с',ylabel='Отклонение от квадратичного тренда, г/с',title='Диагностика колебаний; тренд удалён только при анализе')
for a in ax:a.grid(alpha=.2);a.legend()
fig.savefig('cold_first_oscillations.png',dpi=170)
open('cold_first_oscillations.json','w').write(json.dumps(report,ensure_ascii=False,indent=2));print(report)
