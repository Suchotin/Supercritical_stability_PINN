from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v13_physics_base import load_v13
ns=load_v13();a=np.load('cold_live_trace.npz')['trace'];_,ix=np.unique(a[:,0],return_index=True);a=a[np.sort(ix)]
t=a[:,0]+2
f=ns['forcing']
fig,ax=plt.subplots(3,1,figsize=(11,8),layout='constrained')
ax[0].plot(t,a[:,1],label='PINN: вход');ax[0].plot(t,a[:,2],label='PINN: выход')
m=f.time<=t[-1];ax[0].plot(f.time[m],f.flow_in[m],'--',alpha=.7,label='Исходный ряд Чуркина: вход')
ax[0].set(ylabel='Расход, кг/с',title='Холодная нейронная траектория с исходной рампой')
ax[1].plot(t,np.interp(t,f.time,f.power)/1000,color='tab:red');ax[1].set(ylabel='Мощность, кВт')
mask=t>=max(0,t[-1]-100)
ax[2].plot(t[mask],a[mask,1],label='PINN: вход');ax[2].plot(t[mask],a[mask,2],label='PINN: выход')
ax[2].set(xlabel='Время Excel, с (τ + 2)',ylabel='Расход, кг/с',title='Последние 100 с: исходный сигнал без удаления тренда')
for a in ax:a.grid(alpha=.2)
ax[0].legend();ax[2].legend();fig.savefig('cold_live_progress.png',dpi=150)
print('Trace ends at Excel seconds',t[-1])
