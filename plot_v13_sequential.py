from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from v13_sequential import sample_run

def plot_results(out,sys):
    out=Path(out)
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    colors=['#2877b7','#d55531']
    for j,regime in enumerate([1500,1760]):
        d=np.load(out/f'n128_t{regime}_dt0.5.npz')
        t=np.linspace(0,float(d['t'][-1]),1601);y=sample_run(d,t);steady=d['steady'];kg=float(d['kflow'])
        ax[0,j].plot(t,(y[:,-1]-steady[-1])*kg*1e6,color=colors[j],label='Вход')
        ax[0,j].plot(t,(y[:,127]-steady[127])*kg*1e6,color=colors[j],ls='--',alpha=.6,label='Выход')
        ref=out/f'reference_{regime}.npz'
        if ref.exists():
            r=np.load(ref);ax[0,j].plot(r['t'][::4],(r['y'][::4,-1]-steady[-1])*kg*1e6,'o',mfc='none',ms=4,color='#222222',label='Radau: вход')
        lam=d['eigenvalue'];a=np.abs((y-steady)@d['projection'])
        ax[1,0].semilogy(t,a/a[0],color=colors[j],label=f'{regime} с: σ = {lam.real:+.4f} с⁻¹')
        ax[0,j].set(title=f'Мощность режима {regime} с — '+('затухание' if j==0 else 'рост'),xlabel='Время после возмущения, с',ylabel='Отклонение расхода, мг/с')
        ax[0,j].legend(fontsize=8)
    ax[1,0].set(xlabel='Время после возмущения, с',ylabel='Амплитуда моды / начальная',title='Знак роста воспроизводится сетью',ylim=(1e-5,30));ax[1,0].legend(fontsize=8)
    d=np.load(out/'n128_t1760_dt0.5.npz');t=np.linspace(0,float(d['t'][-1]),801);delta=sys.sp(sample_run(d,t)[:,128:256])-sys.sp(d['steady'][128:256])
    im=ax[1,1].pcolormesh(t,(np.arange(128)+.5)/128,delta.T,cmap='RdBu_r',shading='auto',vmin=-np.abs(delta).max(),vmax=np.abs(delta).max())
    fig.colorbar(im,ax=ax[1,1],label='Отклонение ρ*')
    ax[1,1].set(title='Пространственно-временная волна плотности',xlabel='Время после возмущения, с',ylabel='z/L')
    for a in [ax[0,0],ax[0,1],ax[1,0]]:a.grid(alpha=.2)
    fig.suptitle('DWO из балансов v13: последовательная нейронная коллокация\n128 CV · окно 0,5 с · постоянная мощность · без обучения по расходу',fontsize=13)
    fig.savefig(out/'dwo_verified.png',dpi=180)
    return fig

if __name__=='__main__':
    from run_v13_sequential import load_v13,BASE
    from v13_sequential import V13System
    plot_results(BASE/'results_v13_sequential',V13System(load_v13()))
