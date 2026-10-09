"""Overlay one old v13 trace, current full-momentum trace, and Churkin data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INPUT = Path('/tmp/pinn_plot_inputs')
OLD = INPUT/'results_v13_cold_tol1e7_20260916/trace.npz'
NEW = INPUT/'cold_full_momentum_20260928/results_cold_full_momentum/continuous_networks.pt'
XLSX = INPUT/'Churkin-Kout20-Nspc2.0-Transient-Water-Vertical.xlsx'
OUT = HERE/'cold_run_comparison_20260928'


def average_trace(array):
    return array[:, 0], .5*(array[:, 1]+array[:, 2])


def main():
    old = np.load(OLD)['trace']
    ck = torch.load(NEW, map_location='cpu', weights_only=True)
    new = ck['trace'].detach().cpu().numpy()
    raw = pd.read_excel(XLSX, sheet_name='Water-2.0-V')
    raw = raw[['Time [s]', 'Flow-in [kg/s]', 'Flow-out [kg/s]']].dropna()
    t_ref = raw['Time [s]'].to_numpy(float)
    m_ref = .5*(raw['Flow-in [kg/s]'].to_numpy(float)+raw['Flow-out [kg/s]'].to_numpy(float))
    t_old, m_old = average_trace(old)
    t_new, m_new = average_trace(new)
    # The neural traces define tau=0 at the beginning of heating, i.e. XLSX t=2 s.
    offset = 2.
    fig, ax = plt.subplots(figsize=(13, 6.2), layout='constrained')
    ax.plot(t_ref, m_ref, color='#161616', lw=1.3, label='Чуркин / TEMPA-SC: средний расход')
    ax.plot(t_old+offset, m_old, color='#cb5b3b', lw=1.25, alpha=.9,
            label=f'Прежний сохранённый v13: до {t_old[-1]+offset:.1f} с')
    ax.plot(t_new+offset, m_new, color='#007e8a', lw=1.45,
            label=f'Текущий v13 с полным импульсом: до {t_new[-1]+offset:.2f} с')
    ax.axvline(offset, color='#777', lw=.9, ls=':', label='Начало нагрева')
    ax.axvline(t_new[-1]+offset, color='#007e8a', lw=.85, ls=':')
    ax.set(xlim=(0, max(t_ref.max(), t_old[-1]+offset)), ylim=(0, max(m_ref.max(),m_old.max(),m_new.max())*1.06),
           xlabel='Время по XLSX Чуркина, с', ylabel='Средний расход, кг/с',
           title='Kout = 20, Nspc = 2.0: расход от холодного старта')
    ax.grid(alpha=.22)
    ax.legend(loc='upper right', fontsize=9)
    fig.savefig(OUT.with_suffix('.png'), dpi=180)
    fig.savefig(OUT.with_suffix('.pdf'))
    plt.close(fig)
    info = dict(case='Kout20-Nspc2.0', plotted_quantity='0.5*(flow-in + flow-out)',
                x_axis='Churkin XLSX time; neural tau shifted by +2 s',
                chukrin_points=len(t_ref), old_trace_points=len(t_old), new_trace_points=len(t_new),
                old_end_tau_s=float(t_old[-1]),new_end_tau_s=float(t_new[-1]),
                old_end_churkin_s=float(t_old[-1]+offset),new_end_churkin_s=float(t_new[-1]+offset),
                new_physics_id=ck.get('physics_id'),new_target_tau_s=1848.,
                note='The two neural histories use different physics; this plot is a comparison, not an error metric.')
    OUT.with_suffix('.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
    print(json.dumps(info,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
