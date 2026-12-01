"""Разбор сравнений элементов оконной схемы с альтернативами (гипотезы 1–4; ВКР, п. 3.4).

Данные — копии каталогов cvh100:~/pinn/Supercritical_stability_PINN/filonenko_kirillov_20261004/K20_N2p0/ablation/*
в data/ablation/ (sync: см. --sync). Сценарий запуска — launch_ablation.sh, вариантов — ablation_variants.py.

Для каждого расчёта:
  обучение — дошёл до (τ, с), окон, попыток, отклонено %, время (сумма времени попыток), наименьшее окно,
             число окон, где понадобилось уточнение методом NNCG;
  постоянная мощность — инкремент и период по амплитуде моды ŵᴴ(U_θ(t) − U_θ(0)) на интервалах таблицы 3.12
             (2–7 с и 2–12 с) против собственных значений и численного решения; погрешность отклика расхода на
             импульс: max|(ṁ_θ − ṁ_θ(0)) − (ṁ − ṁ(0))| / max|ṁ − ṁ(0)|;
  рампа — отклонение расхода от численного решения на 128 и 512 объёмах на 2–20 и 20–100 с;
  глобальные балансы массы и энергии (дискретная и непрерывная форма) — наибольшие по модулю;
  скачок решения на стыках окон (штраф за начальное условие).
Запуск: python ablation_analysis.py [--sync]
"""
import argparse
import json
import subprocess
import sys

import numpy as np

sys.argv, _argv = sys.argv[:1], sys.argv
import build_report as br                      # noqa: E402
sys.argv = _argv

p = argparse.ArgumentParser()
p.add_argument('--sync', action='store_true')
a = p.parse_args()
ROOT = br.DATA/'ablation'
if a.sync:
    ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run(['rsync', '-a', '--exclude', '.training.lock', '--exclude', '*.writing',
                    'cvh100:~/pinn/Supercritical_stability_PINN/filonenko_kirillov_20261004/K20_N2p0/ablation/',
                    str(ROOT) + '/'], check=True)

VARIANTS = [('baseline', 'baseline'), ('pointwise', 'pointwise'), ('ic1', 'ic_penalty, λ = 1'),
            ('ic1000', 'ic_penalty, λ = 1000'), ('mlp', 'mlp'), ('lbfgs', 'lbfgs_only')]
TESTS = [('f1500', 1500, (2., 7.)), ('f1760', 1760, (2., 12.)), ('r100', None, None)]
CASE = 'K20_N2p0'


def load_run(d):
    st = json.load(open(d/'state.json'))
    dg = json.load(open(d/'diagnostics.json'))
    acc = [x for x in dg if x.get('accepted')]
    L = np.array([x['t1'] - x['t0'] for x in acc]) if acc else np.array([np.nan])
    nncg = sum(1 for x in dg if isinstance(x.get('extra_optimizer'), dict))
    res = dict(status=st['status'], tau=st['accepted_tau_s'], windows=len(acc), attempts=len(dg),
               rejected=100*(len(dg) - len(acc))/max(1, len(dg)),
               hours=sum(float(x.get('seconds') or 0) for x in dg)/3600, min_window=float(np.nanmin(L)),
               nncg_attempts=nncg, error=st.get('error') or st.get('failure'))
    jumps = np.array([x.get('ic_jump', [0., 0.]) for x in acc]) if acc else np.zeros((1, 2))
    res['ic_jump_max'] = jumps.max(0).tolist()
    res['ic_jump_inlet_flow_sum_kg_s'] = float(sum(x.get('ic_jump_inlet_flow_kg_s', 0.) for x in acc))
    if (d/'balances.npz').exists():
        b = np.load(d/'balances.npz')
        res['balance_max'] = {k: float(np.abs(b[k]).max()) for k in b.files if k != 't'}
        res['balance_mean'] = {k: float(np.abs(b[k]).mean()) for k in b.files if k != 't'}
    tr = np.load(d/'trace.npz')['trace']
    t, i = np.unique(np.round(tr[:, 0], 9), return_index=True)
    res['_t'], res['_m'] = t, tr[i, 1]
    if (d/'state_trace.npz').exists():
        s = np.load(d/'state_trace.npz')
        ts, j = np.unique(np.round(s['t'], 9), return_index=True)
        res['_st'] = dict(t=ts, h=s['h'][j], G=s['G'][j])
    return res


def fixed_metrics(res, regime, interval):
    z = np.load(br.DATA/'fixed'/f'FK_{CASE}_{regime}_n128.npz')
    info = json.load(open(br.DATA/'fixed'/f'FK_{CASE}_{regime}_n128.json'))
    yl = z['yl_re'] + 1j*z['yl_im']
    num_t, num_a = z['tau'], z['a_re'] + 1j*z['a_im']
    st = res['_st']
    U = np.c_[st['h'], st['G'].mean(1)]
    a_p = (U - U[0][None, :]) @ yl.conj()
    t0, t1 = interval
    out = dict(sigma=info['sigma'], period=info['period'])
    if st['t'][-1] >= t1 - .1:                      # состояние сохраняется через 0,05 с, последний момент < t1
        out['pinn_sigma'], _, out['pinn_period'] = br.modal_fit(st['t'], a_p, t0, t1)
    out['num_sigma'], _, out['num_period'] = br.modal_fit(num_t, num_a, t0, t1)
    tm = num_t
    mn = z['mdot_in']
    k = (res['_t'] >= 0) & (res['_t'] <= min(res['_t'][-1], tm[-1]))
    resp_p = res['_m'][k] - res['_m'][0]
    resp_n = np.interp(res['_t'][k], tm, mn) - mn[0]
    out['response_error'] = float(np.abs(resp_p - resp_n).max()/np.abs(mn - mn[0]).max())
    ki = (res['_t'][k] >= t0) & (res['_t'][k] <= t1)
    if ki.any():                                    # на интервале оценки, относительно размаха отклика там же
        out['response_error_interval'] = float(np.abs(resp_p - resp_n)[ki].max()/np.abs(resp_n[ki]).max())
    out['steady_offset'] = float(res['_m'][0]/mn[0] - 1)
    return out


def ramp_metrics(res):
    out = {}
    for n in (128, 512):
        ti, mi, _, _ = br.integ(CASE, n)
        for name, (lo, hi) in (('fast', (2., 20.)), ('slow', (20., 100.))):
            t = res['_t'] + 2.
            k = (t >= lo) & (t <= min(hi, t[-1]))
            if k.sum() < 3:
                continue
            dlt = 100*(res['_m'][k]/np.interp(t[k], ti, mi) - 1)
            out[f'n{n}_{name}'] = dict(mean_abs=float(np.abs(dlt).mean()), max_abs=float(np.abs(dlt).max()))
    return out


summary = {}
print('вариант | опыт | состояние, τ | окон/попыток, откл. % | ч | мин. окно | NNCG | метрики')
for key, label in VARIANTS:
    for test, regime, interval in TESTS:
        d = ROOT/f'{key}_{test}'
        if not (d/'state.json').exists():
            continue
        res = load_run(d)
        if test == 'r100':
            res['metrics'] = ramp_metrics(res)
        elif '_st' in res:
            res['metrics'] = fixed_metrics(res, regime, interval)
        row = {k: v for k, v in res.items() if not k.startswith('_')}
        summary[f'{key}_{test}'] = row
        m = row.get('metrics', {})
        if test == 'r100':
            text = '; '.join(f"{k}: {v['mean_abs']:.4f}/{v['max_abs']:.3f} %" for k, v in m.items())
        else:
            text = (f"σ̂ {m.get('pinn_sigma', float('nan')):+.4f} (σ {m.get('sigma', 0):+.4f}, числ. "
                    f"{m.get('num_sigma', 0):+.4f}); P̂ {m.get('pinn_period', float('nan')):.3f} (P {m.get('period', 0):.3f}); "
                    f"отклик {100*m.get('response_error', float('nan')):.2f} % (на интервале "
                    f"{100*m.get('response_error_interval', float('nan')):.2f} %); смещ. {100*m.get('steady_offset', 0):+.3f} %")
        bal = row.get('balance_max', {})
        print(f"{label} | {test} | {row['status']}, {row['tau']:.2f} | {row['windows']}/{row['attempts']}, "
              f"{row['rejected']:.1f} | {row['hours']:.2f} | {row['min_window']:.4f} | {row['nncg_attempts']} | {text} | "
              f"баланс m_d {bal.get('mass_d', 0):.1e} e_d {bal.get('energy_d', 0):.1e} m_c {bal.get('mass_c', 0):.1e} "
              f"e_c {bal.get('energy_c', 0):.1e} | скачок {row['ic_jump_max'][0]:.1e}, {row['ic_jump_max'][1]:.1e}")
json.dump(summary, open(br.HERE/'ablation.json', 'w'), indent=1, ensure_ascii=False)
