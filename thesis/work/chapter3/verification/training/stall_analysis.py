"""Застревание оконного обучения: журналы окон 16 прогонов и тесты застрявших окон (04.10.2026).

Рабочий скрипт (не текст ВКР). Читает:
  data/raw/frozen/.../diagnostics.json — журналы попыток всех 16 прогонов (копии 03.10 19:00);
  /Users/suchotin/pinn/Supercritical_stability_PINN/stall_window_test_20261004/runs/*/result.json —
      тесты окон (оптимизатор как в прогонах; stall_window_test.py).
Пишет data/stall_analysis.json и tables/stall_analysis.md.
"""
import collections
import glob
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TESTS = Path('/Users/suchotin/pinn/Supercritical_stability_PINN/stall_window_test_20261004/runs')
CASES = ['K20_N0p5', 'K20_N1p0', 'K20_N1p5', 'K20_N2p0', 'K20_N2p5', 'K10_N1p5', 'K05_N1p5', 'K02_N1p5']


def frozen(case, var):
    if case == 'K20_N2p0':
        pat = ('cold_plenum_iapws95_20260929/results_cold_plena_eos95' if var == 'blasius'
               else 'cold_kirillov74_iapws95_20260929/results_cold_kirillov74')
    else:
        pat = f'churkin_matrix_20260929/{case}/{var}/results'
    return glob.glob(str(HERE/'data/raw/frozen'/pat/'before_adaptive_179104*'/'diagnostics.json'))[0]


def main():
    runs = {}
    for case in CASES:
        for var in ('blasius', 'kirillov'):
            rows = json.load(open(frozen(case, var)))
            acc = [r for r in rows if r.get('accepted')]
            dt = np.array([r['t1'] - r['t0'] for r in acc])
            t0 = np.array([r['t0'] for r in acc])
            k = next((i for i in range(len(dt) - 20) if np.all(dt[i:i + 20] < 0.05)), None)
            rec = dict(windows=len(acc), attempts=len(rows), stall_t=None)
            # переход на настройки продолжения от 30.09 (adaptive_acceptance: цель и порог остановки L-BFGS = допуск);
            # признак — поле acceptance_target в диагностике попытки
            ratio_of = lambda r: max(r['loss'], (r.get('fresh_audit') or {}).get('loss') or 0)/(r.get('acceptance_target') or 1e-7)
            sw = next((r['t0'] + 2 for r in rows if r.get('acceptance_target') is not None), None)
            bef = [r for r in acc if r.get('acceptance_target') is None]
            aft = [r for r in acc if r.get('acceptance_target') is not None]
            rec.update(switch_t=sw, ratio_median_before_switch=float(np.median([ratio_of(r) for r in bef])) if bef else None,
                       ratio_median_after_switch=float(np.median([ratio_of(r) for r in aft])) if aft else None,
                       max_window_before_switch=float(max(r['t1'] - r['t0'] for r in bef)) if bef else None)
            if k is not None:
                ts = float(t0[k])
                sel = acc[k:k + 20]
                parts = np.mean([r['parts'] for r in sel], 0)
                # окна за 30 с до застревания: функционал / допуск
                before = [r for r in acc if ts - 30 <= r['t0'] < ts]
                ratio = [r['loss']/(r.get('acceptance_target') or 1e-7) for r in before]
                pol = collections.Counter(r.get('optimizer_policy') or '?' for r in rows if ts - 30 <= r['t0'] < ts)
                tw = sel[0]['fresh_audit'].get('wall_closure', {}).get('wall_temperature_max_K')
                rec.update(stall_t=ts, share_mass=float(parts[0]/parts.sum()), share_energy=float(parts[1]/parts.sum()),
                           share_momentum=float(parts[2]/parts.sum()),
                           ratio_before_median=float(np.median(ratio)) if ratio else None,
                           ratio_before_min=float(np.min(ratio)) if ratio else None,
                           policy_before=dict(pol), hstar_max=sel[0]['fresh_audit']['hstar_max'],
                           wall_C=(tw - 273.15) if tw else None,
                           final_target=max((r.get('acceptance_target') or 1e-7) for r in rows))
            runs[f'{case}|{var}'] = rec
    tests = {}
    for f in sorted(TESTS.glob('*/result.json')):
        r = json.load(open(f))
        tests[f.parent.name] = dict(variant=r['variant'], optimizer=r.get('optimizer', 'nncg'), t0=r['t0_churkin'],
                                    window_s=r['window_s'], start_loss=r['before']['loss'],
                                    train_loss=r['metrics']['loss'], audit_loss=r['after']['loss'],
                                    parts=r['after']['parts'], minutes=r['wall_s']/60,
                                    target=r['settings']['target'], params=r['params'])
    out = dict(runs=runs, tests=tests)
    (HERE/'data'/'stall_analysis.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
    L = ['## Застревание в журналах 16 прогонов', '',
         'Переход — первая попытка с полем acceptance_target (настройки продолжения от 30.09: цель и порог остановки '
         'L-BFGS равны допуску, лестница допусков). Отношение — max(обучающий, контрольный)/допуск принятых окон.', '',
         '| Режим | Замыкание | Переход, с | Застрял на, с | Отношение до / после перехода (медианы) | Наибольшее окно до перехода, с | Доли функционала: масса / энергия / импульс | Функционал/допуск за 30 с до (медиана; мин.) | Итоговый допуск |',
         '|---|---|---|---|---|---|---|---|---|']
    for kk, v in runs.items():
        c, var = kk.split('|')
        after = f"{v['ratio_median_after_switch']:.2f}" if v['ratio_median_after_switch'] is not None else '—'
        head = (f"| {c} | {var} | {v['switch_t']:.1f} | " + ('нет' if v['stall_t'] is None else f"{v['stall_t']:.1f}") +
                f" | {v['ratio_median_before_switch']:.2f} / {after} | {v['max_window_before_switch']:.2f} |")
        if v['stall_t'] is None:
            L.append(head + ' | | |')
            continue
        L.append(head + f" {v['share_mass']:.2f} / {v['share_energy']:.2f} / {v['share_momentum']:.1e} | "
                 f"{v['ratio_before_median']:.2f}; {v['ratio_before_min']:.2f} | {v['final_target']:.0e} |")
    L += ['', '## Тесты окон', '',
          '| Тест | Вариант | Оптимизатор | t0, с | Окно, с | Допуск | Старт | Обучающий | Контрольный | Масса / энергия / импульс | мин |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for kk, v in tests.items():
        p = v['parts']
        L.append(f"| {kk} | {v['variant']} | {v['optimizer']} | {v['t0']:.2f} | {v['window_s']:.4f} | {v['target']:.0e} | "
                 f"{v['start_loss']:.2e} | {v['train_loss']:.2e} | {v['audit_loss']:.2e} | {p[0]:.1e} / {p[1]:.1e} / {p[2]:.1e} | {v['minutes']:.1f} |")
    (HERE/'tables'/'stall_analysis.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
