"""Воспроизводимость: повторы одного и того же участка расчёта, найденные в данных проекта.

Отдельных повторных обучений одного окна со случайной переинициализацией в 16 расчётах нет:
начальное приближение окна — копия сети предыдущего окна (`WindowPINN`, NB [яч. 18]),
случайная инициализация (зерно 42) только у первого окна. Поэтому сравниваются:

A. Первые окна холодного старта K20/N2,0, посчитанные дважды с одинаковыми начальными весами
   (зерно 42): дымовые прогоны на CPU (смоук-тесты пакетов CP, CK, TR) и рабочие расчёты на GPU.
B. Продолжения одного и того же принятого состояния разными раннерами:
   B1 — «фаза 3» (K20A/SKA run_fast.py, 02.10 13:00–03.10 02:51, откатана) против run_nncg.py
        (03.10 02:51–18:29, сохранена) от точки восстановления;
   B2 — «ускоренное завершение» (02.10 20:17–22:00, отклонено) против фазы 3 после 22:59 от
        состояния 02.10 20:17;
   B3 — C¹-раннер (03.10 18:30–19:00, отклонён) против run_nncg.py после 19:00 от состояния 18:29.
Сравниваются только траектории расхода (trace.npz: τ, ṁ_вх, ṁ_вых), без чекпойнтов.

Запуск: /Users/suchotin/pinn/.venv/bin/python -B work/chapter3/verification/training/repro_analysis.py
"""
from pathlib import Path
import glob
import json

import numpy as np

HERE = Path(__file__).resolve().parent
THESIS = HERE.parents[3]
P = Path('/Users/suchotin/pinn/Supercritical_stability_PINN')
FROZEN = HERE/'data/raw/frozen'
C1 = THESIS/'work/chapter3/data/cluster_status/new_runners'
CASES = ['K02_N1p5', 'K05_N1p5', 'K10_N1p5', 'K20_N0p5', 'K20_N1p0', 'K20_N1p5', 'K20_N2p0', 'K20_N2p5']


def frozen(case, variant):
    if case == 'K20_N2p0':
        pat = ('cold_plenum_iapws95_20260929/results_cold_plena_eos95' if variant == 'blasius'
               else 'cold_kirillov74_iapws95_20260929/results_cold_kirillov74')
    else:
        pat = f'churkin_matrix_20260929/{case}/{variant}/results'
    d = Path(glob.glob(str(FROZEN/pat/'before_adaptive_179104*'))[0])
    tr = np.load(d/'trace.npz')['trace']
    rows = [r for r in json.loads((d/'diagnostics.json').read_text()) if r['accepted']]
    q = [dict(t0=r['t0']+2, t1=r['t1']+2, checked_loss=max(r['loss'], r['fresh_audit']['loss']),
              target=r.get('acceptance_target', 1e-7)) for r in rows]
    return tr, q


def snap(name, case, variant):
    d = P/name/'snapshot'/case/variant
    return np.load(d/'trace.npz')['trace'], json.loads((d/'quality.json').read_text())


def compare(a, b, start_churkin, qa=None, qb=None):
    """a, b — trace (τ, ṁ_вх, ṁ_вых); общая часть до start должна совпадать."""
    s = start_churkin-2.
    na = np.searchsorted(a[:, 0], s+1e-9)
    nb = np.searchsorted(b[:, 0], s+1e-9)
    prefix_equal = bool(na == nb and np.array_equal(a[:na], b[:nb]))
    prefix_max = float(np.abs(a[:min(na, nb), 1:]-b[:min(na, nb), 1:]).max()) if min(na, nb) else None
    e = min(a[-1, 0], b[-1, 0])
    out = dict(start_churkin=start_churkin, prefix_rows_equal=prefix_equal, prefix_max_abs_diff=prefix_max,
               end_a_churkin=float(a[-1, 0]+2), end_b_churkin=float(b[-1, 0]+2))
    if e <= s+1e-6:
        out.update(overlap_s=0.)
        return out
    grid = np.union1d(a[(a[:, 0] >= s-1e-12) & (a[:, 0] <= e+1e-12), 0], b[(b[:, 0] >= s-1e-12) & (b[:, 0] <= e+1e-12), 0])
    ia = np.c_[np.interp(grid, a[:, 0], a[:, 1]), np.interp(grid, a[:, 0], a[:, 2])]
    ib = np.c_[np.interp(grid, b[:, 0], b[:, 1]), np.interp(grid, b[:, 0], b[:, 2])]
    d = ia-ib
    ga, gb = ia.mean(1), ib.mean(1)
    dg = ga-gb
    k = int(np.abs(dg).argmax())
    out.update(overlap_s=float(e-s), points=len(grid),
               max_abs_d_in=float(np.abs(d[:, 0]).max()), max_abs_d_out=float(np.abs(d[:, 1]).max()),
               max_abs_d_mean=float(np.abs(dg).max()), t_max_d_mean=float(grid[k]+2),
               rel_max_d_mean=float(np.abs(dg).max()/np.abs(gb).mean()),
               rms_d_mean=float(np.sqrt(np.mean(dg**2))), mean_flow=float(gb.mean()),
               end_d_mean=float(dg[-1]), end_rel_d_mean=float(dg[-1]/gb[-1]))
    for tag, q in [('a', qa), ('b', qb)]:
        if q is None:
            continue
        w = [x for x in q if x['t1'] > start_churkin+1e-9 and x['t0'] < e+2-1e-9]
        if w:
            out[f'windows_{tag}'] = len(w)
            out[f'target_{tag}'] = [min(x['target'] for x in w), max(x['target'] for x in w)]
            out[f'max_checked_{tag}'] = max(x['checked_loss'] for x in w)
    return out


def part_a():
    res = {}
    prod_b, qb = frozen('K20_N2p0', 'blasius')
    prod_k, qk = frozen('K20_N2p0', 'kirillov')
    for name, smoke, prod, q in [('CP_smoke_cpu', 'cold_plenum_iapws95_20260929/smoke_cold_cpu', prod_b, qb),
                                 ('CK_cpu_smoke_final', 'cold_kirillov74_iapws95_20260929/cpu_smoke_final', prod_k, qk),
                                 ('TR_cpu_smoke', 'training_resume_20260929/cpu_smoke', prod_k, qk)]:
        tr = np.load(P/smoke/'trace.npz')['trace']
        diag = json.loads((P/smoke/'diagnostics.json').read_text())
        man = json.loads((P/smoke/'manifest.json').read_text())
        first = [r for r in diag if r['accepted']][0]
        e1 = first['t1']
        m = tr[:, 0] <= e1+1e-12
        ip = np.c_[np.interp(tr[m, 0], prod[:, 0], prod[:, 1]), np.interp(tr[m, 0], prod[:, 0], prod[:, 2])]
        d1 = np.abs(tr[m, 1:]-ip)
        e2 = min(tr[-1, 0], 0.5)
        m2 = tr[:, 0] <= e2+1e-12
        ip2 = np.c_[np.interp(tr[m2, 0], prod[:, 0], prod[:, 1]), np.interp(tr[m2, 0], prod[:, 0], prod[:, 2])]
        d2 = np.abs(tr[m2, 1:]-ip2)
        windows_smoke = [(r['t0'], r['t1']) for r in diag if r['accepted']]
        res[name] = dict(device=man['device'], lbfgs=man['lbfgs'], lm_evals=man['lm_evals'],
                         smoke_windows=windows_smoke, prod_windows=[(x['t0']-2, x['t1']-2) for x in q[:2]],
                         smoke_first_loss=max(first['loss'], first['fresh_audit']['loss']),
                         prod_first_loss=q[0]['checked_loss'],
                         first_window_max_abs_diff=float(d1.max()),
                         first_window_rel=float((d1/np.abs(tr[m, 1:])).max()),
                         to_0p5_max_abs_diff=float(d2.max()), to_0p5_rel=float((d2/np.abs(tr[m2, 1:])).max()),
                         mean_flow=float(tr[m2, 1:].mean()))
    return res


def part_b():
    acc = {(r['case'], r['variant']): r['restore_churkin_s'] for r in
           json.loads((P/'acceleration_restore_all_20261003/rollback.json').read_text())['runs']}
    acc.update({(r['case'], r['variant']): r['restore_churkin_s'] for r in
                json.loads((P/'kirillov_restore_20261003/rollback.json').read_text())['runs']})
    rg = json.loads((P/'run_graphs_20261002_rollback/snapshot/index.json').read_text())
    point_2017 = {(r['case_id'], r['variant']): r['accepted_churkin_s'] for r in rg['runs']}
    comp_ix = {(r['case_id'], r['variant']): r for r in
               json.loads((P/'run_graphs_20261002_completion/snapshot/index.json').read_text())['runs']}
    b1, b2, b3 = {}, {}, {}
    for case in CASES:
        for variant in ['blasius', 'kirillov']:
            key = f'{case}/{variant}'
            nn_tr, nn_q = frozen(case, variant)
            p3_tr, p3_q = snap('run_graphs_20261003_023407', case, variant)
            b1[key] = compare(p3_tr, nn_tr, acc[(case, variant)], p3_q, nn_q)
            if not comp_ix[(case, variant)]['separate_recovery']:
                cp_tr, cp_q = snap('run_graphs_20261002_completion', case, variant)
                b2[key] = compare(cp_tr, p3_tr, point_2017[(case, variant)], cp_q, p3_q)
            if variant == 'blasius' and case.startswith('K20'):
                c1 = np.load(C1/f'c1_traces/128_{case}_blasius/trace.npz')['trace']
                st = json.loads((C1/f'causal_fast_20261003/runs/128_{case}_blasius/state.json').read_text())
                after_tr, after_q = snap('run_graphs_20261003_202320', case, variant)
                start = nn_tr[-1, 0]+2
                r = compare(c1, after_tr, start, None, after_q)
                r['c1_target_1847'] = st.get('acceptance_target')
                b3[key] = r
    return b1, b2, b3


def main():
    out = dict(A_same_initial_weights=part_a())
    out['B1_phase3_vs_nncg'], out['B2_completion_vs_phase3'], out['B3_c1_vs_nncg'] = part_b()
    (HERE/'data/repro_metrics.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out['A_same_initial_weights'], indent=1))
    for part in ['B1_phase3_vs_nncg', 'B2_completion_vs_phase3', 'B3_c1_vs_nncg']:
        print('==', part)
        for k, r in out[part].items():
            if r.get('overlap_s', 0) <= 0:
                print(f"  {k:20s} start={r['start_churkin']:.3f} prefix_eq={r['prefix_rows_equal']} overlap=0")
                continue
            print(f"  {k:20s} start={r['start_churkin']:.3f} prefix_eq={r['prefix_rows_equal']} "
                  f"ov={r['overlap_s']:.3f}s maxdG={r['max_abs_d_mean']:.3e} rel={r['rel_max_d_mean']:.2e} "
                  f"rms={r['rms_d_mean']:.2e} end_rel={r['end_rel_d_mean']:.2e} "
                  f"tgtA={r.get('target_a')} tgtB={r.get('target_b')} wA={r.get('windows_a')} wB={r.get('windows_b')}")


if __name__ == '__main__':
    main()
