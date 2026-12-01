"""Диагностика обучения и затраты 16 нейросетевых расчётов (8 режимов × Блазиус/Кириллов).

Рабочий скрипт к главе 3 (задачи 3 и 6 п. 1.7). Читает только локальные копии:
  data/raw/frozen/...      — резервные копии каталогов вывода, сделанные раннером 03.10 в 19:00
                             (состояние старого раннера на момент его остановки в 18:29; копия с
                             cvh100 через `tar -czf -`, только чтение);
  ../../data/pinn_snapshot — снимок 18:27 (по нему построено сравнение results-k20.md);
  ../../data/raw/snapshot_20261003_1827.tar — launch.json всех 16 расчётов (сессия 02:51);
  P/acceleration_restore_all_20261003/rollback.json, P/kirillov_restore_20261003/rollback.json —
                             точки восстановления 03.10 02:47–02:51.
Пишет data/training_metrics.json и data/training_windows.npz (для рисунка).

Запуск: /Users/suchotin/pinn/.venv/bin/python -B work/chapter3/verification/training/training_analysis.py
"""
from pathlib import Path
import glob
import json
import math
import tarfile

import numpy as np

HERE = Path(__file__).resolve().parent
THESIS = HERE.parents[3]
P = Path('/Users/suchotin/pinn/Supercritical_stability_PINN')
FROZEN = HERE/'data/raw/frozen'
SNAP = THESIS/'work/chapter3/data/pinn_snapshot'
SNAP_TAR = THESIS/'work/chapter3/data/raw/snapshot_20261003_1827.tar'
K20_METRICS = THESIS/'work/chapter3/data/k20_metrics.json'
OUT = HERE/'data'

CASES = ['K02_N1p5', 'K05_N1p5', 'K10_N1p5', 'K20_N0p5', 'K20_N1p0', 'K20_N1p5', 'K20_N2p0', 'K20_N2p5']
VARIANTS = ['blasius', 'kirillov']
BASE_TARGET = 1e-7
MIN_WINDOW = 0.0078125
NO_OPT_SECONDS = 0.4   # попытка без единого шага оптимизатора: только оценка невязки (обычно < 0,35 с)


def frozen_dir(case, variant):
    if case == 'K20_N2p0':
        pattern = ('cold_plenum_iapws95_20260929/results_cold_plena_eos95' if variant == 'blasius'
                   else 'cold_kirillov74_iapws95_20260929/results_cold_kirillov74')
    else:
        pattern = f'churkin_matrix_20260929/{case}/{variant}/results'
    found = glob.glob(str(FROZEN/pattern/'before_adaptive_179104*'))
    assert len(found) == 1, (case, variant, found)
    return Path(found[0])


def physical_failure(audit, kirillov):
    for key in ['finite', 'inside_tabulated_EOS', 'forward_flow']:
        if audit.get(key) is not True:
            return key
    if kirillov or 'wall_closure' in audit:
        if audit.get('wall_closure', {}).get('valid') is not True:
            return 'wall_closure'
    return None


def checked(row):
    a = (row.get('fresh_audit') or {}).get('loss')
    b = row.get('loss')
    if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
        return None
    return max(a, b)


def method(row, first):
    extra = row.get('extra_optimizer')
    tag = []
    if first:
        tag.append('Adam')
    if isinstance(extra, dict) and 'nfev' in extra:
        return '+'.join(tag+['L-BFGS', 'LM'])
    if isinstance(extra, dict) and extra.get('method') == 'NNCG':
        return '+'.join(tag+['L-BFGS', 'NNCG'])
    if extra is not None:
        raise ValueError(f'unknown extra optimizer {extra}')
    if row.get('optimizer_policy') and (row.get('seconds') or 0.) < NO_OPT_SECONDS and not first:
        return 'none'
    return '+'.join(tag+['L-BFGS'])


def quantiles(x, q=(0, 10, 25, 50, 75, 90, 99, 100)):
    x = np.asarray(x, float)
    return {str(k): float(v) for k, v in zip(q, np.percentile(x, q))} if len(x) else None


def analyse(case, variant, restore_tau, launches, k20_end=None):
    folder = frozen_dir(case, variant)
    rows = json.loads((folder/'diagnostics.json').read_text())
    state = json.loads((folder/'state.json').read_text())
    policy = json.loads((folder/'acceptance_policy.json').read_text())
    trace = np.load(folder/'trace.npz')['trace']
    kir = variant == 'kirillov'
    # --- разметка строк
    for i, r in enumerate(rows):
        r['_i'] = i
        r['_target'] = r.get('acceptance_target', BASE_TARGET)
        r['_checked'] = checked(r)
        r['_phys'] = physical_failure(r.get('fresh_audit') or {}, kir) if not r['accepted'] else None
        r['_sec'] = r.get('seconds') if r.get('seconds') is not None else 0.
    acc = [r for r in rows if r['accepted']]
    assert len(acc) == state['windows'], (case, variant, len(acc), state['windows'])
    # непрерывность принятой истории и совпадение с концом траектории
    for a, b in zip(acc, acc[1:]):
        assert abs(a['t1']-b['t0']) < 1e-9, (case, variant, a['t1'], b['t0'])
    assert abs(acc[0]['t0']) < 1e-12 and abs(acc[-1]['t1']-trace[-1, 0]) < 1e-7
    assert abs(acc[-1]['t1']+2-state['accepted_churkin_s']) < 1e-7
    for r in acc:
        assert r['_checked'] is not None and r['_checked'] <= r['_target']*(1+1e-12), (case, variant, r['t0'])
        if 'acceptance_target' not in r:
            assert r['_checked'] <= BASE_TARGET
    # --- отклонённые попытки и повторно обученные окна
    rej = [r for r in rows if not r['accepted']]
    reasons = {'residual': 0, 'forward_flow': 0, 'inside_tabulated_EOS': 0, 'finite': 0, 'wall_closure': 0}
    for r in rej:
        reasons[r['_phys'] or 'residual'] += 1
    shorten = same = other = 0
    for r in rej:
        nxt = rows[r['_i']+1] if r['_i']+1 < len(rows) else None
        if nxt is None:
            other += 1     # последняя попытка (остановка расчёта)
        elif abs(nxt['t0']-r['t0']) > 1e-9:
            other += 1
        elif (nxt['t1']-nxt['t0']) < (r['t1']-r['t0'])*(1-1e-9):
            shorten += 1
        else:
            same += 1
    retrained, attempts_per = [], []
    for r in acc:
        k, n = r['_i']-1, 0
        while k >= 0 and not rows[k]['accepted'] and abs(rows[k]['t0']-r['t0']) < 1e-9:
            n += 1
            k -= 1
        attempts_per.append(n+1)
        retrained.append(n > 0)
    retrained = np.array(retrained)
    attempts_per = np.array(attempts_per)
    # --- окна
    t0 = np.array([r['t0'] for r in acc])+2.
    t1 = np.array([r['t1'] for r in acc])+2.
    dt = t1-t0
    L = np.array([r['_checked'] for r in acc])
    tgt = np.array([r['_target'] for r in acc])
    meth = np.array([method(r, i == 0) for i, r in enumerate(acc)])
    sec_acc = np.array([r['_sec'] for r in acc])
    sec_rej = np.array([r['_sec'] for r in rej])
    span = t1[-1]-t0[0]

    def window_block(mask):
        if mask.sum() == 0:
            return None
        d, l, g = dt[mask], L[mask], tgt[mask]
        strict = g <= BASE_TARGET*(1+1e-12)
        relaxed = ~strict
        levels = {}
        for v in sorted(set(np.round(g, 15))):
            m = np.isclose(g, v, rtol=1e-9, atol=0)
            levels[f'{v:.0e}'] = dict(windows=int(m.sum()), seconds=float(d[m].sum()),
                                      t_from=float(t0[mask][m].min()), t_to=float(t1[mask][m].max()))
        ratio = l/g
        meth_m = meth[mask]
        methods = {k: dict(windows=int((meth_m == k).sum()), seconds=float(d[meth_m == k].sum()))
                   for k in sorted(set(meth_m))}
        sa, sr_mask = sec_acc[mask], None
        return dict(
            windows=int(mask.sum()), physical_s=float(d.sum()),
            t_from=float(t0[mask].min()), t_to=float(t1[mask].max()),
            dt_quantiles=quantiles(d), dt_mean=float(d.mean()),
            min_windows=int(np.isclose(d, MIN_WINDOW, rtol=1e-6).sum()),
            share_time_dt_ge_1s=float(d[d >= 1-1e-9].sum()/d.sum()),
            share_windows_dt_ge_1s=float((d >= 1-1e-9).mean()),
            windows_dt_lt_0p1=int((d < .1).sum()),
            strict_windows=int(strict.sum()), strict_share_windows=float(strict.mean()),
            strict_share_time=float(d[strict].sum()/d.sum()),
            relaxed_windows=int(relaxed.sum()),
            first_relaxed_t0=float(t0[mask][relaxed].min()) if relaxed.any() else None,
            max_target=float(g.max()), levels=levels,
            loss_quantiles=quantiles(l), loss_over_base_quantiles=quantiles(l/BASE_TARGET),
            ratio_quantiles=quantiles(ratio), ratio_lt_0p4=float((ratio < .4).mean()),
            ratio_lt_0p1=float((ratio < .1).mean()), ratio_gt_0p9=float((ratio > .9).mean()),
            strict_ratio_quantiles=quantiles(ratio[strict]) if strict.any() else None,
            methods=methods,
            retrained_windows=int(retrained[mask].sum()), retrained_share=float(retrained[mask].mean()),
            retrained_time_share=float(d[retrained[mask]].sum()/d.sum()),
            max_attempts_per_window=int(attempts_per[mask].max()),
            train_seconds_accepted=float(sa.sum()),
            sec_per_window_mean=float(sa.mean()), sec_per_window_median=float(np.median(sa)),
            sec_per_window_quantiles=quantiles(sa),
            sec_per_window_trained_median=float(np.median(sa[meth_m != 'none'])) if (meth_m != 'none').any() else None,
        )

    allmask = np.ones(len(acc), bool)
    res = dict(case=case, variant=variant, folder=str(folder.relative_to(FROZEN)),
               state_status=state['status'], state_updated_unix=state['updated_unix'],
               accepted_churkin_s=state['accepted_churkin_s'], target_churkin_s=state['target_tau_s']+2,
               windows=len(acc), attempts=len(rows), rejected=len(rej), reasons=reasons,
               rejected_followed_by_shortening=shorten, rejected_followed_by_same_length=same,
               rejected_other=other,
               current_target=policy['current_target'], promotions=policy['promotions'],
               total_residual_failures_policy=policy['total_residual_failures'],
               physical_failure_policy=policy.get('physical_failure'),
               train_seconds_accepted=float(sec_acc.sum()), train_seconds_rejected=float(sec_rej.sum()),
               train_seconds_total=float(sec_acc.sum()+sec_rej.sum()),
               rows_with_null_seconds=int(sum(r.get('seconds') is None for r in rows)),
               span_s=float(span), all=window_block(allmask))
    res['hours_total'] = res['train_seconds_total']/3600
    res['seconds_per_physical_second_total'] = res['train_seconds_total']/span
    res['seconds_per_physical_second_accepted'] = res['train_seconds_accepted']/span
    res['rejected_time_share'] = res['train_seconds_rejected']/res['train_seconds_total']
    def with_rejected(blk, end):
        # отклонённые попытки, начатые до конца участка (окно, начавшееся раньше end)
        rej_in = [r for r in rej if r['t0']+2 < end-1e-9]
        blk['train_seconds_rejected'] = float(sum(r['_sec'] for r in rej_in))
        blk['rejected'] = len(rej_in)
        blk['train_seconds_total'] = blk['train_seconds_accepted']+blk['train_seconds_rejected']
        blk['seconds_per_physical_second_total'] = blk['train_seconds_total']/blk['physical_s']
        blk['seconds_per_physical_second_accepted'] = blk['train_seconds_accepted']/blk['physical_s']
        blk['end_churkin_s'] = end
        return blk

    # --- до первого ослабления допуска (надёжная часть) и хвост с ослабленным допуском
    relax = res['all']['first_relaxed_t0']
    if relax is not None:
        res['strict_prefix'] = with_rejected(window_block(t1 <= relax+1e-9), relax)
        tail = window_block(t0 >= relax-1e-9)
        rej_tail = [r for r in rej if r['t0']+2 >= relax-1e-9]
        tail['train_seconds_rejected'] = float(sum(r['_sec'] for r in rej_tail))
        tail['rejected'] = len(rej_tail)
        tail['train_seconds_total'] = tail['train_seconds_accepted']+tail['train_seconds_rejected']
        tail['seconds_per_physical_second_total'] = tail['train_seconds_total']/tail['physical_s']
        res['relaxed_tail'] = tail
    # --- интервал сравнения главы 3 (только K20, Блазиус)
    if k20_end is not None:
        res['comparison_interval'] = with_rejected(window_block(t1 <= k20_end+1e-6), k20_end)
    # --- сессия 03.10 02:47/02:51 – 18:29 (тот же раннер run_nncg.py): накладные расходы
    if restore_tau is not None:
        sess = [r for r in rows if r['t0'] >= restore_tau-2-1e-9]
        s_sum = sum(r['_sec'] for r in sess)
        L0 = launches[(case, variant)]
        wall = state['updated_unix']-L0['session_start_unix']
        acc_s = [r for r in sess if r['accepted']]
        res['session_0303'] = dict(restore_churkin_s=restore_tau, start_unix=L0['session_start_unix'],
                                   end_unix=state['updated_unix'], wall_s=wall, rows=len(sess),
                                   accepted=len(acc_s), train_seconds=s_sum,
                                   physical_s=(acc_s[-1]['t1']-acc_s[0]['t0']) if acc_s else 0.,
                                   share_of_wall=s_sum/wall if wall > 0 else None)
    windows_npz = dict(t0=t0, t1=t1, loss=L, target=tgt, method=meth.astype('U16'), seconds=sec_acc,
                       retrained=retrained, attempts=attempts_per)
    return res, windows_npz


def main():
    restore = {}
    for path in [P/'acceleration_restore_all_20261003/rollback.json', P/'kirillov_restore_20261003/rollback.json']:
        for r in json.loads(path.read_text())['runs']:
            restore[(r['case'], r['variant'])] = r['restore_churkin_s']
    launches = {}
    with tarfile.open(SNAP_TAR) as tf:
        for m in tf.getmembers():
            if m.name.endswith('launch.json'):
                case, variant = m.name.split('/')[:2]
                launches[(case, variant)] = json.load(tf.extractfile(m))
    session = {}
    for key, L in launches.items():
        if L['started_unix'] > 1791020000:
            # Перезапуск 14:28:36 при переносе с GPU 2 на GPU 0 (gpu2_migration_20261003); сессия
            # началась в 02:51:22 (общий запуск acceleration_restore_all), перерыв — секунды.
            session[key] = dict(session_start_unix=1790985082.9, migration_restart_unix=L['started_unix'],
                                gpu=L.get('physical_gpu'))
        else:
            session[key] = dict(session_start_unix=L['started_unix'], gpu=L.get('physical_gpu'))
    k20 = json.loads(K20_METRICS.read_text())['cases']
    results, arrays = [], {}
    for case in CASES:
        for variant in VARIANTS:
            end = None
            if variant == 'blasius' and case.startswith('K20'):
                end = k20[case]['t_common_reliable_end']
            res, arr = analyse(case, variant, restore.get((case, variant)), session, end)
            res['gpu_session_0303'] = launches[(case, variant)].get('physical_gpu')
            results.append(res)
            for k, v in arr.items():
                arrays[f'{case}__{variant}__{k}'] = v
    # проверка: принятые окна K20/Блазиус совпадают со снимком 18:27 (quality.json) до его конца
    checks = {}
    for case in ['K20_N0p5', 'K20_N1p0', 'K20_N1p5', 'K20_N2p0', 'K20_N2p5']:
        q = json.loads((SNAP/case/'blasius/quality.json').read_text())
        t0 = arrays[f'{case}__blasius__t0']
        t1 = arrays[f'{case}__blasius__t1']
        L = arrays[f'{case}__blasius__loss']
        n = len(q)
        ok = (np.allclose([x['t0'] for x in q], t0[:n], atol=1e-9, rtol=0) and
              np.allclose([x['t1'] for x in q], t1[:n], atol=1e-9, rtol=0) and
              np.allclose([x['checked_loss'] for x in q], L[:n], rtol=1e-12, atol=0))
        checks[case] = dict(snapshot_windows=n, frozen_windows=len(t0), prefix_identical=bool(ok),
                            extra_windows=len(t0)-n, extra_seconds=float(t1[-1]-q[-1]['t1']))
    OUT.mkdir(exist_ok=True)
    meta = dict(source='cvh100 before_adaptive_179104* (copy of output dirs at 19:00, state at 18:29)',
                no_optimization_threshold_s=NO_OPT_SECONDS, base_target=BASE_TARGET,
                snapshot_1827_prefix_check=checks, sessions=[dict(case=k[0], variant=k[1], **v) for k, v in session.items()])
    (OUT/'training_metrics.json').write_text(json.dumps(dict(meta=meta, runs=results), indent=1, ensure_ascii=False))
    np.savez_compressed(OUT/'training_windows.npz', **arrays)
    print(json.dumps(checks, indent=1))


if __name__ == '__main__':
    main()
