"""Печатает в stdout таблицы сводки (markdown) по data/training_metrics.json и data/repro_metrics.json.

Запуск (после training_analysis.py и repro_analysis.py):
    /Users/suchotin/pinn/.venv/bin/python -B work/chapter3/verification/training/build_report.py > tables.txt
"""
from pathlib import Path
import json
import math

HERE = Path(__file__).resolve().parent
M = json.loads((HERE/'data/training_metrics.json').read_text())
R = json.loads((HERE/'data/repro_metrics.json').read_text())
RUNS = {(r['case'], r['variant']): r for r in M['runs']}
CASES = ['K02_N1p5', 'K05_N1p5', 'K10_N1p5', 'K20_N0p5', 'K20_N1p0', 'K20_N1p5', 'K20_N2p0', 'K20_N2p5']
K20 = ['K20_N0p5', 'K20_N1p0', 'K20_N1p5', 'K20_N2p0', 'K20_N2p5']
SUP = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def name(case, variant=None):
    k, n = case.split('_')
    s = f'{k}/N{n[1:].replace("p", ",")}'
    if variant:
        s += '/' + ('Б' if variant == 'blasius' else 'К')
    return s


def short(case):
    return 'N' + case.split('_')[1][1:].replace('p', ',')


def num(x, d=1):
    if x is None:
        return '—'
    return f'{x:.{d}f}'.replace('.', ',').replace('-', '−')


def sci(x, digits=0):
    if x is None:
        return '—'
    if x == 0:
        return '0'
    e = int(math.floor(math.log10(abs(x))))
    m = x/10**e
    if round(m, digits) >= 10:
        m, e = m/10, e+1
    ms = f'{m:.{digits}f}'.replace('.', ',')
    return f'{ms}·10{str(e).translate(SUP)}'


def pct(x, d=1):
    return '—' if x is None else num(100*x, d)+' %'


def table(head, rows):
    out = ['| '+' | '.join(head)+' |', '|'+'---|'*len(head)]
    out += ['| '+' | '.join(str(c) for c in r)+' |' for r in rows]
    return '\n'.join(out)


def methods_cell(m):
    g = lambda k: m.get(k, {}).get('windows', 0)
    return (f"{g('L-BFGS')} / {g('L-BFGS+LM')} / {g('L-BFGS+NNCG')} / {g('none')} / "
            f"{g('Adam+L-BFGS')+g('Adam+L-BFGS+LM')+g('Adam+L-BFGS+NNCG')}")


def t_cmp():
    rows = []
    for c in K20:
        b = RUNS[(c, 'blasius')]['comparison_interval']
        rows.append([short(c), f"2–{num(b['end_churkin_s'], 2)}", b['windows'],
                     f"{num(b['dt_quantiles']['50'], 3)} ({num(b['dt_quantiles']['100'], 2)})",
                     pct(b['share_time_dt_ge_1s']),
                     f"{num(b['ratio_quantiles']['50'], 2)}; {num(b['ratio_quantiles']['90'], 2)}",
                     f"{num(b['loss_quantiles']['100']/1e-7, 3)}",
                     b['rejected'], f"{b['retrained_windows']} ({pct(b['retrained_share'])})",
                     methods_cell(b['methods']),
                     num(b['train_seconds_accepted']/3600, 1), num(b['train_seconds_total']/3600, 1),
                     num(b['seconds_per_physical_second_total'], 1),
                     num(b['train_seconds_total']/b['windows'], 0)])
    return table(['Режим', 'Участок, с', 'Окон', 'Δt, с: медиана (макс.)', 'Время в окнах ≥ 1 с',
                  'L/L_доп: медиана; 90 %', 'max L / 10⁻⁷', 'Отклонённых попыток', 'Повторно обученных окон',
                  'Методы: L-BFGS / +LM / +NNCG / без опт. / с Adam', 'Время принятых попыток, ч',
                  'Всего с отклонёнными, ч', 'с на 1 с', 'с на окно'], rows)


def t_k20_full():
    rows = []
    for c in K20:
        r = RUNS[(c, 'blasius')]
        a = r['all']
        tail = r.get('relaxed_tail')
        pre = r.get('strict_prefix')
        rows.append([short(c), num(r['accepted_churkin_s'], 2), r['windows'],
                     f"{a['strict_windows']} ({pct(a['strict_share_windows'])}; {pct(a['strict_share_time'], 2)})",
                     num(a['first_relaxed_t0'], 2) if a['first_relaxed_t0'] else 'нет',
                     sci(a['max_target']), r['promotions'],
                     (f"{tail['windows']}; {num(tail['physical_s'], 2)}; {num(tail['train_seconds_total']/3600, 1)}; "
                      f"{num(tail['seconds_per_physical_second_total'], 0)}") if tail else '—',
                     num(pre['seconds_per_physical_second_total'], 1) if pre else num(r['seconds_per_physical_second_total'], 1),
                     num(r['hours_total'], 1)])
    return table(['Режим', 'Принято до, с', 'Окон', 'Окон при 1·10⁻⁷ (доля окон; доля времени)',
                  'Первое окно с ослабленным допуском, с', 'Наибольший допуск принятых окон', 'Повышений допуска',
                  'Хвост с ослабленным допуском: окон; с физ. времени; ч (с отклонёнными); с на 1 с',
                  'До ослабления: с на 1 с', 'Всего, ч'], rows)


def t_levels():
    levels = sorted({k for c in K20 for k in RUNS[(c, 'blasius')]['all']['levels']}, key=float)
    cols = [c for c in K20 if len(RUNS[(c, 'blasius')]['all']['levels']) > 1]
    rows = []
    for lv in levels:
        row = [sci(float(lv))]
        for c in cols:
            x = RUNS[(c, 'blasius')]['all']['levels'].get(lv)
            row.append('—' if x is None else f"{num(x['t_from'], 2)}–{num(x['t_to'], 2)} ({x['windows']}; {num(x['seconds'], 2)} с)")
        rows.append(row)
    return table(['Допуск'] + [f'{short(c)}: интервал, с (окон; физ. время)' for c in cols], rows)


def t_all_windows():
    rows = []
    for c in CASES:
        for v in ['blasius', 'kirillov']:
            r = RUNS[(c, v)]
            a = r['all']
            rows.append([name(c, v), f"{num(r['accepted_churkin_s'], 1)} / {num(r['target_churkin_s'], 1)}", r['windows'],
                         f"{a['strict_windows']} ({pct(a['strict_share_windows'], 0)}; {pct(a['strict_share_time'], 1)})",
                         num(a['first_relaxed_t0'], 1) if a['first_relaxed_t0'] else 'нет',
                         sci(a['max_target']),
                         f"{num(a['ratio_quantiles']['50'], 2)}",
                         f"{num(a['dt_quantiles']['50'], 4)}; {num(a['dt_quantiles']['100'], 1)}",
                         a['min_windows'], pct(a['share_time_dt_ge_1s'], 1)])
    return table(['Расчёт', 'Принято до / цель, с', 'Окон', 'Окон при 1·10⁻⁷ (доля окон; доля времени)',
                  'Допуск ослаблен с, с', 'Наибольший допуск', 'L/L_доп, медиана',
                  'Δt, с: медиана; макс.', 'Окон 0,0078 с', 'Время в окнах ≥ 1 с'], rows)


def t_all_retrain():
    rows = []
    for c in CASES:
        for v in ['blasius', 'kirillov']:
            r = RUNS[(c, v)]
            a = r['all']
            reasons = r['reasons']
            phys = sum(n for k, n in reasons.items() if k != 'residual')
            rows.append([name(c, v), r['attempts'], f"{r['rejected']} ({reasons['residual']} / {phys})",
                         r['rejected_followed_by_shortening'], r['rejected_followed_by_same_length'],
                         f"{a['retrained_windows']} ({pct(a['retrained_share'])}; {pct(a['retrained_time_share'])})",
                         a['max_attempts_per_window'], pct(r['rejected_time_share'], 0)])
    return table(['Расчёт', 'Попыток', 'Отклонено (невязка / физика)', 'Укорочений окна',
                  'Повторов той же длины', 'Повторно обученных окон (доля окон; доля времени)',
                  'Попыток на окно, макс.', 'Доля времени на отклонённые'], rows)


def t_all_methods():
    rows = []
    for c in CASES:
        for v in ['blasius', 'kirillov']:
            a = RUNS[(c, v)]['all']
            m = a['methods']
            g = lambda k: m.get(k, {}).get('windows', 0)
            n = a['windows']
            rows.append([name(c, v), n, f"{g('L-BFGS')} ({pct(g('L-BFGS')/n, 0)})",
                         f"{g('L-BFGS+LM')} ({pct(g('L-BFGS+LM')/n, 1)})", f"{g('L-BFGS+NNCG')} ({pct(g('L-BFGS+NNCG')/n, 1)})",
                         f"{g('none')} ({pct(g('none')/n, 0)})", g('Adam+L-BFGS')+g('Adam+L-BFGS+LM')])
    return table(['Расчёт', 'Окон', 'Только L-BFGS', 'L-BFGS + LM', 'L-BFGS + NNCG',
                  'Без шага оптимизатора', 'Adam + L-BFGS (первое окно)'], rows)


def t_all_time():
    rows = []
    tot = dict(acc=0., rej=0., win=0, att=0)
    for c in CASES:
        pair = []
        for v in ['blasius', 'kirillov']:
            r = RUNS[(c, v)]
            a = r['all']
            pre = r.get('strict_prefix')
            s = r.get('session_0303')
            sess = '—'
            if s and s['accepted'] > 0:
                sess = f"{num(s['train_seconds']/3600, 1)} / {num(s['wall_s']/3600, 1)} ({pct(s['share_of_wall'], 0)})"
            rows.append([name(c, v), num(r['train_seconds_accepted']/3600, 1), num(r['train_seconds_rejected']/3600, 1),
                         num(r['hours_total'], 1), num(r['seconds_per_physical_second_total'], 0),
                         num(pre['seconds_per_physical_second_total'], 0) if pre else num(r['seconds_per_physical_second_total'], 0),
                         f"{num(a['sec_per_window_mean'], 0)} / {num(a['sec_per_window_trained_median'], 0)}",
                         sess])
            pair.append(r['hours_total'])
            tot['acc'] += r['train_seconds_accepted']/3600
            tot['rej'] += r['train_seconds_rejected']/3600
            tot['win'] += r['windows']
            tot['att'] += r['attempts']
        rows.append([f"**{name(c)}: Б + К**", '', '', f"**{num(sum(pair), 1)}**", '', '', '', ''])
    rows.append(['**Все 16**', f"**{num(tot['acc'], 0)}**", f"**{num(tot['rej'], 0)}**",
                 f"**{num(tot['acc']+tot['rej'], 0)}**", '', '', '', ''])
    return table(['Расчёт', 'Принятые попытки, ч', 'Отклонённые попытки, ч', 'Всего, ч (процессо-часы на H100)',
                  'с на 1 с (вся история)', 'с на 1 с до ослабления допуска',
                  'с на окно: среднее / медиана с оптимизацией', 'Сессия 03.10: Σ попыток / настенное время, ч'], rows), tot


def t_repro_a():
    rows = []
    labels = {'CP_smoke_cpu': ('K20/N2,0/Б', 'CP/smoke_cold_cpu'),
              'CK_cpu_smoke_final': ('K20/N2,0/К', 'CK/cpu_smoke_final'),
              'TR_cpu_smoke': ('K20/N2,0/К', 'TR/cpu_smoke')}
    for k, x in R['A_same_initial_weights'].items():
        lab, path = labels[k]
        rows.append([lab, f'`{path}` (CPU, L-BFGS {x["lbfgs"]}, LM {x["lm_evals"]})',
                     f'{sci(x["smoke_first_loss"], 2)} / {sci(x["prod_first_loss"], 2)}',
                     f'{sci(x["first_window_max_abs_diff"], 1)} ({sci(x["first_window_rel"], 1)})',
                     f'{sci(x["to_0p5_max_abs_diff"], 1)} ({sci(x["to_0p5_rel"], 1)})'])
    return table(['Расчёт', 'Повтор', 'L первого окна: повтор / рабочий', 'max |Δṁ| в первом окне 0–0,25 с, кг/с (отн.)',
                  'max |Δṁ| на 0–0,5 с, кг/с (отн.)'], rows)


def t_repro_b():
    rows = []
    for part, label in [('B1_phase3_vs_nncg', 'Б1'), ('B2_completion_vs_phase3', 'Б2'), ('B3_c1_vs_nncg', 'Б3')]:
        for key, x in R[part].items():
            if x.get('overlap_s', 0) <= 0:
                continue
            c, v = key.split('/')
            ta = x.get('target_a')
            tb = x.get('target_b')
            fa = '—' if ta is None else (sci(ta[0]) if abs(ta[0]-ta[1]) < 1e-15 else f'{sci(ta[0])}…{sci(ta[1])}')
            if part == 'B3_c1_vs_nncg':
                fa = sci(x['c1_target_1847']) + ' (C¹)'
            fb = '—' if tb is None else (sci(tb[0]) if abs(tb[0]-tb[1]) < 1e-15 else f'{sci(tb[0])}…{sci(tb[1])}')
            rows.append([label, name(c, v), num(x['start_churkin'], 2), num(x['overlap_s'], 2),
                         f"{fa} / {fb}", sci(x['max_abs_d_mean'], 1), pct(x['rel_max_d_mean'], 2),
                         pct(abs(x['end_rel_d_mean']), 2), 'да' if x['prefix_rows_equal'] else 'нет'])
    return table(['Пара', 'Расчёт', 'Общая точка, с', 'Перекрытие, с', 'Допуск: ветвь 1 / ветвь 2',
                  'max |ΔG|, кг/с', 'max |ΔG| / ⟨G⟩', '|ΔG|/G в конце перекрытия', 'Префиксы совпадают'], rows)


def main():
    time_table, tot = t_all_time()
    parts = [('2.1. K20/Б, участки сравнения', t_cmp()), ('2.2. K20/Б, вся история', t_k20_full()),
             ('2.2. K20/Б, уровни допуска', t_levels()), ('3.1. Окна и невязка', t_all_windows()),
             ('3.2. Отклонённые попытки', t_all_retrain()), ('3.3. Методы', t_all_methods()),
             ('4. Время', time_table), ('5.2. Повтор А', t_repro_a()), ('5.3. Повторы Б', t_repro_b())]
    for title, body in parts:
        print(f'### {title}\n\n{body}\n')
    print(f"Всего принятых окон {tot['win']}, попыток {tot['att']}")


if __name__ == '__main__':
    main()
