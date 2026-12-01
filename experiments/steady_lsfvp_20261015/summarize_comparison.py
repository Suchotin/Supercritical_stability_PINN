"""Report actual errors, separately from residual losses, in the controlled test."""
from pathlib import Path
import json
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE/'comparison'


def main():
    runs = [json.loads(p.read_text()) for p in sorted(OUT.glob('*_seed*/metrics.json'))]
    protocol = json.loads((OUT/'protocol.json').read_text())
    fvm = json.loads((HERE/'fvm_reference.json').read_text())
    arrays = dict(np.load(HERE/'fvm_reference.npz'))
    assert len(runs) == 6
    for seed in (0, 1, 2):
        pair = [r for r in runs if r['seed'] == seed]
        assert len(pair) == 2 and pair[0]['initial_hash'] == pair[1]['initial_hash']
    summary = {'protocol': protocol, 'stages': {}, 'fvm': fvm}
    rows = []
    for stage in ['adam', 'lbfgs']:
        summary['stages'][stage] = {}
        for method in ['donor', 'mls']:
            group = [r[stage] for r in runs if r['method'] == method]
            entry = {}
            for comparison in ['error_to_continuous', 'error_to_discrete']:
                entry[comparison] = {}
                for field in ['G', 'h_over_rise']:
                    entry[comparison][field] = {}
                    for metric in ['rms', 'max']:
                        vals = [g[comparison][field][metric]*100 for g in group]
                        entry[comparison][field][metric] = dict(median_percent=float(np.median(vals)), min_percent=min(vals), max_percent=max(vals), all_percent=vals)
            entry['loss'] = [g['loss'] for g in group]
            entry['seconds'] = [g['seconds'] for g in group]
            entry['max_abs_physical_energy_defect_percent'] = max(abs(g['energy_global_relative'])*100 for g in group)
            entry['max_admissibility_penalty'] = max(g['admissibility_penalty'] for g in group)
            summary['stages'][stage][method] = entry
        for r in runs:
            g = r[stage]
            rows.append(dict(method=r['method'], seed=r['seed'], stage=stage,
                             G_rms_percent=100*g['error_to_continuous']['G']['rms'],
                             h_rms_over_rise_percent=100*g['error_to_continuous']['h_over_rise']['rms'],
                             G_max_percent=100*g['error_to_continuous']['G']['max'],
                             h_max_over_rise_percent=100*g['error_to_continuous']['h_over_rise']['max'],
                             G_rms_to_discrete_percent=100*g['error_to_discrete']['G']['rms'],
                             h_rms_to_discrete_percent=100*g['error_to_discrete']['h_over_rise']['rms'],
                             loss=g['loss'], seconds=g['seconds']))
    (OUT/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    with (OUT/'errors.csv').open('w') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False})
    blue, orange, gray, green = '#075fc3', '#dc7200', '#4c5665', '#229574'
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.5), sharey=True)
    fig.subplots_adjust(left=.27, right=.98, bottom=.24, top=.78, wspace=.16)
    labels = ['МКО: донорная схема', 'PINN: донорная схема', 'PINN: полная Type-B', 'Type-B: численный контроль']
    for ax, field, title in zip(axes, ['G', 'h_over_rise'], ['Ошибка массового расхода', 'Ошибка энтальпии']):
        key = 'G_star' if field == 'G' else 'h_star_normalized_by_rise'
        baseline = [100*fvm['errors_at_cv_centers'][key]['rms_relative_to_scale'],
                    100*fvm['central_discrete']['errors_at_cv_centers'][key]['rms_relative_to_scale']]
        ax.scatter([baseline[0], baseline[1]], [3, 0], c=[gray, green], s=90, marker='D', zorder=4)
        for method, y, color in [('donor', 2, blue), ('mls', 1, orange)]:
            vals = summary['stages']['adam'][method]['error_to_continuous'][field]['rms']['all_percent']
            ax.hlines(y, min(vals), max(vals), color=color, lw=3)
            ax.scatter(vals, np.array([y-.07, y, y+.07]), color=color, s=45, zorder=5)
            ax.annotate(f'{np.median(vals):.5g} %', (max(vals), y), xytext=(8, 0), textcoords='offset points', va='center', fontsize=10)
        for val, y in zip(baseline, [3, 0]):
            ax.annotate(f'{val:.5g} %', (val, y), xytext=(8, 0), textcoords='offset points', va='center', fontsize=10)
        ax.set_xscale('log'); ax.set_xlim(1e-5, 5); ax.set_ylim(-.5, 3.5)
        ax.set_yticks(range(4), labels[::-1]); ax.grid(axis='x', which='both', alpha=.15)
        ax.set_xlabel('Среднеквадратичная ошибка, %'); ax.set_title(title, fontweight='bold')
    fig.suptitle('Стационарный режим: один эталон и 128 центров объёмов', y=.96, fontsize=15, fontweight='bold')
    fig.text(.5, .025, 'Точки PINN — три парные инициализации; подписи — медианы. 10 000 шагов Adam, одинаковая сеть 4×60.\nЭнтальпия нормирована на полный нагрев. Type-B: адаптация LSFVP на регулярной сетке.', ha='center', fontsize=10)
    fig.savefig(OUT/'comparison_errors.png', dpi=190, bbox_inches='tight')
    fig.savefig(OUT/'comparison_errors.pdf', bbox_inches='tight'); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
    z = arrays['z_m']; gs=fvm['continuous_reference']['G_star']; rise=fvm['continuous_reference']['h_rise_star']
    for ax, field, scale, title in zip(axes, ['G', 'h'], [gs, rise], ['Отклонение расхода от эталона', 'Отклонение энтальпии от эталона']):
        ax.axhline(0, color='#bbbbbb', lw=.8)
        ax.plot(z, arrays[field+'_error_star']/scale*100, '--', color=gray, lw=2.5, label='МКО, донорная схема')
        for method, color, label in [('donor', blue, 'PINN, донорная схема'), ('mls', orange, 'PINN, полная Type-B')]:
            for seed in [0, 1, 2]:
                p = np.load(OUT/f'{method}_seed{seed}'/'adam_profiles.npz')
                ax.plot(z, (p[field+'_star']-p[field+'_reference'])/scale*100, color=color, lw=1.2, alpha=.8, label=label if seed==0 else None)
        ax.set_xlabel('Координата вдоль канала, м'); ax.set_ylabel('Отклонение, %'); ax.set_title(title)
        ax.grid(alpha=.15); ax.legend(fontsize=9)
    fig.savefig(OUT/'comparison_profiles.png', dpi=190, bbox_inches='tight'); plt.close(fig)

    lines = [
        'СРАВНЕНИЕ СТАЦИОНАРНЫХ РЕШЕНИЙ — 15.10.2026', '',
        'Режим FK_K20_N1p5: Q=85087.968 Вт, p свойств=25 МПа, Δp=120 кПа, Kin=Kout=20.',
        'Мощность взята из исходного режима при t=1000 с и затем зафиксирована.',
        'Сравнение проведено в одних и тех же 128 центрах объёмов.', '',
        '1. ЧТО СРАВНИВАЕТСЯ',
        'МКО: исходные донорные потоки проекта, стационарный корень без нейросети.',
        'PINN donor: исходная функция transport_face_fluxes; G_f=W_L G, Phi_f=W_L(Gh) на положительной ветви.',
        'PINN Type-B: полная квадратичная МНК-реконструкция G_f и h_f; Phi_f=G_f*h_f. Донорного выбора нет.',
        'Type-B использует re=3.1 Δz, rs=0.2 Δz, веса (1-r/re)^2. Полиномы степени 0,1,2 воспроизводятся с ошибкой <1e-14.',
        'Это стационарная адаптация идеи LSFVP, не воспроизведение предоставленного авторами кода.',
        'На выбранной регулярной сетке независимые реконструкции совпадающих граней дают одинаковые потоки.',
        'Здесь не проверяется влияние перекрывающихся/разнесённых виртуальных объёмов на нерегулярных частицах.', '',
        '2. ОБЩИЕ УСЛОВИЯ',
        'Обе сети: 4 скрытых слоя по 60, SiLU, float64, два выхода G и h, CPU, один поток.',
        'Три парные инициализации seed=0,1,2; SHA256 начальных весов попарно одинаков.',
        'Adam lr=0.001, 10000 шагов. Лучшее состояние выбирается по loss среди контрольных точек каждые 50 шагов.',
        'Эталон не входит в обучение, подбор начальных весов или выбор checkpoint.',
        'Gin=G_network(0); h_in задаётся в входящем потоке. Значение h_network(0) не фиксируется.',
        'У обоих вариантов одна midpoint-квадратура импульса, одинаковые свойства и замыкания.',
        'Плотность выхода вычисляется по энтальпии выходного потока каждой схемы: donor h_N, Type-B реконструкция на z=1.',
        'Поэтому сравниваются полные пространственные схемы, включая обработку выхода.',
        'Дополнительно одинаковые до 500 итераций L-BFGS; их результаты приведены отдельно.',
        'Архитектура и оптимизация здесь унифицированы: это не сравнение полных нестационарных программ из ВКР.', '',
        '3. ЭТАЛОН И ОШИБКИ',
        'Непрерывный стационарный эталон: G=const, h(z)=h_in+Q*z/(G*L), расход из интегрального баланса импульса.',
        'Все свойства воды и замыкания те же, что в проекте. Gauss1024→2048: относительное изменение G <4e-12.',
        'G_ref=0.052219193845787076 кг/с. Это эталон той же математической модели, не эксперимент.',
        'RMSE_G=sqrt(mean((G-G_ref)^2))/G_ref. RMSE_h=sqrt(mean((h-h_ref)^2))/(h_ref(L)-h_in).',
        'Максимальная ошибка — максимум абсолютного отклонения с той же нормировкой.',
        'Ошибка к дискретному решению: donor PINN сравнивается с исходным численным МКО;',
        'Type-B PINN — с постоянным G и линейным h, удовлетворяющими его дискретным балансам и midpoint-импульсу.',
        'Для численных контрольных профилей невязки обеих схем непосредственно проверены (<1e-9).',
        'Невязка физического общего баланса энергии вычисляется с размерной энтальпией; сдвиг h* учтён.', '',
        '4. РЕЗУЛЬТАТЫ: ADAM, медиана и [min,max] по 3 инициализациям, проценты',
    ]
    for method in ['donor', 'mls']:
        lines.append(method+':')
        for comp in ['error_to_continuous', 'error_to_discrete']:
            for field in ['G', 'h_over_rise']:
                m=summary['stages']['adam'][method][comp][field]['rms']
                lines.append(f"  {comp}, {field}, RMSE: {m['median_percent']:.9g} [{m['min_percent']:.9g}, {m['max_percent']:.9g}] %")
    for label, data in [('МКО', fvm), ('Type-B numerical', fvm['central_discrete'])]:
        for field in ['G_star', 'h_star_normalized_by_rise']:
            lines.append(f"{label}, {field}, RMSE: {100*data['errors_at_cv_centers'][field]['rms_relative_to_scale']:.9g} %")
    lines += ['', '5. ГРАНИЦЫ ВЫВОДА',
              'Один стационарный режим с положительным расходом. Нельзя переносить вывод на момент возникновения колебаний, DR или переходные процессы.',
              'Постоянный G и линейный h особенно благоприятны для полиномиальной реконструкции.',
              'Малая ошибка Type-B здесь объясняется пространственной аппроксимацией, а не тем, что нейросеть сама по себе точнее МКО.',
              'Тайминги сохранены как диагностические; это не полноценное исследование производительности.', '',
              'Файлы: summary.json — агрегаты и протокол; errors.csv — все отдельные измерения;',
              '*_seed*/metrics.json, adam_profiles.npz, lbfgs_profiles.npz — исходные результаты;',
              'compare_methods.py — воспроизводимый запуск, fvm_reference.py — численные контрольные решения.']
    (OUT/'protocol.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary['stages'], ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
