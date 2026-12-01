"""Графики и воспроизводимый протокол стационарного опыта."""
import csv
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
ref = json.loads((OUT/'reference.json').read_text())
runs = json.loads((OUT/'summary.json').read_text())
meta = ref['metadata']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': .18, 'figure.dpi': 150})
names = {'regular': 'Регулярные точки', 'irregular_local': 'Смещённые точки, локальные объёмы'}
colors = {'regular': '#135DB5', 'irregular_local': '#D5741E'}

rows = []
for run in runs:
    for stage, m in run['stages'].items():
        rows.append(dict(geometry=run['geometry'], seed=run['seed'], stage=stage, **m))
with (OUT/'metrics.csv').open('w', newline='') as f:
    keys = list(dict.fromkeys(k for row in rows for k in row if k != 'terms'))
    wr = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
    wr.writeheader(); wr.writerows(rows)

fig, ax = plt.subplots(2, 2, figsize=(12.4, 8.3), constrained_layout=True)
for run in runs:
    geo, seed = run['geometry'], run['seed']
    data = np.load(OUT/f'{geo}_seed{seed}'/'adam_profile.npz')
    z = data['z'] * meta['L_m']
    g, h = data['g'], data['h']
    gr, hr = data['g_reference'], data['h_reference']
    if geo == 'regular' and seed == 0:
        ax[0, 0].plot(z, gr * meta['K_FLOW_kg_s'], color='black', linestyle='--', lw=2.2,
                      label='Непрерывный стационарный эталон', zorder=5)
        ax[0, 1].plot(z, (meta['h_pc_J_kg'] + hr * meta['enthalpy_scale_J_kg']) / 1e6,
                      color='black', linestyle='--', lw=2.2, label='Эталон', zorder=5)
    label = names[geo] if seed == 0 else None
    ax[0, 0].plot(z, g * meta['K_FLOW_kg_s'], color=colors[geo], alpha=.7, label=label)
    ax[0, 1].plot(z, (meta['h_pc_J_kg'] + h * meta['enthalpy_scale_J_kg']) / 1e6,
                  color=colors[geo], alpha=.7, label=label)
    ax[1, 0].plot(z, (g / gr - 1) * 100, color=colors[geo], alpha=.7, label=label)
    ax[1, 1].plot(z, (h - hr) / (hr[-1] - hr[0]) * 100,
                  color=colors[geo], alpha=.7, label=label)
ax[0, 0].set(title='Массовый расход', ylabel='G, кг/с', ylim=(.045, .06))
ax[0, 1].set(title='Удельная энтальпия', ylabel='h, МДж/кг')
ax[1, 0].set(title='Отклонение расхода от эталона', ylabel='(G / Gэт − 1), %')
ax[1, 1].set(title='Ошибка энтальпии относительно нагрева', ylabel='(h − hэт) / (hэт(L) − hвх), %')
for a in ax.ravel():
    a.set_xlabel('z, м')
    a.ticklabel_format(axis='y', style='plain', useOffset=False)
ax[0, 0].legend(fontsize=8.5, loc='lower left')
fig.suptitle('Стационарная адаптация LSFVP: полная Type-B реконструкция\n'
             'Q = 85,09 кВт; Δp = 120 кПа; 129 точек; 3 запуска на геометрию; Adam, 10 000 шагов',
             fontsize=14, fontweight='bold')
fig.savefig(OUT/'stationary_profiles.png', dpi=180)
fig.savefig(OUT/'stationary_profiles.svg')
plt.close(fig)

fig, ax = plt.subplots(figsize=(10.6, 4.3), constrained_layout=True)
for run in runs:
    geo, seed = run['geometry'], run['seed']
    hist = json.loads((OUT/f'{geo}_seed{seed}'/'history.json').read_text())
    hist = [r for r in hist if r['stage'] == 'adam']
    ax.semilogy([r['step'] for r in hist], [r['loss'] for r in hist],
                color=colors[geo], alpha=.55, lw=1,
                label=names[geo] if seed == 0 else None)
ax.set(xlabel='Шаг Adam', ylabel='Сумма нормированных квадратов невязок',
       title='Обучение по физическим невязкам; эталон не входит в функцию потерь')
ax.legend(fontsize=9)
fig.savefig(OUT/'training_loss.png', dpi=180)
plt.close(fig)

lines = [
'СТАЦИОНАРНЫЙ ТЕСТ ПОЛНОЙ TYPE-B РЕКОНСТРУКЦИИ, 15.10.2026',
'',
'Статус: выполненная одномерная стационарная адаптация LSFVP, не точная копия реализации авторов.',
'Исходная работа: Zhang, Liu, Chen (2026), DOI 10.1016/j.enganabound.2026.106747, разд. 2.3 и 3.1–3.2.',
'',
'ЗАДАЧА',
f"Пакет физики: {meta['case']}; {meta['physics_id']}.",
f"Q={meta['power_W']:.6f} Вт; Δp={meta['pressure_drop_Pa']:.0f} Па; давление свойств25МПа.",
f"L={meta['L_m']}м; Dh={meta['Dh_m']}м; Kin={meta['kin']}; Kout={meta['kout']}.",
'Мощность взята при t=1000с исходной рампы и зафиксирована. Временное интегрирование не выполнялось.',
'IAPWS-95, R12-08, Филоненко×Кириллов и камера±1 — неизмененные функции действующей модели.',
'',
'ПОСТАНОВКА И ОПЕРАТОР',
'Сеть G*(z*),h*(z*):4 скрытых слоя×60, SiLU. G не закреплен постоянным, профиль h не закреплен линейным.',
'Входная энтальпия выполнена точно: h*(z)=h_in*+z[1+NN_h(z)]. Расход на входе свободный.',
'129 частиц, включая0и1; h=1/128. Локальные объемы [z_i−h/2,z_i+h/2], обрезанные границами канала.',
'Полный квадратичный Type-B: re=3.1h,rs=0.2h; веса(1−r/re)^2; SVD без регуляризации.',
'G_f и h_f восстановлены отдельно; энергетический поток=G_f h_f. Донорного выбора нет.',
'r_m=(G_right−G_left)/ℓ; r_E=[(G_right h_right−G_left h_left)/ℓ−q*]/q*.',
'r_p=Δp_model/Δp_given−1. Интегральный импульс: Gauss128 и точные граничные плотности.',
'В loss энтальпия h* сдвинута относительно h_pc: энергетическая невязка отличается от размерной',
'на кратное невязки массы. Нули совместной системы те же. Физический глобальный дефект ниже',
'вычислен отдельно по размерным G[кг/с], h[Дж/кг] и Q[Вт], без сдвига энтальпии.',
'Loss=mean(r_m²)+mean(r_E²)+r_p²+100×штраф допустимости. На принятых решениях штраф=0.',
'Эталон не используется ни в обучении, ни в инициализации, ни при выборе контрольного состояния.',
'Adam1e−3,10000шагов,3инициализации(0,1,2). Выбор лучшего loss среди записей каждые50шагов.',
'L-BFGS сохранен отдельным дополнительным этапом; графики и основные показатели относятся к Adam.',
'',
'ЧТО ПЕРЕНЕСЕНО И ЧТО ПРИНЯТО ЗДЕСЬ',
'Перенесены: объемная невязка, полная Type-B реконструкция, p=2, веса, re/rs,4×60SiLU,Adam1e−3.',
'Адаптированы:1Dстационарная система канала,2выхода сети, нормировки, точная BC, интегральный импульс.',
'Статья не задает воспроизводимого рецепта границ V_i. Выбранная геометрия — наше явное допущение.',
'На регулярных точках грани совпадают, и одинаковые потоки получаются автоматически из одинаковой MLS.',
'Дополнительный опыт: внутренние точки смещены на uniform[−0.2h,0.2h], границы неподвижны.',
'Ширина локального объема остаетсяh. Есть перекрытия/промежутки; это собственный тест чувствительности.',
'Сумма локальных балансов в таком опыте НЕ трактуется как физический баланс всего канала.',
'Сам способ образования нелинейного потока(произведение реконструированных полей) явно выбран здесь.',
'',
'НЕЗАВИСИМЫЙ ЭТАЛОН',
'G*=const; h*(z)=h_in*+q*z/G*. Скалярный корень интегрального баланса давления.',
f"G={ref['continuous']['mdot_kg_s']:.12f}кг/с; h_out={ref['continuous']['h_out_J_kg']:.6f}Дж/кг.",
f"Изменение расхода Gauss1024→2048: {ref['quadrature_relative_flow_change']:.3e} относительно.",
f"Донор128: {ref['donor']['mdot_kg_s']:.12f}кг/с, отличие {100*ref['donor']['relative_flow_difference_from_continuous']:.6f}%.",
'Донорный профиль имеет полушаговый сдвиг. Его отличие не называется ошибкой обучения LSFVP.',
'',
'РЕЗУЛЬТАТЫ ADAM (ДИАПАЗОН ПО3ИНИЦИАЛИЗАЦИЯМ)',
]
for geo in names:
    group = [r['stages']['adam'] for r in runs if r['geometry'] == geo]
    lines.append(names[geo]+':')
    for label, key, factor in [
        ('Максимальная ошибка G по z,%', 'flow_max_relative', 100),
        ('Максимальная ошибка h / прирост h,%', 'enthalpy_max_over_rise', 100),
        ('Абсолютный глобальный дефект энергии / Q,%', 'energy_global_relative', 100),
        ('Абсолютный глобальный дефект массы / Gэт,%', 'mass_global_relative', 100),
        ('Абсолютный дефект перепада давления,%', 'pressure_global_relative', 100),
        ('Loss', 'loss', 1), ('Время обучения CPU,с', 'seconds', 1)]:
        vals = [abs(m[key])*factor for m in group]
        lines.append(f'  {label}: {min(vals):.6g} ... {max(vals):.6g}')
lines += [
'',
'ИНТЕРПРЕТАЦИЯ',
'Этот опыт проверяет, может ли полная центральная реконструкция получить стационарное решение канала.',
'Стационарный профиль здесь особенно простой: постоянный расход и линейная энтальпия;',
'квадратичный MLS точно воспроизводит такую форму, поэтому это не строгий тест сложных волн.',
'Результат не доказывает точности периода, DR, момента потери устойчивости или перехода через нулевой расход.',
'Также он не устанавливает превосходства над текущим донорным PINN: для этого нужен отдельный одинаковый протокол.',
'',
'ВОСПРОИЗВЕДЕНИЕ',
'Из /Users/suchotin/pinn:',
'MPLCONFIGDIR=/tmp/pinn_mpl_cache .venv/bin/python Supercritical_stability_PINN/experiments/steady_lsfvp_20261015/train.py --output /absolute/path/to/new/results',
'Исходные расчетные программы и презентация в этом опыте не изменялись.',
]
(OUT/'protocol.txt').write_text('\n'.join(lines)+'\n')
manifest = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                source_sha256={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest()
                               for f in ['reference.py','train.py','summarize.py']},
                geometry=['regular','irregular_local'], seeds=[0,1,2], dtype='float64',
                architecture=[1,60,60,60,60,2], activation='SiLU', adam_lr=.001, adam_steps=10000,
                particles=129, neighbor_radius_h=3.1, coordinate_scale_h=.2,
                supplied_reference_in_training=False)
(OUT/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
print('\n'.join(lines[lines.index('РЕЗУЛЬТАТЫ ADAM (ДИАПАЗОН ПО3ИНИЦИАЛИЗАЦИЯМ)'):]))
