"""Build a self-contained notebook on the attached v13 foundation."""
from pathlib import Path
import json,copy
base=Path(__file__).resolve().parent
original=json.loads((base/'pinn_v13_fixed_final_source.ipynb').read_text())
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
def code(s):cells.append(dict(cell_type='code',metadata={},source=s.splitlines(True),outputs=[],execution_count=None))
md('''# v13 sequential — воспроизводимые растущие DWO

Получен физический тест смены устойчивости **в дискретных балансах приложенного v13_fixed_final**:
при постоянной мощности, соответствующей 1500 с, возмущение затухает; для 1760 с растёт с периодом около 5,93 с.
Числа 1500/1760 обозначают точки исходной рампы, по которым выбирается постоянная мощность. Время графиков отсчитывается заново от возмущения.

**Что обучается:** локальная сеть `y(s)=y₀+[tanh(a·s+b)−tanh(b)]·C·W`.
Скрытые признаки фиксированы, выходные веса `W` обучаются методом Ньютона на остатках балансов.
`y` содержит G и h во всех CV и отдельный входной расход. Это последовательная нейронная коллокация / fixed-feature PINN;
она близка к неявному временному интегратору в нейронном базисе. Результат не доказывает обучаемость прежней глобальной MLP `(z,t)`.

Жёсткий IC обеспечен вычитанием значения признаков при `s=0`; принятое окно больше не меняется.
Точки обучения включают правый конец окна (Radau): это сохраняет алгебраическую согласованность состояния на стыке.
На дополнительных временных точках проверяется максимум остатка каждой CV, а не только средний loss.

**Без подгонки траекторий:** расход Excel не входит в loss, частота и рост не задаются в сети.
Как и в оригинале, холодный расход Excel участвует в исходной нормировке Case.
Стационарное состояние получается из балансов. Собственная мода служит малым начальным возмущением и независимым эталоном роста;
ниже есть дополнительный запуск от обычного гладкого пространственного возмущения, без собственной моды в IC.

Это подтверждение малосигнальной DWO-неустойчивости модели при постоянной мощности, не подтверждение насыщенного предельного цикла
или полного прохождения рампы 2–2000 с. Расчёт прекращается при обратном течении или выходе за внутренний диапазон EOS.

Запуск: разместить ноутбук рядом с `Churkin-Kout20-Nspc2.0-Transient-Water-Vertical.xlsx`, выполнить сверху вниз.
Нужны numpy, scipy, pandas, matplotlib, torch, iapws, openpyxl. Код самодостаточен; вспомогательные `.py` не требуются.
Кэш `v13_seq_cubic_25mpa.npz` создаётся отдельно: старый одноимённый кэш проекта имеет несовместимый 2D-формат.
''')
code('import torch\ntorch.set_default_dtype(torch.float64)\ntorch.set_num_threads(1)\n')
md('## Исходная физика v13\nКопии исходных ячеек: EOS, Case, замыкания и фактический residual. Изменены только точность float64, имя кэша и отключён длительный baseline-прогон.\n')
for i in [1,2,3,4,5,6,7,8,9,11,13,18,19,23,26]:
 s=''.join(original['cells'][i]['source']).replace('iapws_density_spline_25mpa.npz','v13_seq_cubic_25mpa.npz')
 if i==23:s=s.replace('dtype = torch.float32','dtype = torch.float64')
 if i==26:s=s.split('# Quick benchmark sanity check')[0]
 code(s)
md('## Последовательная сеть\nДля регулярного облака, положительного расхода и P_CONV=0 оператор сводится к donor-разностям. Далее эта же система записана разреженно. Численный тест ниже сравнивает её непосредственно с исходным torch residual.\n')
code((base/'v13_sequential.py').read_text())
code("system=V13System(globals(),n=128)\n")
check=(base/'check_v13_sequential.py').read_text()
check=check[check.index('rng=np.random'):]
code('ns=globals();s=system;n=s.n\n'+check)
md('## Два режима, независимая линеаризация и нейронный марш\nПериод и рост измеряются по комплексной модальной проекции вычисленной траектории на интервале 2–20 с. После затухания до численного порога оценивать growth rate нельзя.\n')
code('''import json
from pathlib import Path
out=Path('results_v13_sequential');out.mkdir(exist_ok=True)
reports=[]
for regime in [1500,1760]:
    steady,q=system.steady(regime)
    lam,vec,projection=system.mode(steady,q)
    initial=system.consistent(steady+1e-5*vec.real/np.max(np.abs(vec.real)),q)
    run=march(system,initial,40.,q,dt=.5)
    measured=modal_metrics(run,steady,projection,fit_start=2.,fit_end=20.)
    reference=independent_reference(system,initial,run['t'],q,rtol=2e-11,atol=1e-13)
    ref_error=float(np.max(np.abs(reference-run['y'])))
    assert ref_error<2e-7
    assert measured['sigma']*lam.real>0
    assert abs(measured['sigma']-lam.real)<1e-3
    assert abs(measured['period']-2*np.pi/lam.imag)<.01
    reports.append(dict(regime=regime,linear_sigma=lam.real,linear_period=2*np.pi/lam.imag,
                        **measured,max_residual=float(run['errors'].max()),reference_error=ref_error))
    np.savez_compressed(out/f'n128_t{regime}_dt0.5.npz',**run,steady=steady,
                        projection=projection,eigenvalue=lam,kflow=system.kg)
    np.savez_compressed(out/f'reference_{regime}.npz',t=run['t'],y=reference)
print(pd.DataFrame(reports).to_string(index=False))
''')
plot=(base/'plot_v13_sequential.py').read_text().split("if __name__=='__main__':")[0].replace('from v13_sequential import sample_run','')
code(plot+"\nfig=plot_results(out,system)\nplt.show()\n")
md('## Возмущение без собственной моды\nЗадаётся только малое гладкое пространственное отклонение энтальпии. Временной синусоиды, заданной частоты или подгонки расхода нет. Алгебраические расходы согласуются с балансами один раз, перед запуском.\n')
code('''steady,q=system.steady(1760)
initial=steady.copy()
initial[128:256]+=1e-5*np.sin(np.pi*(np.arange(128)+.5)/128)
initial=system.consistent(initial,q)
generic=march(system,initial,60.,q,dt=.5)
lam,vec,projection=system.mode(steady,q)
metrics=modal_metrics(generic,steady,projection,fit_start=10.,fit_end=50.)
assert metrics['sigma']>0 and abs(metrics['sigma']-lam.real)<1e-3
print('Гладкое возмущение:',metrics)
np.savez_compressed(out/'generic_1760.npz',**generic,steady=steady,kflow=system.kg)
tdense=np.linspace(0,60,2001)
ydense=sample_run(generic,tdense)
fig,ax=plt.subplots(figsize=(10,3.5),layout='constrained')
ax.plot(tdense,(ydense[:,-1]-steady[-1])*system.kg*1e6)
ax.set(xlabel='Время после возмущения, с',ylabel='Отклонение входного расхода, мг/с',
       title='Растущие DWO после обычного гладкого возмущения')
ax.grid(alpha=.2);fig.savefig(out/'generic_disturbance.png',dpi=160)
plt.show()
''')
md('''## Интерпретация и границы результата

- Физика: сохранены масса, консервативная энергия `(rho+h·chi) h_t`, интегральный импульс, свободный входной расход,
  Blasius с исходным ламинарным переходом, кубическая IAPWS EOS и линейная интерполяция вязкости из исходного residual.
- Это исследование той же полу-дискретной модели с `acc=0`, не доказательство точности всех приближений относительно эксперимента.
- В `results_v13_sequential` сохранены **веса всех окон**, их начальные состояния, остатки и траектории. `sample_run` вычисляет саму сеть.
- Уменьшение окна 0,5 → 0,25 с и сетки 64/128/256 проверены отдельным запуском; отчёт находится в проекте.
- Полная переходная рампа и насыщенный предельный цикл требуют отдельной проверки. Нельзя подписывать эти графики как прохождение рампы 1500–1800 с.

Мотивация причинного обучения: [Wang, Sankaran, Perdikaris, Respecting causality](https://arxiv.org/abs/2203.07404).
Реализованный здесь fixed-feature марш — собственный способ решения балансов, не дословная реализация их causal-loss алгоритма.
''')
n=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.14'}},cells=cells)
for i,c in enumerate(cells):c['id']=f'v13seq-{i:03d}'
(base/'pinn_v13_sequential_dwo.ipynb').write_text(json.dumps(n,ensure_ascii=False,indent=1))
print('built',len(cells),'cells')
