"""Build the actual continuous-neural v13 notebook, with no time integrator."""
from pathlib import Path
import json
base=Path(__file__).resolve().parent
original=json.loads((base/'pinn_v13_fixed_final_source.ipynb').read_text())
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
def code(s):cells.append(dict(cell_type='code',metadata={},source=s.splitlines(True),execution_count=None,outputs=[]))
md('''# v13: непрерывная последовательная PINN

Здесь решение снова представлено **нейронными функциями Gθ(z,t), hθ(z,t)**.
Все слои активной сети обучаются по физическим невязкам. Нет независимых обучаемых значений в CV,
фиксированного временного базиса или численного интегратора, выдающего обучающие траектории.
Количество параметров сети не зависит от количества CV.

Доступны обычная совместная MLP (`joint`) и вариант с двумя обучаемыми MLP (`separable`).
В последнем пространственная ветвь строит обучаемые функции координаты, временная — обучаемые функции локального времени;
их произведения дают два непрерывных поля. **Обе ветви обучаются полностью.** При width=16, depth=2 используется 784 параметра на окно.

Для активного окна:

`u_k(z,s) = u_previous(z) + Δt* · s · Nθ_k(z,s, context(z))`, `0≤s≤1`.

Начальный профиль — точная функция предыдущих сетей, а не массив с интерполяцией. Все принятые сети заморожены.
Это обеспечивает C0-непрерывность по времени для любой координаты z. Производная по времени на стыке не зафиксирована жёстко.
Внутри окна производные вычисляются автодифференцированием.

`context(z)` содержит энтальпию, плотность и производную EOS начального профиля окна. Это известные непрерывные функции,
а не эталонные данные динамики. Координата z проходит гладкое логарифмическое преобразование, чтобы облегчить представление входной области.

**Физика:** исходный LSFVP residual v13 с кубической IAPWS EOS, свободным входным расходом и donor-потоками.
Основной прогон использует исходные точки выборки v13. Экспериментальные функции изменения точек выборки ниже по умолчанию не включены.
Формула энергии и интегрального импульса не заменяются.

**Проверяемый опыт:** горячее стационарное состояние из балансов при мощности режима 1760 с; один импульс мощности +0.5% длительностью 1 с;
затем постоянная мощность и свободный отклик. Ни период DWO, ни growth rate в сеть не внесены.
Стационарный скалярный корень используется только для задания IC, не для продвижения по времени.
Как и в исходном v13, холодный расход из Excel входит в нормировку Case; расход динамической траектории не входит в loss.

Этот файл умеет открыть уже обученную непрерывную сеть и продолжить её обучение. Текущий принятый интервал показывается ниже.
**Сам по себе малый loss не подтверждает DWO**: нужны достаточно длинный свободный отклик и независимые проверки.
''')
code('import torch\ntorch.set_default_dtype(torch.float64)\ntorch.set_num_threads(1)\n')
md('## Физические определения из приложенного v13\nИзменены точность float64 и имя совместимого одномерного кэша EOS; длительные старые прогоны отключены. Конфигурация физики создана непосредственно, без экземпляра FV-солвера. Временные численные интеграторы в этот ноутбук не включены.\n')
for i in [1,2,3,4,5,6,7,8,9,11,13,18,23,26]:
 s=''.join(original['cells'][i]['source']).replace('iapws_density_spline_25mpa.npz','v13_cubic_25mpa.npz')
 if i==23:s=s.replace('dtype = torch.float32','dtype = torch.float64')
 if i==18:s=s.split('class TabulatedClosures:')[0]
 if i==26:
  s=s.split('# Quick benchmark sanity check')[0]
  s=s.replace('fv = TempaFV(physics, case, N=60, friction="blasius", acc=0.0, cons=True)\ncase_fv, tab = fv.case, fv.tab',
      'from types import SimpleNamespace\ncase_fv = make_case_friction(case, "blasius")\ntab = SimpleNamespace(h_lo=eos25_ext.h_lo, h_hi=eos25_ext.h_hi)')
 code(s)
md('## Непрерывные сети и точная передача профиля\nВ CV вычисляются значения функции сети для невязки. Эти значения не являются отдельными обучаемыми параметрами. Кэш только повторяет вычисление той же функции в тех же координатах; при пространственном автодифференцировании кэш отключён.\n')
code((base/'v13_continuous_pinn.py').read_text())
md('## Необязательное уточнение всех весов\nLevenberg–Marquardt оптимизирует все параметры обеих нелинейных MLP. Временные производные в этом оптимизаторе вычисляются через forward-mode AD и проверены против исходного autograd residual. Это оптимизатор сети, а не интегратор состояний.\n')
code((base/'v13_nn_lm.py').read_text().replace('from v13_continuous_pinn import residual_stats\n',''))
md('## Конфигурация\nПо умолчанию открывается сохранённый результат. Для обучения с нуля переключите RUN_TRAINING=True и выберите новую директорию. Для продолжения существующей сети оставьте RESUME=True. Локальное обучение на CPU занимает десятки секунд и иногда минуты на окно; весь прогон может быть длительным.\n')
code('''from pathlib import Path
import json
from functools import partial
NS=globals()
REGIME=1760.
RESULTS=Path('results_v13_continuous_pilot_1760')
RUN_TRAINING=False
RESUME=True
DURATION=20.
WINDOW=.5
TARGET_LOSS=1e-8
NETWORK_KIND='separable'
WIDTH,DEPTH=16,2

if RUN_TRAINING:
    torch.manual_seed(42)
    try:
        profile,trace,diagnostics=march_pinn(
            NS,regime=REGIME,duration=DURATION,window=WINDOW,width=WIDTH,depth=DEPTH,
            adam=0 if RESUME else 100,lbfgs=1500,rounds=2,target=TARGET_LOSS,
            pulse=.005,output=RESULTS,network_kind=NETWORK_KIND,resume=RESUME,
            polisher=partial(lm_polish,max_nfev=80),adaptive_windows=True)
    except RuntimeError as error:
        print('Прогон остановлен на непрошедшем окне:',error)
        print('Принятый непрерывный префикс сохранён; непроверенное будущее не добавлено.')

if (RESULTS/'continuous_networks.pt').exists():
    solution=ContinuousSolution.load(RESULTS/'continuous_networks.pt',NS)
    accepted_end=sum(solution.factors)*K_TIME
    print(f'Принято {len(solution.networks)} нейронных окон, время 0…{accepted_end:.6f} с')
    print('Параметров в одной сети:',sum(p.numel() for p in solution.networks[0].parameters()))
    stats=pd.DataFrame(json.loads((RESULTS/'diagnostics.json').read_text()))
    print(stats[['t0','t1','loss','seconds']].tail(10).to_string(index=False))
else:
    solution=None
    print('Сохранённой сети рядом с ноутбуком нет. Для собственного прогона включите RUN_TRAINING.')
''')
md('## Значения между частицами: вычисляется сама сеть\nГрафики ниже строятся в произвольных координатах и временах, а не интерполяцией сохранённого массива CV. Они показывают только принятый интервал; наличие колеблющейся линии ещё не является проверкой DWO.\n')
code('''if solution is not None:
    dev=next(solution.networks[0].parameters()).device
    tt=torch.linspace(0,accepted_end,601,device=dev,dtype=dtype).reshape(-1,1)
    zz=torch.linspace(0,1,401,device=dev,dtype=dtype).reshape(-1,1)
    with torch.no_grad():
        gi,_=solution(torch.zeros_like(tt),tt)
        go,_=solution(torch.full_like(tt,float(zp_t[-1])),tt)
        gi=gi[:,0].cpu().numpy()*case_fv.G0_star*K_FLOW
        go=go[:,0].cpu().numpy()*case_fv.G0_star*K_FLOW
    flow0=solution.initial.g*K_FLOW
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    axes[0].plot(tt.cpu().numpy(),(gi-flow0)*1e6,label='Вход')
    axes[0].plot(tt.cpu().numpy(),(go-flow0)*1e6,label='Выход')
    axes[0].set(xlabel='Время, с',ylabel='Отклонение расхода, мг/с',title='Отклик непрерывной PINN')
    for ts in [0.,accepted_end/2,accepted_end]:
        with torch.no_grad():
            gg,hh=solution(zz,torch.full_like(zz,ts))
        axes[1].plot(zz.cpu(),(h_in+case_fv.nspc*hh[:,0]).cpu(),label=f't={ts:.2f} с')
        axes[2].plot(zz.cpu(),(gg[:,0]*case_fv.G0_star*K_FLOW).cpu(),label=f't={ts:.2f} с')
    axes[1].set(xlabel='z/L',ylabel='h*',title='Энтальпия: 401 произвольная координата')
    axes[2].set(xlabel='z/L',ylabel='Расход, кг/с',title='Расход: 401 произвольная координата')
    for a in axes:a.grid(alpha=.2);a.legend(fontsize=8)
    plt.show()
''')
md('## Проверка дифференцируемости сохранённой функции\nЗдесь используются 193 координаты, не совпадающие с обучающими CV.\n')
code('''if solution is not None:
    zcheck=torch.linspace(0,1,193,device=device,dtype=dtype).reshape(-1,1).requires_grad_(True)
    tcheck=torch.full_like(zcheck,min(.17,accepted_end/2),requires_grad=True)
    gc,hc=solution(zcheck,tcheck)
    for value in [gc,hc]:
        dzcheck,dtcheck=torch.autograd.grad(value.sum(),[zcheck,tcheck],retain_graph=True)
        assert torch.isfinite(dzcheck).all() and torch.isfinite(dtcheck).all()
    print('PASS: непрерывные поля и конечные производные по z и t вне обучающих точек')
''')
md('''## Что считать результатом

Локальная невязка в коде — взвешенный средний квадрат нормированных балансов:
`2·mean(Rmass²)+0.5·mean(Renergy²)+20·mean(Rmomentum²)`.
Порог 10⁻⁸ не означает максимум каждой невязки 10⁻⁸; максимумы записываются отдельно.
При обучении Adam/L-BFGS применяется алгебраическое предобусловливание энергии `E−h·M`,
но принятие окна проверяется по исходным трём невязкам.

Независимая валидация выполняется отдельным скриптом `validate_v13_continuous.py` уже после обучения.
Её данные не доступны функции обучения. Для подтверждения DWO необходимо проверить знак роста, период,
устойчивый контрольный режим и влияние длины окна/точности. Нельзя переносить результаты прежнего fixed-feature решателя на эту сеть.

Ограничения текущей реализации: положительное направление течения подразумевается ускоренным LM-оптимизатором;
основной residual сохраняет исходное upwind-ветвление. До применения LM к обратному течению его нужно доработать.
Полная рампа от холодного состояния и предельный цикл являются отдельными задачами и здесь не объявляются решёнными.
''')
md("""## Проверенный результат: два прогона по 20 секунд

При постоянной мощности режима 1760 после единственного импульса сеть воспроизвела растущую колебательную моду: σ = +0.066929 с⁻¹, T = 5.93573 с.
Независимый расчёт после обучения: σ = +0.066905 с⁻¹, T = 5.93511 с. Относительное расхождение комплексной модальной амплитуды — 0.40%.
Контроль 1500: σ = −0.46568 с⁻¹ (сеть), −0.45872 с⁻¹ (проверка); затухающая мода оценена на 2–7 с до выхода на численный фон.

Числа относятся к сохранённым контрольным прогонам, а не автоматически к любому повторному обучению.
Это свидетельство воспроизведения DWO данной моделью v13 в этом опыте. Сходимость по пространственной сетке и систематическое уточнение длины окна ещё не проверены.
Подробности и ограничения: `DWO_v13_continuous_result.md`.
""")
for i,c in enumerate(cells):c['id']=f'continuous-v13-{i:03d}'
nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.14'}},cells=cells)
(base/'pinn_v13_continuous_neural.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1))
print('Built',len(cells),'cells')
