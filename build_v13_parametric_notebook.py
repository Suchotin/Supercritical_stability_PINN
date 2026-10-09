from pathlib import Path
import json
cells=[]
def md(s): cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
def code(s): cells.append(dict(cell_type='code',metadata={},source=s.splitlines(True),execution_count=None,outputs=[]))
md(r'''# v13: непрерывное семейство режимов с Power Ramp

Обучаем нейронные поля $G_\theta(z,\tau;N_{SPC},K_{out},Q_{10})$ и $h_\theta(z,\tau;N_{SPC},K_{out},Q_{10})$ **с холодного состояния**. Все слои пространственной и временной ветвей обучаются по исходным уравнениям v13 LSFVP upwind. XLSX содержат условия нагрева и эталон для последующей проверки; переходные расходы не входят в loss.

Это новый параметрический эксперимент. Восемь режимов и промежуточные параметры обучаются совместно. Полное семейство до DWO ещё предстоит проверить: короткий тест не доказывает правильность многотысячной траектории или карты устойчивости.

**Запуск:** распакуйте `v13_parametric_neural_bundle.zip`, откройте этот ноутбук в его папке и выполните ячейки сверху вниз. По умолчанию выбран короткий тест. Длительное обучение включается явно в ячейке конфигурации. Два существующих холодных прогона используют другие файлы и папки.''')
code('''# В отдельном окружении: %pip install torch numpy pandas matplotlib
# Для H100 используйте уже установленную CUDA-версию torch.
# При необходимости ДО импорта torch: os.environ["CUDA_VISIBLE_DEVICES"] = "2"
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from v13_parametric_neural import (
    Physics, TrainConfig, NeuralFamily, ConditionalNet, parameters,
    read_benchmarks, train_family, load_family, audit_family, compare_benchmarks,
)
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
physics = Physics("v13_parametric_physics.npz", device=DEVICE)
print("Устройство:", torch.cuda.get_device_name() if DEVICE == "cuda" else "CPU")
print("Точность: float64; пространственных контрольных объёмов:", len(physics.z))''')
md(r'''## Три непрерывных параметра

- $N_{SPC}\in[0.5,2.5]$ задаёт энтальпию холодной воды и входа.
- $K_{out}\in[2,20]$ задаёт сопротивление на выходе.
- $Q_{10}\in[21336,106680]$ Вт задаёт мощность через 10 с **от начала нагрева**.

Обозначения времени: $\tau=t_{\mathrm{XLSX}}-2$ с. Состояние $\tau=0$ — уже установленный холодный расход до включения нагрева. Гидравлический запуск из нулевого расхода на первых двух секундах XLSX не моделируется, как и в текущем холодном v13.

Во всех восьми таблицах:
$$Q(\tau;Q_{10})=Q_{10}\,\mathrm{clip}(\tau/10,0,1)+21.336\max(\tau-10,0)\quad[\mathrm{Вт}].$$

Сеть получает **параметр всей истории рампы** $Q_{10}$; мгновенная мощность вычисляется из него и времени. Это семейство рамп фиксированной формы, а не произвольный сигнал $Q(t)$. Промежуточные мощности допустимы независимо от двух остальных входов. Новые сочетания внутри прямоугольного диапазона являются новыми физическими экспериментами; восемь XLSX сами по себе их не верифицируют.''')
code('''rows, reference_traces = read_benchmarks(".")
benchmark_table = pd.DataFrame(rows)
display(benchmark_table[["nspc", "kout", "q10", "slope", "power_max_error_W", "end_tau"]])
assert benchmark_table.power_max_error_W.max() < .01
print("Рампа совпадает с мощностью в каждом XLSX с точностью лучше 0,01 Вт.")''')
code('''tau = torch.linspace(0, 1800, 401, device=physics.z.device)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for q10 in [21336., 42672., 53340., 64008., 85344., 106680.]:
    p = physics.z.new_tensor([[1.5, 20., q10]])
    q = physics.power(tau, p)[0].cpu().numpy()/1000
    ax[0].plot(tau.cpu()+2, q, label=f"Q₁₀ = {q10/1000:g} кВт")
    short = torch.linspace(0, 14, 201, device=physics.z.device)
    ax[1].plot(short.cpu()+2, physics.power(short, p)[0].cpu()/1000)
for a in ax:
    a.set(xlabel="Время Чуркина, с", ylabel="Мощность, кВт")
    a.grid(alpha=.2)
ax[0].legend(fontsize=8); ax[1].set_title("Холодный старт и первые 10 с нагрева")
plt.tight_layout(); plt.show()''')
md(r'''## Физика и явно заданное продолжение семейства

Сохранены геометрия, EOS при 25 МПа с исходными продолжениями на краях, переменное трение, донорные потоки и интегральный баланс импульса v13. Матрицы LSFVP преобразованы в разреженные индексы с сохранением каждого ненулевого коэффициента. Давление и время нормированы одинаковыми опорными масштабами для всех режимов; физические размерные условия от этого не меняются.

**Политика перепада давления:** сначала решается скалярный *стационарный холодный баланс* при $K_{out}=20$, $\Delta p=120$ кПа. Затем при другом $K_{out}$ перепад вычисляется из того же баланса при сохранённом холодном расходе и остаётся постоянным во времени. Это допущение для непрерывного семейства, согласованное с почти одинаковыми холодными расходами серии $N_{SPC}=1.5$; сами XLSX не определяют уникальный закон $\Delta p(N_{SPC},K_{out})$. Оно даёт до 0,63% расхождения с холодными расходами восьми таблиц. Переходные расходы не используются для настройки давления.

**Продолжение рампы:** по умолчанию после конца записи XLSX сохраняется наклон 21,336 Вт/с. Это экстраполяция заданного закона, а не измеренные данные. Если нужен выход на постоянную мощность, задайте `hold_time` — единое время остановки рампы в секундах $\tau$. В старом однорежимном ноутбуке мощность удерживалась после конца его таблицы; здесь это не включается скрыто. Сравнение с каждым XLSX ограничено его фактическим временем записи.

$N_{SPC}=2.5$ затрагивает холодное продолжение исходной EOS. Для строгой количественной верификации это также нужно проверить отдельно.''')
code('''p_cases = physics.z.new_tensor([[r["nspc"], r["kout"], r["q10"]] for r in rows])
with torch.no_grad():
    g0, dp0, _ = physics.cold(p_cases)
cold_check = benchmark_table[["nspc", "kout", "cold_mdot"]].copy()
cold_check["PINN cold kg/s"] = g0.cpu().numpy()*physics.c["K_FLOW"]
cold_check["error %"] = 100*(cold_check["PINN cold kg/s"]/cold_check.cold_mdot-1)
cold_check["dp kPa"] = dp0.cpu().numpy()*physics.c["rho_pc"]*physics.c["w0"]**2/1000
display(cold_check)''')
md(r'''## Что обучается и что ускорено

В каждом временном окне обучаются **все веса двух условных MLP**. Пространственная ветвь зависит от $z$, трёх параметров и предыдущего нейронного профиля; временная — от локального времени и трёх параметров. Их обучаемые признаки перемножаются. Выходы дополнительно нормированы известными масштабами мощности, плотности и $N_{SPC}$; это не задаёт готовую траекторию. Фиксированных гармоник, обучаемого массива состояний по ячейкам и численного шага по времени нет.

$$u_k(z,s;p)=u_{k-1}(z,1;p)+\Delta t_k^*s\,F_{\theta_k}(z,s;p).$$
В первом холодном окне только для энтальпии множитель $s$ заменён на $s^2$: её начальная производная равна нулю. Для расхода остаётся $s$: его начальная производная определяется физическими балансами, и занулять её во всём канале нельзя. На стыках сохраняется точное равенство функций для произвольных координат и параметров. Временные производные вычисляются аналитическим распространением производной через слои, эквивалентным autograd. По времени решение непрерывно, но глобальная гладкость производных на стыках не навязывается.

Для скорости пространственная ветвь считается один раз на пару «координата–режим», временная — один раз на пару «время–режим». EOS и трение работают с постоянными GPU-буферами. Повторные начальные профили кэшируются как точные значения сетей; между восемью решениями ничего не интерполируется. Каждый замороженный блок записывается на диск один раз; `family.pt` содержит небольшой атомарный индекс файлов. Компиляция ускоряет loss и градиент, сохраняя float64.

Проверка каждого окна использует исходные невязки массы, энергии и импульса. Порог применяется к **худшему режиму**, включая отдельные параметры и моменты времени. Это проверка конечной выборки, не математическая оценка ошибки на всём континууме и не доказательство DWO.''')
md('''## Конфигурация и запуск

`smoke` — короткая проверка всей трёхмерной области с холодного состояния. `full` — обучение до самого длинного XLSX. Папка результатов отдельная. Для продолжения задайте прежнюю папку и `RESUME=True`.

Оптимизатор проверяет также параметры вне обучения и стремится к половине допустимого порога, оставляя запас. После исчерпания бюджета и неуспешной проверки окно уменьшается; непрошедшее решение не сохраняется как принятое будущее. Если обучение остановилось на пороге, уменьшать требования к невязке для получения красивых колебаний не следует: нужно улучшать сеть, выборку или оптимизацию. Первые 10 с и возможный момент остановки рампы точно разделены границами окон. Длительность полного обучения заранее не обещается.''')
code('''MODE = "smoke"  # "smoke" или "full"
RUN_TRAINING = False  # поставить True для запуска
RESUME = False
OUTPUT = Path("results_v13_parametric_neural_smoke" if MODE == "smoke" else "results_v13_parametric_neural_full")

cfg = TrainConfig(
    duration=.1 if MODE == "smoke" else float(benchmark_table.end_tau.max()),
    window=.05 if MODE == "smoke" else .5,
    min_window=.025,
    width=48, depth=2, rank=16,
    n_sobol=64, n_validation=16, nt=12,
    adam=200, lbfgs=8000, chunk=25,
    target=1e-8,
    compile=(DEVICE == "cuda"),
    hold_time=None,  # секунды от начала нагрева; None = рампа продолжается
    seed=1301,
)
# 64 точки Соболя + 8 случаев + 8 углов + 48 точек граней; ещё 16 режимов вне обучения.
print(cfg)
print("Обучаемых весов в одном окне:", sum(p.numel() for p in ConditionalNet(cfg.width,cfg.depth,cfg.rank).parameters()))
print("Конечное время Чуркина:", cfg.duration+2, "с")''')
code('''family = None
if RUN_TRAINING:
    family, training_records = train_family(physics, rows, cfg, output=OUTPUT, resume=RESUME)
elif (OUTPUT/"family.pt").exists():
    family = load_family(physics, OUTPUT/"family.pt")
    saved_config = torch.load(OUTPUT/"family.pt", map_location="cpu", weights_only=True)["config"]
    cfg.hold_time = saved_config["hold_time"]
    print("Загружено принятое решение до τ =", family.elapsed)
else:
    print("Обучение не запущено. Установите RUN_TRAINING=True в предыдущей ячейке.")''')
md('''## Как смотреть статус

Ячейку ниже можно выполнять в отдельном ноутбуке, пока обучение идёт. `family.pt` вместе с подпапкой `networks/` содержит только принятые окна и записывается атомарно; `progress.json` содержит также отклонённые попытки. Достигнутое время — физическое, `seconds` — затраченное машинное время. Ctrl+C прерывает обучение; последнее принятое окно остаётся доступно для возобновления.''')
code('''if (OUTPUT/"family.pt").exists():
    state = torch.load(OUTPUT/"family.pt", map_location="cpu", weights_only=True)
    print(f"Принято: τ={state['elapsed']:.3f} с; время Чуркина={state['elapsed']+2:.3f} с")
    print("Окон:", len(state["dts"]))
    display(pd.DataFrame(state["records"]).tail(8))
else:
    print("Принятых окон пока нет.")''')
md('''## Независимые параметры и произвольные координаты

Параметры не округляются к восьми режимам. Новые значения входят прямо в MLP. Запрашивать время за пределами принятых окон нельзя. Следующий пример использует мощность 53,340 кВт, которой нет среди восьми исходных рамп.''')
code('''if family is not None and family.elapsed > 0:
    p_new = physics.z.new_tensor([[1.25, 7.3, 53340.]], requires_grad=True)
    z_new = torch.linspace(0, 1, 193, device=physics.z.device, requires_grad=True)
    t_new = physics.z.new_tensor([family.elapsed*.5, family.elapsed])
    fields = family.evaluate(z_new, t_new, p_new)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    for j, t in enumerate(t_new):
        ax[0].plot(z_new.detach().cpu(), fields[0,j,:,0].detach().cpu()*1000, label=f"τ={float(t):.3f} с")
        ax[1].plot(z_new.detach().cpu(), fields[0,j,:,1].detach().cpu()/1000)
    ax[0].set(xlabel="z/L", ylabel="Расход, г/с"); ax[0].legend()
    ax[1].set(xlabel="z/L", ylabel="Энтальпия, кДж/кг")
    plt.tight_layout(); plt.show()
    dparam, dz = torch.autograd.grad(fields[...,0].sum(), (p_new,z_new))
    print("Производные по параметрам и координате конечны:", bool(torch.isfinite(dparam).all() & torch.isfinite(dz).all()))''')
code('''if family is not None and family.elapsed > 0:
    fresh_p = parameters(physics, rows, count=32, seed=90721, anchors=False)
    audit = audit_family(family, fresh_p, nt=19, hold_time=cfg.hold_time)
    audit_table = pd.DataFrame(audit)
    display(audit_table.tail())
    print("Наибольшая невязка на новой выборке:", audit_table.max_case_loss.max())
    (OUTPUT/"independent_audit.json").write_text(json.dumps(audit,indent=2))
    if audit_table.max_case_loss.max() > cfg.target:
        print("Новая выборка не прошла порог: перенос по параметрам пока не подтверждён.")''')
md('''## Сравнение с восемью TEMPA SC

Эта ячейка впервые использует переходные расходы XLSX. Графики обрезаются по общему интервалу данных и принятого решения. Для DWO дополнительно понадобятся периоды, рост амплитуды, фазовый сдвиг плотности вдоль канала и сходимость по сетке/окнам — одного малого loss недостаточно.''')
code('''if family is not None and family.elapsed > 0:
    comparison, curves = compare_benchmarks(family, rows, reference_traces, stride=2)
    display(pd.DataFrame(comparison))
    fig, axes = plt.subplots(4, 2, figsize=(13, 12), squeeze=False)
    for ax, curve in zip(axes.flat, curves):
        r = curve["row"]
        ax.plot(curve["t_excel"], curve["truth"][:,0]*1000, label="TEMPA SC", lw=1.4, marker="." if len(curve["t_excel"]) < 3 else None)
        ax.plot(curve["t_excel"], curve["prediction"][:,0]*1000, label="Нейронное семейство", lw=1.1, marker="x" if len(curve["t_excel"]) < 3 else None)
        ax.set(title=f"Nspc={r['nspc']}, Kout={r['kout']:g}, Q₁₀={r['q10']/1000:g} кВт", xlabel="Время Чуркина, с", ylabel="Входной расход, г/с")
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()
    (OUTPUT/"benchmark_comparison.json").write_text(json.dumps(comparison,indent=2))''')
metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.10'))
Path('pinn_v13_parametric_neural.ipynb').write_text(json.dumps(dict(cells=cells,metadata=metadata,nbformat=4,nbformat_minor=4),ensure_ascii=False,indent=1))
print('Notebook cells:',len(cells))
