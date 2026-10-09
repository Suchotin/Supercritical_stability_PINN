from pathlib import Path
import json,ast
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True)))
def code(s):
 ast.parse(s);cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(keepends=True)))
md('''# v13: параметрический PINN с расширенной IAPWS EOS

Это **короткая проверка обучения с холодного состояния**, а не готовый длинный расчёт DWO. Нейросеть имеет непрерывные входы координаты, времени, N_SPC, K_out и Q10. Обучаются все веса обеих MLP; интегратор времени и траектории TEMPA в потере не используются.

Для запуска на cvh100 выберите ядро **PINN H100 (CUDA)** и выполните **Run → Run All Cells**. По умолчанию будет обучено 0.5 с от начала нагрева. На H100 такой тест занимает несколько минут. Прохождение теста не даёт оценки времени полного расчёта на тысячи секунд.

Нужны лежащие рядом файлы `v13_parametric_verified.py`, `v13_neural_gn.py`, `audit_parametric_domain.py`, `v13_parametric_physics_iapws_cold.npz`, `read_strict_xlsx.py` и восемь XLSX Чуркина. Старый ноутбук и результаты с прежней EOS сохраняются отдельно.
''')
code('''import json
from pathlib import Path
import torch
import v13_parametric_verified as core
from audit_parametric_domain import audit_domain

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
if not torch.cuda.is_available():
    raise RuntimeError("CUDA недоступна. Выберите ядро PINN H100 (CUDA) на сервере cvh100.")
physics = core.Physics("v13_parametric_physics_iapws_cold.npz", device="cuda")
rows, traces = core.read_benchmarks(".")
print("GPU:", torch.cuda.get_device_name(0))
print("Параметры: N_SPC 0.5–2.5; K_out 2–20; Q10 21336–106680 Вт")
print("EOS при 25 МПа; нижняя граница h* =", round(physics.c["h_lo"], 4))
print("Загружено случаев Чуркина:", len(rows))
''')
md('''## Настройки

`DURATION` — конечное время в секундах **от начала нагрева**, не длительность добавки при продолжении. Установив большее значение после завершения короткого теста, вы продолжите ту же холодную историю. Быстрый и точный длинный прогон пока не подтверждён.

`RESUME` автоматически включается только при наличии результата в выбранной папке. Для нового обучения с нуля задайте новую папку `OUTPUT`. Контрольные точки прежней EOS несовместимы с новой физикой.

Мощность сохраняется: `Q(τ)=Q10·clip(τ/10,0,1)+21.336·max(τ−10,0)` Вт. Q10 — независимый непрерывный параметр; поздний наклон фиксирован. τ=0 соответствует 2 с в XLSX: холодная циркуляция уже установлена, начальный разгон из нулевого расхода не входит в эту постановку.
''')
code('''DURATION = 0.5
OUTPUT = Path("results_parametric_iapws_verified")
RUN_TRAINING = True
RESUME = (OUTPUT / "family.pt").exists()
cfg = core.TrainConfig(duration=DURATION, window=0.05)
print("Продолжение сохранённой холодной истории" if RESUME else "Новое обучение с холодного состояния")
print("Конечное время:", DURATION, "с; папка:", OUTPUT.resolve())
if RESUME:
    existing = core.load_family(physics, OUTPUT / "family.pt")
    print("Уже принято:", existing.elapsed, "с")
''')
code('''family = None
if RUN_TRAINING:
    family, training_records = core.train_family(physics, rows, cfg, output=OUTPUT, resume=RESUME)
elif (OUTPUT / "family.pt").exists():
    family = core.load_family(physics, OUTPUT / "family.pt")
if family is not None:
    print(f"Сохранена холодная история до {family.elapsed:.6f} с")
else:
    print("Контрольной точки пока нет. Для обучения установите RUN_TRAINING = True.")
''')
md('''## Независимая проверка

Каждое окно уже проверялось при обучении на 5427 сочетаниях параметров и дополнительной меняющейся выборке. Ниже используется другой набор: 8192 точки Sobol, решётка 17³, восемь случаев Чуркина и 31 момент на окно. Проверяется исходная физическая невязка и выход за табулированную EOS.

Даже этот аудит проверяет конечную выборку и исходную пространственную сетку LSFVP; он не доказывает точность на всём континууме. DWO требуют отдельного длинного прогона и сопоставления частоты, роста амплитуды и фазы.

Если обучение остановилось с `Physical residual gate failed`, следующий блок можно выполнить отдельно: он проверит только сохранённую историю. Не увеличивайте порог автоматически.
''')
code('''if (OUTPUT / "family.pt").exists():
    family = core.load_family(physics, OUTPUT / "family.pt")
    audit = audit_domain(core, physics, family, rows, count=8192, seed=837199, grid=17, nt=31)
    (OUTPUT / "domain_audit.json").write_text(json.dumps(audit, indent=2))
    worst = max((r["max_case_loss"] for r in audit["windows"]), default=float("inf"))
    print("Проверенный горизонт:", audit["elapsed"], "с")
    print("Сочетаний параметров:", audit["parameter_count"])
    print("Максимальная взвешенная невязка:", f"{worst:.3e}", "при пороге 1e-8")
    print("Порог пройден:", audit["passed_sampled_residual_gate"])
    print("Проверенные состояния внутри таблицы EOS:", audit["inside_tabulated_EOS"])
    print("Отчёт:", (OUTPUT / "domain_audit.json").resolve())
else:
    print("Сохранённых принятых окон пока нет.")
''')
md('''## Источники EOS

Нижняя физическая граница расширена примерно с 463 до 340 К при 25 МПа. Использованы [IAPWS-IF97](https://iapws.org/technical-guidance/release/IF97-Rev) и [IAPWS R12-08 для вязкости](https://iapws.org/technical-guidance/release/viscosity). Плотность и её производная вычисляются согласованно из одной таблицы. Горячий участок сохранён.

Численные проверки расширения и ограничения постановки описаны в `EOS_AND_TRAINING_UPDATE.md` и `expanded_eos_validation.json`.
''')
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='PINN H100 (CUDA)',language='python',name='pinn-h100'),language_info=dict(name='python',version='3.10')),nbformat=4,nbformat_minor=5)
for i,c in enumerate(cells):c['id']=f'v13-iapws-{i:02d}'
Path('pinn_v13_parametric_iapws.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1))
print('Notebook created; every code cell parsed successfully.')
