# Литература для обзора: v13 LSFVP-PINN, DWO и непрерывное семейство режимов

Этот список разделяет **прямые методические источники**, на которые действительно
опирается архитектура, и **контекстные источники** для постановки задачи и
валидации. Это важно: например, TEMPA-SC используется как эталон сравнения, но
его переходные траектории не входят в функцию потерь PINN.

## Короткая карта «компонент — источник»

| Компонент работы | Основные источники | Что взято в проект |
|---|---|---|
| PINN без меток траектории | [1] | Представление полей нейросетью и loss из уравнений, IC и BC |
| LSFVP-upwind residual | [2], [3] | Интегральные балансы по виртуальным контрольным объёмам; поток через грани; консервативная постановка |
| Последовательные временные окна | [4], [5], [6] | Оконная тренировка вместо одного all-at-once пространства-времени; точная передача состояния на стыке |
| Причинность и трудность all-at-once PINN | [6], [7] | Мотивация ухода от глобальной оптимизации; отдельная проверка каждого окна |
| DWO при сверхкритическом давлении | [8], [9], [10] | Геометрия, режимы `N_SPC`, `K_out`, рампа мощности и TEMPA-SC-верификация |
| Свойства воды и замыкания | [11] | EOS при 25 МПа, плотность и производная плотности по энтальпии |
| Нейросети для DWO как контраст | [12] | Показывает, что существующая ML-работа по DWO обычно data-driven, в отличие от physics-only PINN |

## Прямые методические источники

### [1] Базовая PINN-постановка

Raissi, M., Perdikaris, P., Karniadakis, G. E. **Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.** *Journal of Computational Physics*, 378, 686–707 (2019). https://doi.org/10.1016/j.jcp.2018.10.045

Использование: исходная идея нейросети как непрерывной аппроксимации полей,
обучаемой по физическим residuals. В нашей работе это не точечная strong-form
невязка исходной статьи: пространственная часть заменена LSFVP-балансами [2].

### [2] LSFVP-PINN — обязательный первоисточник

Zhang, Z., Liu, X., Chen, S. **LSMPS-PINN and LSFVP-PINN: Complementary meshless operator learning strategies for solving partial differential equations.** *Engineering Analysis with Boundary Elements*, 187, 106747 (2026). https://doi.org/10.1016/j.enganabound.2026.106747

Использование: LSFVP-PINN задаёт residual в интегральной форме на малых
контрольных объёмах вокруг частиц и реконструирует потоки на гранях. Это прямой
источник для базовой дискретной физики v13. Наше отличие нужно сформулировать
явно: для конвективных потоков используется donor/upwind-поток, а не центральная
реконструкция, поскольку именно он сохраняет воспроизводимость неустойчивой
ветви в задаче сверхкритического канала.

### [3] Консервативные PINN на дискретных областях

Jagtap, A. D., Kharazmi, E., Karniadakis, G. E. **Conservative physics-informed neural networks on discrete domains for conservation laws: Applications to forward and inverse problems.** *Computer Methods in Applied Mechanics and Engineering*, 365, 113028 (2020). https://doi.org/10.1016/j.cma.2020.113028

Использование: методологическое обоснование того, что для законов сохранения
естественно обучать сеть через потоки и консервативные поддомены, а не только
через точечные производные.

### [4] FT-PINN — обязательный источник для временной архитектуры

Chen, Z., Yang, Z., Zhang, Y., Liu, C., Yang, Z., Lai, S.-K. **A novel Fourier time-sequential PINN approach for multi-frequency analysis of nonlinear aerothermoelastic problems.** *Advanced Engineering Informatics*, 104446 (2026). https://doi.org/10.1016/j.aei.2026.104446

Использование: последовательное обучение по времени, нормировка и hard
constraints как способ удерживать точность на длинных интервалах для
осциллирующей динамики. В нашей реализации заимствована именно временная
стратегия: отдельная сеть на окне и точное равенство нейронных функций на его
левой границе.

Не следует утверждать, что v13 «использует FT-PINN целиком»: в FT-PINN есть
Fourier feature mapping и преобразование интегро-дифференциальной задачи через
примитивную функцию; этих элементов в текущем LSFVP-PINN нет.

### [5] Декомпозиция пространства-времени и сшивка сетей

Jagtap, A. D., Karniadakis, G. E. **Extended physics-informed neural networks (XPINNs): A generalized space-time domain decomposition based deep learning framework for nonlinear partial differential equations.** *Communications in Computational Physics*, 28(5), 2002–2041 (2020). https://doi.org/10.4208/cicp.OA-2020-0160

Использование: общий прецедент domain decomposition для PINN. Отличие: в
XPINN интерфейсные условия обычно штрафуются в loss, тогда как в v13 значение
следующего окна конструктивно строится из точного конечного профиля предыдущего
окна; непрерывность поля в стыке является hard constraint.

### [6] Причинность при обучении PINN

Wang, S., Sankaran, S., Perdikaris, P. **Respecting causality for training physics-informed neural networks.** *Computer Methods in Applied Mechanics and Engineering*, 421, 116813 (2024). https://doi.org/10.1016/j.cma.2024.116813

Использование: ключевая мотивация, почему единая сеть на длинном отрезке времени
может прийти к физически неверной гладкой ветви. Статья предлагает causal
weights; в финальном оконном v13 они не являются основным loss-механизмом,
потому что причинность обеспечивается порядком принятия окон и заморозкой
прошлого. Работу стоит цитировать именно как обоснование проблемы и как
альтернативную стратегию.

### [7] Диагностика failure modes vanilla PINN

Krishnapriyan, A. S., Gholami, A., Zhe, S., Kirby, R. M., Mahoney, M. W.
**Characterizing possible failure modes in physics-informed neural networks.**
*Advances in Neural Information Processing Systems*, 34, 26548–26560 (2021).
https://arxiv.org/abs/2109.01050

Использование: независимая мотивация отказа от all-at-once оптимизации жёсткой
нестационарной задачи. Авторы показывают, что проблема может быть не в
выразительной способности MLP, а в ландшафте loss; среди средств обсуждают
curriculum и sequence-to-sequence постановки.

## Физическая постановка и верификация

### [8] Сверхкритический benchmark и карты устойчивости

Ambrosini, W. **Assessment of flow stability
boundaries in a heated channel with different fluids at supercritical pressure.**
*Annals of Nuclear Energy*, 38(2–3), 615–627 (2011).
https://doi.org/10.1016/j.anucene.2010.09.008

Использование: физическая мотивация DWO в обогреваемом канале при
сверхкритическом давлении, dimensionless stability maps и роль параметров
`N_SPC` и выходного сопротивления.

### [9] TEMPA-SC и используемый набор эталонов Чуркина

Churkin, A. N., Ambrosini, W. **Results of TEMPA-SC code calculations of the
IAEA benchmark exercise on defining stable water flow boundaries at
supercritical pressure in a heated pipe.** Conference contribution, 2011.

Использование: источник постановки benchmark и самих временных рядов TEMPA-SC,
положенных в восемь XLSX. В тексте работы следует дать стабильную ссылку на
пакет benchmark/материалы конференции, из которого получены файлы, и приложить
их DOI/URL при публикации, если правообладатель даст разрешение.

### [10] Независимый источник о TEMPA-SC

Baisov, A. M., Churkin, A. N., Deev, V. I., Kharitonov, V. S. **Testing the
Modified Subchannel TEMPA-SC Code in Comparison With Experiments and Other
Computer Codes.** *Journal of Nuclear Engineering and Radiation Science*, 8(4),
031401 (2022). https://doi.org/10.1115/1.4053049

Использование: описание TEMPA-SC как subchannel-кода и контекст его проверки.
Это не источник формулы PINN, а основание для выбора TEMPA-SC как референса.

### [11] Термодинамические свойства воды

Wagner, W., Kretzschmar, H.-J. **International Steam Tables: Properties of Water
and Steam Based on the Industrial Formulation IAPWS-IF97.** Springer, 2008.
https://doi.org/10.1007/978-3-540-74234-0

И также первичная спецификация: IAPWS. **Revised Release on the IAPWS Industrial
Formulation 1997 for the Thermodynamic Properties of Water and Steam.** 2007.
https://www.iapws.org/relguide/IF97-Rev.html

Использование: EOS при 25 МПа. В проекте IAPWS аппроксимирована кубическим
сплайном для дифференцируемого вычисления плотности и её производной. Сплайн —
численная реализация, а не новая физическая корреляция.

### [12] DWO и ML: важный контраст, но не методическая основа

Hurley, P., Duarte, J. P. **A recurrent neural network for modeling natural
circulation density wave instabilities.** *Nuclear Engineering and Technology*,
57(6), 103407 (2025). https://doi.org/10.1016/j.net.2024.103407

Использование: related work по нейросетям для DWO. Работа использует LSTM,
обученную на экспериментальных данных, и относится к двухфазной натуральной
циркуляции. Её полезно противопоставить нашему approach: здесь поля получаются
из физической невязки без supervised flow trajectories, а объект —
сверхкритический обогреваемый канал.

## Что ещё полезно добавить в расширенный обзор

1. Lagaris, I. E., Likas, A., Fotiadis, D. I. **Artificial neural networks for
solving ordinary and partial differential equations.** *IEEE Transactions on
Neural Networks*, 9(5), 987–1000 (1998). https://doi.org/10.1109/72.712178
— ранний источник hard-constraint trial functions.

2. Schmid, P. J., Henningson, D. S. **Stability and Transition in Shear Flows.**
Springer, 2001. https://doi.org/10.1007/978-1-4612-0005-7
— нужен, если в статью войдёт отдельная часть о линеаризации LSFVP-оператора,
growth rate и ведущей моде DWO.

3. Karniadakis, G. E., Kevrekidis, I. G., Lu, L., Perdikaris, P., Wang, S., Yang,
L. **Physics-informed machine learning.** *Nature Reviews Physics*, 3, 422–440
(2021). https://doi.org/10.1038/s42254-021-00314-5
— обзорная работа для введения; не подменяет первоисточники [1]–[7].

## Рекомендуемая логика литературного обзора

1. Сначала описать DWO и суперcritical benchmark [8]–[11].
2. Затем показать разрыв: есть нейросети для DWO, но они используют данные [12].
3. Ввести PINN [1], затем объяснить, почему для консервативной транспортной
задачи выбрана LSFVP-форма [2], [3].
4. Объяснить, почему одна глобальная сеть не сработала: [6], [7].
5. Обосновать оконную нейронную архитектуру [4], [5], точно указав, какие её
части взяты, а какие являются нашей адаптацией.

## Формулировка новизны, которую можно защищать

Не стоит писать «первая PINN для DWO» без систематического поиска. Корректнее:

> Предлагается physics-only PINN-подход к нестационарной DWO в одиночном
> обогреваемом канале при сверхкритическом давлении, сочетающий LSFVP-upwind
> residual с последовательными непрерывными нейронными окнами и hard transfer
> состояния. TEMPA-SC траектории используются только для независимой проверки,
> а не как обучающие метки.

Для параметрической версии добавляется: «сеть условна по `N_SPC`, `K_out` и
параметру рампы `Q10`; это не интерполяция восьми заранее вычисленных
траекторий». Это утверждение допустимо только после полной проверки на
удержанных режимах и до DWO.
