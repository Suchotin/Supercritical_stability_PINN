# Ссылки на литературу для методических решений гл. 2–3 (11.10.2026)

Отчёт для правки ВКР. Ничего в `parts/`, `figures/`, `scripts/`, `docs/` не менялось.

**Статусы проверки.** [П] — по полному тексту, официальной странице, Crossref или локальной копии. [В] — по
вторичному источнику (каталог, оглавление на сайте, ссылка в другой работе). [НП] — не проверено.
Страницы в цитатах даны для прослеживаемости. В тексте ВКР по решению автора от 11.10.2026 — только
[N, разд./прил./рис./табл.], без страниц и номеров формул. Фразы для ВКР написаны без точек с запятой,
«приёмки» и «в целом» (правила `plan.md`). Ключи `refs.bib`: существующие — как есть, новые — предложения
(записи — в конце файла).

## 1. Неявный метод Радо IIA и жёсткие системы

**В ВКР:** `chapter2.tex:470–482`, `chapter3.tex:231–242`. Жёсткость уже определена в п. 1.3.2
(`chapter1.tex`, «Систему называют жёсткой, если…»), повторять определение не нужно.

**Важно:** `hairer1993` в `refs.bib` — **том I** (Nonstiff Problems), для Радо не подходит. В `refs.bib` уже
добавлены `hairer1999ru` (перевод тома II), `virtanen2020`, `anderson1999lapack`. Дополнить: в `hairer1999ru` —
ISBN 5-03-003117-0 и «пер. с англ. Е. Л. Старостина и др. ; под ред. С. С. Филиппова»; в `virtanen2020` —
`number = {3}`; в `anderson1999lapack` — ISBN 978-0-89871-447-0 и DOI 10.1137/1.9780898719604. Номера разделов
ниже — по английскому изданию тома II; в переводе они, вероятно, те же, но не сверены. Если нужна ссылка с
разделом, надёжнее добавить английское издание (`hairer1996`, запись в конце файла).

- Hairer E., Wanner G. Solving Ordinary Differential Equations II. Stiff and Differential-Algebraic Problems.
  2nd rev. ed. — Berlin, Heidelberg : Springer, 1996. — XV, 614 p. — (Springer Series in Computational
  Mathematics ; vol. 14). — ISBN 978-3-540-60452-5. — DOI 10.1007/978-3-642-05221-7. [П: Crossref, страница
  Springer]. Разделы: IV.1 «Examples of Stiff Equations» (с. 2–14), IV.3 «Stability Function of Implicit
  RK-Methods» (с. 40–50), IV.5 «Construction of Implicit Runge–Kutta Methods» (с. 71–90, табл. 5.6 — Radau IIA
  порядка 5), IV.8 «Implementation of Implicit Runge–Kutta Methods» (с. 118–130, программа RADAU5).
  Фрагменты текста [П: поиск внутри книги Google Books, только фрагменты]:
  - с. 6 (разд. IV.1): «Another source of stiffness is the translation of diffusion terms by divided
    differences (method of lines, see Sect. I.1) into a large system of ODE's».
  - с. 46 (разд. IV.3, о методе Radau IIA порядка 5): «…stable, L-stable and of reasonably high order. It has
    been coded (Subroutine RADAU5 of the Appendix) and the details of this program will be discussed later
    (Sect. IV.8)».
  - с. 72 (разд. IV.5): «Radau IIA Methods. Butcher (1964) introduced Runge–Kutta methods based on the Radau and
    Lobatto quadrature formulas».
- Русский перевод: Хайрер Э., Ваннер Г. Решение обыкновенных дифференциальных уравнений. Жёсткие и
  дифференциально-алгебраические задачи / пер. с англ. Е. Л. Старостина и др. ; под ред. С. С. Филиппова. —
  М. : Мир, 1999. — 685 с. — ISBN 5-03-003117-0. [В: каталог ОмГУ, ру-Википедия; нумерация разделов
  перевода не сверена]. Том I в переводе — М. : Мир, 1990. — 512 с. — ISBN 5-03-001179-X [П: каталог РГБ].
- Документация SciPy, `scipy.integrate.solve_ivp` [П: docs.scipy.org, версии 1.15.3 и текущая; локально
  scipy 1.17.1]: «'Radau': Implicit Runge-Kutta method of the Radau IIA family of order 5 [4]. The error is
  controlled with a third-order accurate embedded formula. A cubic polynomial which satisfies the collocation
  conditions is used for the dense output» ([4] — Hairer, Wanner, Sec. IV.8). «Explicit Runge-Kutta methods
  ('RK23', 'RK45', 'DOP853') should be used for non-stiff problems and implicit methods ('Radau', 'BDF') for
  stiff problems». Допуск: «The solver keeps the local error estimates less than atol + rtol * abs(y)».
- Virtanen P. [и др.] SciPy 1.0: fundamental algorithms for scientific computing in Python // Nature Methods. —
  2020. — Vol. 17, No. 3. — P. 261–272. — DOI 10.1038/s41592-019-0686-2. [П: Crossref, 112 авторов].
- Отраслевой контекст (ключи уже есть): `ambrosini2011`, разд. 3.1, с. 618 — «discretised in space and time by
  a classical semi-implicit numerical scheme» [П, S08]. `baisov2022`, разд. 4.2 (о ТЕМПА-СК): «Метод FLIC
  относится к полунеявным методам и имеет ограничение по максимальному шагу интегрирования по времени, которое
  записывается как ограничение на число Куранта» [П, EX01]. `raissi2019`, разд. 3.2, с. 692: «implicit
  Gauss–Legendre is the only family of time-stepping schemes that remain A-stable regardless of their order,
  thus making them ideal for stiff problems» [П, S01].
- **Не найдено за отведённое время:** русскоязычная публикация о применении Радо IIA в отраслевых кодах
  (КОРСАР и др.).

**Фразы для ВКР:**
1. «Систему (2.x) интегрируют по времени неявным методом Рунге–Кутты Радо IIA пятого порядка
   [hairer1999ru] в реализации библиотеки SciPy [virtanen2020]. Неявные методы применяют к системам
   обыкновенных дифференциальных уравнений, полученным разбиением уравнений в частных производных по
   пространству (метод прямых), так как такие системы, как правило, жёсткие [hairer1999ru].»
   (С разделами: [hairer1996, разд. IV.5, IV.8] и [hairer1996, разд. IV.1].)
2. «Метод Радо IIA L-устойчив [hairer1999ru] и сильно гасит составляющие решения, которые изменяются за
   время, меньшее шага. Поэтому шаг ограничен 0,05 с, и даже на наименьший период колебаний 1,6 с приходится
   не менее 32 шагов.» (С разделом: [hairer1996, разд. IV.3].)

## 2. LAPACK и QR-алгоритм

**В ВКР:** `chapter2.tex:527–530`. В коде: `stability_eigs.py` — `np.linalg.eigvals(J)`, `dense_scan.py` —
`scipy.linalg.eig`. Обе функции вызывают процедуру LAPACK `?geev` [П: документация NumPy «This is implemented
using the _geev LAPACK routines which compute the eigenvalues and eigenvectors of general square arrays»;
исходный код SciPy `_decomp.py`, `_linalg_eig.hh` — вызов `geev`].

- Anderson E., Bai Z., Bischof C., Blackford L. S., Demmel J., Dongarra J., Du Croz J., Greenbaum A.,
  Hammarling S., McKenney A., Sorensen D. LAPACK Users' Guide. 3rd ed. — Philadelphia : SIAM, 1999. —
  ISBN 978-0-89871-447-0. — DOI 10.1137/1.9780898719604. [П: Crossref; онлайн-версия
  <https://www.netlib.org/lapack/lug/>]. Цитаты:
  - разд. 2.3.4.2 «Nonsymmetric Eigenproblems (NEP)» (`lug/node31.html`): «xGEEV: a simple driver that
    computes all the eigenvalues of A, and (optionally) the right or left eigenvectors (or both)».
  - разд. 2.4.5.1 (`lug/node50.html`): «1. A general matrix A is reduced to upper Hessenberg form H… The
    reduction is performed by subroutine xGEHRD… 2. The upper Hessenberg matrix H is reduced to Schur form T…
    The eigenvalues are obtained from the diagonal of T. All this is done by subroutine xHSEQR».
  - В исходном тексте `dgeev.f` [П]: «Balance the matrix» → «Reduce to upper Hessenberg form» → «Perform QR
    iteration»; `dhseqr.f` — многосдвиговый QR-алгоритм (Braman, Byers, Mathias, SIAM J. Matrix Anal. Appl.,
    2002, 23(4):929–973).
- Первоисточники QR-алгоритма:
  - Francis J. G. F. The QR transformation: a unitary analogue to the LR transformation. Part 1 // The Computer
    Journal. — 1961. — Vol. 4, No. 3. — P. 265–271. — DOI 10.1093/comjnl/4.3.265. Part 2 // 1962. — Vol. 4,
    No. 4. — P. 332–345. — DOI 10.1093/comjnl/4.4.332. [П: Crossref].
  - Кублановская В. Н. О некоторых алгорифмах для решения полной проблемы собственных значений // Журнал
    вычислительной математики и математической физики. — 1961. — Т. 1, № 4. — С. 555–570. [П: mathnet.ru,
    PDF]. С. 555: «Все описываемые алгорифмы являются итерационными… Они позволяют единым процессом определять
    как собственные значения, так и собственные векторы».
  - Golub G. H., van der Vorst H. A. Eigenvalue computation in the 20th century // J. Comput. Appl. Math. —
    2000. — Vol. 123, No. 1–2. — P. 35–65. — DOI 10.1016/S0377-0427(00)00413-1. [П], с. 47: «The use of the QR…
    algorithm began with the work of Francis… Kublanovskaja, in 1961, also independently discovered the same
    process».
- Русские учебники [В: оглавления]: Уилкинсон Дж. Х. Алгебраическая проблема собственных значений. — М. :
  Наука, 1970. — 564 с., гл. 8 «LR- и QR-алгорифмы». Голуб Дж., Ван Лоун Ч. Матричные вычисления / под ред.
  В. В. Воеводина. — М. : Мир, 1999. — ISBN 5-03-002406-9, разд. 7.5 «Практический QR-алгоритм».

**Фразы для ВКР:**
1. «Собственные значения матрицы A вычисляются процедурой ?GEEV библиотеки LAPACK [anderson1999lapack,
   разд. 2.3.4, 2.4.5]. Матрица ортогональными преобразованиями приводится к форме Хессенберга, а затем QR-алгоритмом
   [francis1961, kublanovskaya1961] — к форме Шура, на диагонали которой стоят вещественные собственные
   значения и блоки 2×2 для пар комплексно сопряжённых значений.»
2. «Так же, по собственным значениям матрицы линеаризованной дискретной системы, определял границу
   устойчивости У. Амброзини [ambrosini2011, разд. 3].» (`ambrosini2011`, с. 618: «evaluation of the
   eigenvalues of a matrix representing at each steady-state condition the linearised dynamics of the system»).

## 3. Нормировка входов и выходов сети к порядку единицы

**В ВКР:** `chapter2.tex:613–650, 690–704` (ζ, ρ*/2, χ/2, 2s−1, масштаб κ_k).

- LeCun Y., Bottou L., Orr G. B., Müller K.-R. Efficient BackProp // Neural Networks: Tricks of the Trade /
  ed. G. B. Orr, K.-R. Müller. — Berlin, Heidelberg : Springer, 1998. — P. 9–50. — (Lecture Notes in Computer
  Science ; vol. 1524). — DOI 10.1007/3-540-49430-8_2. [П: Crossref; текст
  <http://yann.lecun.com/exdb/publis/pdf/lecun-98b.pdf>]. Разд. 4.3 «Normalizing the Inputs»: «Convergence is
  usually faster if the average of each input variable over the training set is close to zero», «Scale input
  variables so that their covariances are about the same». Там же о сигмоидах: при больших входах они
  «saturate resulting in small gradients that make learning slow». (2-е изд.: LNCS 7700, 2012, P. 9–48,
  DOI 10.1007/978-3-642-35289-8_3.)
- Wang S., Sankaran S., Wang H., Perdikaris P. An Expert's Guide to Training Physics-informed Neural Networks
  : препринт arXiv:2308.08468v1. — 2023. [П: arXiv; журнальная публикация не проверена]. Разд. 3
  «Non-dimensionalization»: «scaling the variables in the problem so that they become dimensionless and of
  order one. From our experience, non-dimensionalization plays a crucial role in building physics-informed
  models…»; «input variables should be in a moderate range, such as having a zero mean and unit variance… we
  propose using non-dimensionalization to scale the input and output variables so that they are of order
  one»; «If input and output variables have different scales, some can dominate over others, leading to
  unbalanced contributions in the model training».
- `chen2026` (FT-PINN), разд. 3.2, с. 5 [П, S04]: «the proposed FT-PINN method incorporates two key techniques,
  i.e., normalization and hard constraints»; «using τ̂ instead of τ as the input can avoid the training
  difficulty induced by the increase of τ».
- Русскоязычный учебник (Хайкин С. Нейронные сети: полный курс. — М. : Вильямс, 2006) — нужный раздел не
  проверен [НП].

**Фразы для ВКР:**
1. «Входы и выход сети приведены к величинам порядка единицы. Градиентные методы обучения сходятся быстрее,
   если входы центрированы и имеют близкие масштабы [lecun1998, разд. 4.3], а для PINN обезразмеривание,
   при котором входы и выходы имеют порядок единицы, считают одним из необходимых условий успешного обучения
   [wang2023expert, разд. 3]. Нормированное время на отрезке применено и в FT-PINN [chen2026, разд. 3.2].»
2. «При входах, много больших единицы, функции tanh насыщаются, градиенты становятся малыми и обучение
   замедляется [lecun1998].»

## 4. Разделённая сеть: сумма r произведений, r = 8

**В ВКР:** `chapter2.tex:678–690, 742–746`; гипотеза 3 в п. 1.7.1.

- Cho J., Nam S., Yang H., Yun S.-B., Hong Y., Park E. Separable Physics-Informed Neural Networks // Advances
  in Neural Information Processing Systems 36 (NeurIPS 2023). — 2023. — P. 23761–23788. —
  DOI 10.52202/075280-1032. [П: Crossref, proceedings.neurips.cc; текст — локальная копия arXiv:2306.15969v4,
  `work/downloads-not-in-library/`]. Цитаты:
  - разд. 4.2, формула (5): û(x₁,…,x_d) = Σ_{j=1}^{r} Π_{i=1}^{d} f_j^{(θ_i)}(x_i); «We used ‘tanh’ activation
    function throughout the paper».
  - разд. 4.2: «SPINN’s solution approximation can be viewed as a low-rank tensor decomposition where the
    feature size r is the rank of the reconstructed tensor… SPINN corresponds to CP-decomposition, which
    approximates a tensor by finite summation of rank-1 tensors».
  - разд. 4.4, теорема 1: для u ∈ L²(X×Y) и любого ε > 0 «we can find a sufficiently large r > 0 and neural
    networks f_j and g_j such that ‖u − Σ_{j=1}^{r} f_j g_j‖ < ε».
  - разд. 5 (уравнения Навье–Стокса, рис. 7): «the performance almost converges at the rank of 128»; прил. D:
    r = 32 в трёхмерных задачах, r = 128 для Навье–Стокса.
  - разд. 6: «SPINN tends to be better trained when the solutions align with the variable separation form».
- `shukla2024` (NeuroSEM), прил. C, табл. C.7–C.8 [П, S17]: относительная погрешность разделённой сети 5,82 %
  против 0,19 % у обычной (Ra = 10⁴) и 2,23 % против 0,52 % (Ra = 10⁵) — подтверждает оговорку в гипотезе 3.
- Ohlberger M., Rave S. Reduced basis methods: success, limitations and future challenges // Proceedings of
  the Conference Algoritmy 2016. — 2016. — P. 1–12. [П: PDF]. Разд. 5: «many relevant problems, in particular
  advection dominated problems, suffer from a very slow decay of the N-widths»; «If we choose a method of lines
  approach, even a single solution trajectory of (6) cannot be well-approximated using linear spaces». Это
  довод, почему одного произведения мало для переноса волны энтальпии и почему окна короткие.
- Близкая архитектура с той же структурой «сумма произведений»: Lu L., Jin P., Pang G., Zhang Z., Karniadakis
  G. E. Learning nonlinear operators via DeepONet… // Nature Machine Intelligence. — 2021. — Vol. 3, No. 3. —
  P. 218–229. — DOI 10.1038/s42256-021-00302-5 [П: Crossref]. В препринте arXiv:1910.03193v3, разд. 2, с. 4
  [П: локальная копия]: «G(u)(y) ≈ Σ_{k=1}^{p} b_k t_k + b₀. In practice, p is at least of the order of 10».
- **Общей рекомендации по выбору r нет** (SPINN подбирает r = 32–128 под задачу, DeepONet — «не менее порядка
  десяти»). r = 8 — результат пробных расчётов, так и писать.

**Фразы для ВКР:**
1. «Сумма r произведений функций координаты и функций времени — низкоранговое (каноническое) разложение,
   применяемое в разделённых PINN [cho2023, разд. 4.2]. С ростом r такая сумма приближает решение с любой
   точностью [cho2023, разд. 4.4], а одно произведение (r = 1, как в FT-PINN [chen2026]) описывает лишь
   изменение амплитуды неизменного по длине профиля. Перенос возмущения по каналу плохо приближается суммой
   малого числа заданных профилей [ohlberger2016, разд. 5], поэтому взято r > 1, а окна по времени короткие.»
2. «Общей рекомендации по выбору r в литературе нет, в разделённых PINN его подбирают для задачи
   [cho2023, разд. 5]. Значение r = 8 выбрано по пробным расчётам.»

## 5. Преобразование координаты ζ со сгущением у входа

**В ВКР:** `chapter2.tex:693–704`. ζ = 2 ln(1+64z*)/ln 65 − 1, обратное z* = (65^{(ζ+1)/2} − 1)/64.

- Роуч П. Вычислительная гидродинамика / пер. с англ. В. А. Гущина, В. Я. Митницкого ; под ред.
  П. И. Чушкина. — М. : Мир, 1980. — 616 с. [В: выходные данные по ссылкам в литературе; текст разд. 6.2 [П] по
  скану <https://www.geokniga.org/books/7385>]. Разд. 6.2 «Преобразования координат»:
  - с. 432: «Преобразование координат может проводиться как для совмещения координатных линий с физическими
    границами, так и для увеличения разрешения в отдельных областях течения».
  - с. 433: «Чаще, однако, увеличения разрешения можно добиться при помощи какого-либо растяжения координат…
    Одним из наиболее распространенных преобразований такого рода является экспоненциальное растяжение. Бао и
    Догерти [1969] преобразовывали декартовы координаты (x, y) в координаты (X, Y) при помощи соотношений
    x = X, (6.9а) y = b(e^{aY} − 1), (6.9б) где a и b — произвольные постоянные, служащие для выбора величины
    растяжения». **Наше преобразование — ровно (6.9б):** z* = b(e^{aY} − 1) при Y = ζ + 1, a = ln 65/2,
    b = 1/64.
  - с. 434: «Цель подобных преобразований растяжения… — добиться увеличения разрешения в определенной
    области».
- Vinokur M. On one-dimensional stretching functions for finite-difference calculations // Journal of
  Computational Physics. — 1983. — Vol. 50, No. 2. — P. 215–234. — DOI 10.1016/0021-9991(83)90065-7.
  [П: Crossref; текст не просмотрен].
- Бахвалов Н. С. К оптимизации методов решения краевых задач при наличии пограничного слоя // Журнал
  вычислительной математики и математической физики. — 1969. — Т. 9, № 4. — С. 841–859. [П: mathnet.ru,
  метаданные] — классика сеток со сгущением у границы (по желанию).
- Числа для пояснения [расчёт по формуле]: dζ/dz* = 128/((1+64z*) ln 65) — у входа 30,7, у выхода 0,47
  (в 65 раз меньше). Половина диапазона ζ отвечает z* ≤ 0,110, четверть — z* ≤ 0,029. Первый контрольный объём
  (0,8 % длины) занимает 9,7 % диапазона ζ. Центры tanh первого слоя расставлены равномерно по ζ ∈ [−0,95; 0,95]
  (`work/chapter2/implementation-facts-v5.md`, DFI:40–50), т. е. по z* они сгущены у входа.

**Фразы для ВКР:**
1. «Координата подаётся на вход сети после экспоненциального растяжения z* = (65^{(ζ+1)/2} − 1)/64, которое
   обычно применяют для сгущения расчётных сеток у границы [rouch1980, разд. 6.2], [vinokur1983]. Равномерному
   изменению ζ отвечают шаги по z*, растущие от входа к выходу в 65 раз, и половина отрезка изменения ζ
   приходится на первые 11 % длины канала.»
2. «Поэтому функции tanh подсети координаты, равномерно расставленные по ζ, чаще расположены у входа, где по
   массовой скорости на входе определяется расход через весь канал.»

## 6. Метод manufactured solutions: русские названия

**В ВКР:** п. 1.6 «Способы оценки погрешности» (`chapter1.tex`, строки меняются при правке) и
`chapter3.tex:164–180` — «метод специально подготовленных решений» (`bogdan2016`, `salari2000`).

- Богдан С. Н. и др., `bogdan2016`, с. 72 [П: `work/chapter3_rb/sources/reg_raw/sbornik_25let.txt`, PDF с. 73 =
  печ. 72]: «результаты тестов, включая аналитические, для проверки выбранных численных методов решения (в эту
  же категорию попадают результаты верификации ПС, полученные с использованием так называемого метода
  специально подготовленных решений – Method of Manufactured Solutions, подробнее см., например, [10])»,
  [10] = SAND2000-1444 (`salari2000`). Единственное найденное употребление в публикациях атомной отрасли.
- Другие русские варианты (во всех случаях — переводы одного английского термина) [П по PDF, фрагменты]:
  - «метод изготовленных решений» — Жмакин А. И. Моделирование роста монокристаллов: тепломассообмен :
    препринт arXiv:1511.07161. — 2015. — с. 52 («аналитические решения, включая полученные так называемым
    методом изготовленных решений»). Также Дуркин А. А., Ермоленко А. В., Шадрин Л. С. // Математическая физика
    и компьютерное моделирование. — 2026. — Т. 29, № 2. — С. 5–19. — DOI 10.15688/mpcm.jvolsu.2026.2.1
    («методом изготовленных решений (МИР)»).
  - «метод построенных решений» — Кулагин В. В. Моделирование процессов захвата и десорбции дейтерия в
    вольфраме при импульсном плазменном и лазерном воздействии : дис. … канд. физ.-мат. наук : 1.3.9. — М. :
    НИЯУ МИФИ, 2026, с. 59 («с помощью метода построенных решений (англ. method of manufactured solutions,
    MMS)»).
  - «метод искусственных решений» — Ермаков М. К., Крюков И. А. (ИПМех РАН) // Физико-химическая кинетика в
    газовой динамике. — 2021. — Т. 22, вып. 4, с. 2 («методом искусственных (manufactured) решений»).
- В ГОСТ Р серий 57188 и 57700 термина нет (`agent_metrology.md`, п. 5.7). Определение у Роуча:
  `roache2009`, разд. 3.4, с. 73 — «The Method of Manufactured Solutions (MMS) is a general procedure for
  generating an analytical solution for code accuracy Verification».
- **Рекомендация:** оставить «метод специально подготовленных решений» (термин НТЦ ЯРБ), при первом упоминании
  дать английское название.

**Фраза для ВКР:** «Корректность программы проверена методом специально подготовленных решений (Method of
Manufactured Solutions), так он назван в публикации НТЦ ЯРБ [bogdan2016]. Метод и порядок его применения
описаны П. Роучем [roache2009, разд. 3.4] и К. Салари и П. Кнаппом [salari2000].»

## 7. GCI и коэффициент надёжности F_s: РБ-166-20 → ASME V&V 20 → Роуч

**В ВКР:** `chapter3.tex:284–323`.

- **РБ-166-20 на Роуча не ссылается** (0 совпадений «Roache/Роуч/Celik» в `rb166.txt`, `rb166.html`), списка
  литературы в нём нет. Единственный названный источник методики — прил. 4, разд. 1 (`rb166.txt:525–526`):
  «Предлагаемый подход основывается на методике, описанной в стандарте ASME V&V20-2009». Далее
  (`rb166.txt:633–691`): «Оценка неопределенности [u_num] основана на экстраполяции Ричардсона… Далее
  рассчитывается коэффициент сходимости по сетке GCI по следующей формуле: (11) где: [F_s] – коэффициент
  надежности, рекомендуемое значение которого составляет 1,25 для анализа с использованием трех и более
  сеток…» и «(12) где k – коэффициент охвата, рекомендуемое значение которого составляет 1,15 для анализа с
  использованием трех и более сеток». [П]
- ASME V&V 20-2009. Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer.
  — New York : ASME, 2009. — ISBN 978-0-7918-3209-7. [В: каталоги ANSI/DIN; текст стандарта платный, НП].
  Связь V&V 20 с GCI подтверждают вторичные источники [П]: Coleman H. W. An Overview of ASME V&V 20 (Lisbon
  Workshop, 2008), слайд 16 — «Solution verification: estimates the numerical accuracy of a particular
  calculation, i.e., unum. (RE, GCI, ….)»; Yeo D. NISTIR 8298. — NIST, 2020. — DOI 10.6028/NIST.IR.8298, с. 17 —
  «Roache’s Grid Convergence Index (GCI)… For the detail of the GCI method, see the ASME Standard (2009)».
- Первоисточник — Роуч [П: `metrology_raw/roache_fvv_2009.pdf`, печ. = PDF − 1]:
  - `roache2009`, разд. 5.1, с. 107: «In (Roache, 1994) I proposed the use of a Grid Convergence Index (GCI)…
    The (slightly modified) method has been approved for all papers submitted to the ASME Journal of Fluids
    Engineering (Celik et al, 2008)».
  - разд. 5.6, с. 114: «Thus Fs may be interpreted as a “factor of safety” over the Richardson Error
    Estimator E1».
  - разд. 5.9.2, с. 121: «(a) Use Fs = 1.25 for convergence studies with a minimum of three grids… and (b) use
    Fs = 3 for two-grid convergence studies».
  - разд. 11.9.2, с. 359–360: для F_s = 3 «unum ~ … = GCI / 2», для F_s = 1,25 «Another estimate was obtained by
    Hills (2008) (see also V&V20, Section 2) by analyzing a shifted Gaussian, giving a multiplier ks = 1.15» —
    происхождение k = 1,15 в РБ-166-20.
  - Первая публикация: Roache P. J. Perspective: a method for uniform reporting of grid refinement studies //
    Journal of Fluids Engineering. — 1994. — Vol. 116, No. 3. — P. 405–413. — DOI 10.1115/1.2910291 [П: Crossref].
- `roache1998` не просматривался [НП] — книга 2009 г. является его вторым изданием, достаточно `roache2009`.
  Ссылку «[формула (5.7.3a)]» по правилу 11.10 заменить на [roache2009, разд. 5.7].

**Как оформить каскад.** ГОСТ 7.32-2017 формы «цит. по» не задаёт, поэтому происхождение пишется словами, а
ссылки ставятся на проверенные звенья: РБ-166-20 (что и с какими значениями рекомендовано) и Роуч (кто
предложил). ASME V&V 20-2009 называть по тексту РБ-166-20, без отдельной записи (текст стандарта не
просмотрен).

**Фразы для ВКР:**
1. «Неопределённость, обусловленная разбиением на контрольные объёмы, оценивается по коэффициенту сходимости
   по сетке GCI, который РБ-166-20 рекомендует в составе подхода стандарта ASME V&V 20-2009 [rb166, прил. 4].
   Сам коэффициент предложен П. Роучем как оценка погрешности дискретизации по экстраполяции Ричардсона,
   умноженная на коэффициент надёжности F_s [roache2009, разд. 5.6].»
2. «Значения F_s = 1,25 и k_охв = 1,15 приняты по РБ-166-20 для анализа на трёх и более сетках
   [rb166, прил. 4]. По Роучу значение 1,25 допустимо, если наблюдаемый порядок подтверждён расчётами не менее
   чем на трёх сетках, иначе следует брать F_s = 3 [roache2009, разд. 5.9.2].»

## 8. Квадратура Гаусса–Лежандра: узлы по времени

**В ВКР:** `chapter2.tex:807–808`. В коде (`executed_runner.py:406–407`) берутся **только узлы**
`np.polynomial.legendre.leggauss(30)[0]`, перенесённые на [0, 1]. Квадратурные веса не используются,
функционал — простое среднее квадратов невязок по 63 моментам.

- Бахвалов Н. С., Жидков Н. П., Кобельков Г. М. Численные методы. — 12-е изд. — М. : Лаборатория знаний,
  2024. — 639 с. — ISBN 978-5-93208-875-3. [В: оглавление на znanium.ru]. Гл. 3 «Численное интегрирование»,
  § 5 «Квадратурные формулы Гаусса» (с. 106 по оглавлению). Русские термины: «квадратурная формула Гаусса»,
  «узлы — корни многочлена Лежандра».
- Документация NumPy, `numpy.polynomial.legendre.leggauss` [П: строка документации, numpy 2.4.4]: «Computes the
  sample points and weights for Gauss-Legendre quadrature. These sample points and weights will correctly
  integrate polynomials of degree 2*deg − 1 or less over the interval [−1, 1]»; «x_k is the k'th root of L_n».
- Узлы Гаусса–Лежандра на отрезке времени — те же, что в неявных методах Рунге–Кутты Гаусса–Лежандра,
  использованных в PINN М. Раисси и соавторами (`raissi2019`, разд. 3.2) [П].
- Числа для пояснения [расчёт]: первый узел s = 0,0016, расстояние между узлами у концов 0,0066, в середине
  0,051 (в 7,8 раза больше). В первой и последней десятых долях окна по 6 узлов из 30, в средней — 2.

**Фраза для ВКР:** «По времени невязки вычисляются в 30 узлах квадратурной формулы Гаусса — корнях многочлена
Лежандра 30-й степени, перенесённых на отрезок окна [bakhvalov2024, гл. 3, § 5], и в 33 равноотстоящих
моментах, включая концы окна. Узлы Гаусса сгущаются к концам окна, где решение передаётся следующему окну, а
равноотстоящие моменты равномерно покрывают всё окно.»

## 9. «Двойная точность»

**В ВКР:** `chapter2.tex:918`. Расчёты — FP64, TF32 выключен (`work/chapter2/implementation-facts-v5.md`,
строка о GPU H100).

- IEEE Std 754-2019 (Revision of IEEE 754-2008). IEEE Standard for Floating-Point Arithmetic. — New York :
  IEEE, 2019. — ISBN 978-1-5044-5924-2. — DOI 10.1109/IEEESTD.2019.8766229. [П: Crossref; число страниц не
  проверено]. Идентичный международный стандарт — ISO/IEC 60559:2020 [В: iso.org].
- Российского ГОСТ, принимающего IEEE 754 / ISO/IEC 60559, не найдено [В]. Употребление в действующем ГОСТ Р:
  ГОСТ Р МЭК 61131-3—2016 «Контроллеры программируемые. Часть 3. Языки программирования» (IEC 61131-3:2013,
  IDT), разд. 6.4.2, табл. 10, примечание [П: PDF]: «Значение переменных данного типа данных определяется в
  МЭК 60559 для основного формата с плавающей точкой двойной точности».
- Goldberg D. What every computer scientist should know about floating-point arithmetic // ACM Computing
  Surveys. — 1991. — Vol. 23, No. 1. — P. 5–48. — DOI 10.1145/103162.103163. [П: Crossref, копия на
  docs.oracle.com]: «IEEE 754 is a binary standard that requires β = 2, p = 24 for single precision and p = 53
  for double precision». Отсюда единица округления 2⁻⁵³ ≈ 1,1·10⁻¹⁶ (`np.finfo(np.float64).eps` = 2,2·10⁻¹⁶).

**Фраза для ВКР:** «Вычисления выполняются в арифметике с плавающей точкой двойной точности — в формате
binary64 стандарта IEEE 754-2019 [ieee754] с 53 двоичными разрядами мантиссы [goldberg1991], т. е. с
относительной погрешностью округления 2⁻⁵³ ≈ 1,1·10⁻¹⁶.» (Термин «формат с плавающей точкой двойной
точности» — как в ГОСТ Р МЭК 61131-3—2016.)

## 10. Левенберг–Марквардт / Гаусс–Ньютон с доверительной областью

**В ВКР:** `chapter2.tex:870–876`, п. 1.3.2. Реализация (`implementation-facts-v5.md`, п. 9): точный якобиан,
усечённое SVD, шаг δ = −V·Σ/(Σ²+λ)·Uᵀr с λ, при котором ‖δ‖ равно радиусу, проверка отношения фактического и
прогнозного уменьшения (≥ 0,05), радиус ×2 или ×½. Это LM в форме Море (доверительная область).

- `levenberg1944` и `marquardt1963` — сверены по Crossref, совпадают с `refs.bib` (Q. Appl. Math. 2(2):164–168,
  DOI 10.1090/qam/10666; J. SIAM 11(2):431–441, DOI 10.1137/0111030) [П].
- Moré J. J. The Levenberg–Marquardt algorithm: implementation and theory // Numerical Analysis : Proceedings
  of the Biennial Conference held at Dundee, June 28 – July 1, 1977 / ed. G. A. Watson. — Berlin, Heidelberg :
  Springer, 1978. — P. 105–116. — (Lecture Notes in Mathematics ; vol. 630). — DOI 10.1007/BFb0067700.
  [П: Crossref; текст не просмотрен].
- Nocedal J., Wright S. J. Numerical Optimization. — 2nd ed. — New York : Springer, 2006. — ISBN
  978-0-387-30303-1. — DOI 10.1007/978-0-387-40065-5. [П: Crossref; текст по PDF-копии]. Гл. 10, разд. 10.3,
  с. 258: «The Levenberg–Marquardt method can be obtained by using the same Hessian approximation, but replacing
  the line search with a trust-region strategy. The use of a trust region avoids one of the weaknesses of
  Gauss–Newton, namely, its behavior when the Jacobian J(x) is rank-deficient, or nearly so».
- Hagan M. T., Menhaj M. B. Training feedforward networks with the Marquardt algorithm // IEEE Transactions on
  Neural Networks. — 1994. — Vol. 5, No. 6. — P. 989–993. — DOI 10.1109/72.329697. [П: Crossref] — классика
  применения LM к обучению нейронных сетей.
- Статьи 2023–2025 о LM / Гауссе–Ньютоне именно для PINN (Bonfanti и др., NeurIPS 2024; Müller, Zeinhofer,
  ICML 2023; Jnini и др., 2024) — **не проверены** за отведённое время [НП]. Без проверки в ВКР не включать.

**Фраза для ВКР:** «Функционал обучения минимизируется методом Левенберга–Марквардта [levenberg1944,
marquardt1963] в форме метода Гаусса–Ньютона с доверительной областью [more1978], [nocedal2006, разд. 10.3].
Доверительная область, в отличие от метода Гаусса–Ньютона с линейным поиском, сохраняет шаг конечным, когда
матрица производных невязок по параметрам вырождена или близка к вырожденной [nocedal2006, разд. 10.3], а к
обучению нейронных сетей метод применяется с 1990-х годов [hagan1994].»

## Предлагаемые записи refs.bib (только проверенные данные)

`virtanen2020`, `anderson1999lapack`, `hairer1999ru` уже есть в `refs.bib` (дополнения — в п. 1). Ниже — новые записи.

```bibtex
@book{hairer1996,
  author = {Hairer, Ernst and Wanner, Gerhard},
  title = {Solving Ordinary Differential Equations {II}},
  subtitle = {Stiff and Differential-Algebraic Problems},
  edition = {2},
  series = {Springer Series in Computational Mathematics},
  number = {14},
  location = {Berlin, Heidelberg},
  publisher = {Springer},
  year = {1996},
  pagetotal = {614},
  isbn = {978-3-540-60452-5},
  doi = {10.1007/978-3-642-05221-7},
  langid = {english}
}

@article{francis1961,
  author = {Francis, J. G. F.},
  title = {The {QR} transformation: a unitary analogue to the {LR} transformation. {Part} 1},
  journaltitle = {The Computer Journal},
  year = {1961},
  volume = {4},
  number = {3},
  pages = {265--271},
  doi = {10.1093/comjnl/4.3.265},
  langid = {english}
}

@article{kublanovskaya1961,
  author = {Кублановская, В. Н.},
  title = {О некоторых алгорифмах для решения полной проблемы собственных значений},
  journaltitle = {Журнал вычислительной математики и математической физики},
  year = {1961},
  volume = {1},
  number = {4},
  pages = {555--570},
  langid = {russian}
}

@incollection{lecun1998,
  author = {LeCun, Yann and Bottou, L{\'e}on and Orr, Genevieve B. and M{\"u}ller, Klaus-Robert},
  title = {Efficient {BackProp}},
  booktitle = {Neural Networks: Tricks of the Trade},
  editor = {Orr, Genevieve B. and M{\"u}ller, Klaus-Robert},
  series = {Lecture Notes in Computer Science},
  number = {1524},
  location = {Berlin, Heidelberg},
  publisher = {Springer},
  year = {1998},
  pages = {9--50},
  doi = {10.1007/3-540-49430-8_2},
  langid = {english}
}

@online{wang2023expert,
  author = {Wang, Sifan and Sankaran, Shyam and Wang, Hanwen and Perdikaris, Paris},
  title = {An Expert's Guide to Training Physics-informed Neural Networks},
  year = {2023},
  eprint = {2308.08468v1},
  eprinttype = {arxiv},
  url = {https://arxiv.org/abs/2308.08468v1},
  note = {Препринт arXiv:2308.08468v1},
  langid = {english}
}

@inproceedings{cho2023,
  author = {Cho, Junwoo and Nam, Seungtae and Yang, Hyunmo and Yun, Seok-Bae and Hong, Youngjoon and Park, Eunbyung},
  title = {Separable Physics-Informed Neural Networks},
  booktitle = {Advances in Neural Information Processing Systems 36 ({NeurIPS} 2023)},
  year = {2023},
  pages = {23761--23788},
  doi = {10.52202/075280-1032},
  langid = {english}
}

@inproceedings{ohlberger2016,
  author = {Ohlberger, Mario and Rave, Stephan},
  title = {Reduced basis methods: success, limitations and future challenges},
  booktitle = {Proceedings of the Conference Algoritmy 2016},
  year = {2016},
  pages = {1--12},
  url = {https://www.iam.fmph.uniba.sk/amuc/ojs/index.php/algoritmy/article/view/389},
  langid = {english}
}

@book{rouch1980,
  author = {Роуч, П.},
  title = {Вычислительная гидродинамика},
  translator = {Гущин, В. А. and Митницкий, В. Я.},
  editor = {Чушкин, П. И.},
  location = {Москва},
  publisher = {Мир},
  year = {1980},
  pagetotal = {616},
  langid = {russian}
}

@article{vinokur1983,
  author = {Vinokur, Marcel},
  title = {On one-dimensional stretching functions for finite-difference calculations},
  journaltitle = {Journal of Computational Physics},
  year = {1983},
  volume = {50},
  number = {2},
  pages = {215--234},
  doi = {10.1016/0021-9991(83)90065-7},
  langid = {english}
}

@book{bakhvalov2024,
  author = {Бахвалов, Н. С. and Жидков, Н. П. and Кобельков, Г. М.},
  title = {Численные методы},
  edition = {12-е изд.},
  location = {Москва},
  publisher = {Лаборатория знаний},
  year = {2024},
  pagetotal = {639},
  isbn = {978-5-93208-875-3},
  langid = {russian}
}

@report{ieee754,
  title = {{IEEE} Standard for Floating-Point Arithmetic},
  type = {IEEE Std},
  number = {754-2019 (Revision of IEEE 754-2008)},
  institution = {IEEE},
  location = {New York},
  year = {2019},
  isbn = {978-1-5044-5924-2},
  doi = {10.1109/IEEESTD.2019.8766229},
  langid = {english}
}

@article{goldberg1991,
  author = {Goldberg, David},
  title = {What every computer scientist should know about floating-point arithmetic},
  journaltitle = {ACM Computing Surveys},
  year = {1991},
  volume = {23},
  number = {1},
  pages = {5--48},
  doi = {10.1145/103162.103163},
  langid = {english}
}

@incollection{more1978,
  author = {Mor{\'e}, Jorge J.},
  title = {The {Levenberg}--{Marquardt} algorithm: implementation and theory},
  booktitle = {Numerical Analysis},
  booksubtitle = {Proceedings of the Biennial Conference held at Dundee, June 28 -- July 1, 1977},
  editor = {Watson, G. A.},
  series = {Lecture Notes in Mathematics},
  number = {630},
  location = {Berlin, Heidelberg},
  publisher = {Springer},
  year = {1978},
  pages = {105--116},
  doi = {10.1007/BFb0067700},
  langid = {english}
}

@book{nocedal2006,
  author = {Nocedal, Jorge and Wright, Stephen J.},
  title = {Numerical Optimization},
  edition = {2},
  location = {New York},
  publisher = {Springer},
  year = {2006},
  isbn = {978-0-387-30303-1},
  doi = {10.1007/978-0-387-40065-5},
  langid = {english}
}

@article{hagan1994,
  author = {Hagan, M. T. and Menhaj, M. B.},
  title = {Training feedforward networks with the {Marquardt} algorithm},
  journaltitle = {IEEE Transactions on Neural Networks},
  year = {1994},
  volume = {5},
  number = {6},
  pages = {989--993},
  doi = {10.1109/72.329697},
  langid = {english}
}
```

В `roache2009` стоит добавить `isbn = {978-0-913478-12-7}` (по обороту титула PDF).

## Не найдено или не проверено

- Применение Радо IIA или метода прямых с решателями жёстких ОДУ в российских отраслевых кодах (КОРСАР и др.).
- Нумерация разделов в русском переводе Хайрера–Ваннера (1999).
- Текст ASME V&V 20-2009 (платный), поэтому звено V&V 20 → GCI подтверждено только вторичными источниками.
- Раздел Хайкина о нормировке входов. Журнальная публикация Wang и др. (2023).
- Статьи 2023–2025 о Левенберге–Марквардте для PINN.
- Классика разделения переменных (Тихонов, Самарский) и PGD — выходные данные PGD сверены по Crossref
  (Chinesta F., Ladevèze P., Cueto E. // Arch. Comput. Methods Eng. 2011. 18(4):395–404,
  DOI 10.1007/s11831-011-9064-7), цитата не снята.
