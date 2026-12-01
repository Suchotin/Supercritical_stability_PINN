# Аудит обозначений G, ρw, A, I после перехода на обозначения Баисова и Деева

Дата: 11.10.2026, состояние файлов на 23:26 (во время проверки файлы правились параллельно, номера строк сверены в
конце). Проверены: `parts/chapter1.tex`, `chapter2.tex`, `chapter3.tex`, `appendix-b.tex` (прил. Б),
`appendix-d.tex` (прил. В), `appendix-a.tex` (табл. А), `terminology.tex`; `figures/chapter2/fv_grid.tex`,
`network_scheme.tex`, `figures/chapter1/channel_feedback.tex`; `scripts/fig_ch2_figures.py` (fig_tempa, fig_eos),
`scripts/fig_ch3_rb.py` (rb_tempa_onset, rb_local, rb_fixed, rb_dev_tempa, rb_dev_pinn),
`scripts/fig_ch3_results.py` (ch3_mms) и текст готовых PDF этих рисунков. Сравнение с `/tmp/*_before_G.tex`.
Названия сверены: Баисов, с. 4–5 (G — массовый расход, кг/с; ρw — массовая скорость, кг/(м²·с); площадь сечения
у него F), Деев 2015, с. 6 (то же; площадь проходного сечения S).

Во время проверки координатор уже исправил: «Массовая скорость на входе $G^*_{\mathrm{in}}$» (гл. 2),
«Массовая скорость» в табл. tab:ch3-mms, `A_{k+1}/A_k` (гл. 3). Ниже эти пункты не повторяются.

## Ошибки (8)

1. `chapter2.tex:233–234` — «Нестационарная (инерционная) составляющая записана как производная по времени от
   интеграла массового расхода по длине канала $I$». В eq:ch2-momentum эта составляющая равна $A^{-1}dI/dt$, Па, а
   $dI/dt$ имеет размерность кг·м/с² = Н. До перехода I был в кг/(м·с), и формулировка была точной. Исправить:

   ```latex
   Нестационарная (инерционная) составляющая записана как $A^{-1}\,dI/dt$~--- производная по времени от интеграла
   массового расхода по длине канала $I$, отнесённая к площади сечения, поэтому равномерность
   ```

2. `appendix-b.tex:80–81` — «остаётся разность $Gw$ на концах канала, т.~е. составляющая перепада давления на
   ускорение потока». Размерность $Gw$ — кг/с·м/с = Н: уравнения eq:ch1-ph-tempa-discrete записаны для сил. Составляющая
   в eq:ch1-ph-dp-balance — $[\rho w^2]_0^L$, Па; эти величины равны только после деления на F. Исправить:

   ```latex
   потоков импульса сокращаются и остаётся разность $Gw$ на концах канала, которая после деления на $F$ равна
   составляющей перепада давления на ускорение потока $\bigl[\rho w^2\bigr]_0^L$ в~\eqref{eq:ch1-ph-dp-balance}.
   ```

3. `appendix-d.tex:24` — «интеграла $\hat I=I^*/G^*_0$». $I^*$ нигде не определён. Теперь $I=\int G\,dz$ имеет
   размерность кг·м/с, и его масштаб — $\rho_{\mathrm{pc}}w_0AL$ (кг/м³·м/с·м²·м). Только при этом масштабе
   $\hat I=\Delta z^*\sum_j\hat G_j$, а уравнение для $\hat I$ — третье уравнение eq:ch2-dimless-system. Исправить:
   `интеграла $\hat I=I^*/G^*_0$, где $I^*=I/(\rho_{\mathrm{pc}}w_0AL)=\Delta z^*\sum_jG^*_j$.`

4. `chapter3.tex:179, 181, 183` — «Массовый расход & $\varepsilon_G$», «Массовый расход на входе &
   $\varepsilon_{G,\mathrm{in}}$» (табл. tab:ch3-mms) и легенда рис. fig:ch3-mms (`scripts/fig_ch3_results.py:136–139`).
   Символ $\varepsilon_G$ уже занят: в eq:ch2-phi, eq:ch2-accept, `chapter3.tex:971, 1113`, прил. В и перечне это
   допустимое относительное отклонение массовых расходов, 5·10⁻⁷. Здесь же — погрешность решения тестовой задачи.
   Исправить: в таблице `$\varepsilon(G)$`, `$\varepsilon(G_{\mathrm{in}})$`, `$\varepsilon(h)$`; в скрипте метки
   `r"$\varepsilon(G)$"`, `r"$\varepsilon(G_{\mathrm{in}})$"`, `r"$\varepsilon(h)$"`, `r"$\varepsilon(h_1)$"`, затем
   перестроить `figures/chapter3/ch3_mms.pdf`. В `\figexplain` (`chapter3.tex:153`) добавить: «$\varepsilon(h_1)$,
   $\psi_{\mathrm m,1}$, $\psi_{\mathrm E,1}$~--- в первом объёме». Сейчас $\varepsilon_{h,1}$ на рисунке не пояснён.

5. `scripts/fig_ch3_rb.py:145, 163` (rb_fixed; `rb_fixed.pdf` от 10.10) — на осях `r"$\delta_{\mathrm{s}}$"`,
   `r"$|\delta_{\mathrm{s}}|$"`, а в тексте (стр. 758, eq:ch3-eint) и в `\figexplain` рис. fig:ch3-fixed
   (`chapter3.tex:861`) — $\delta_{\text{ст}}$. Индекс s в перечне означает «в стационарном режиме» (ср. $G_{\mathrm s}$).
   Исправить: `r"$\delta_{\mathrm{ст}}$"`, `r"$|\delta_{\mathrm{ст}}|$"` и перестроить rb_fixed. Кириллица в mathtext
   набирается: `u_{\mathrm{числ}}` в rb_predev отображается правильно.

6. `chapter1.tex:739` — `\item $\hat G$ --- комплексная амплитуда моды;`. Не указана единица. $\delta G$ теперь в кг/с,
   значит, и $\hat G$ — кг/с. Кроме того, в гл. 2 (eq:ch2-window) и прил. В $\hat G$ — безразмерный $G^*/G^*_0$.
   Минимальное исправление: `\item $\hat G$ --- комплексная амплитуда моды, кг/с;`. Лучше переименовать и в
   eq:ch1-ph-mode: `\delta G(t)=\mathrm{Re}\bigl[G_\lambda\,e^{\lambda t}\bigr]`,
   `\item $G_\lambda$ --- комплексная амплитуда моды, кг/с;`.

7. `chapter3.tex:1066` — «$A_{i+1}/A_i=e^{\sigma P}$». Здесь имеются в виду амплитуды из eq:ch2-amp, но там они
   обозначены $A_G$, а $A$ без индекса в гл. 1–2 — площадь сечения, м². Исправить:
   `$A_{G,i+1}/A_{G,i}=e^{\sigma P}$, где $i$~--- номер цикла,`.

8. `chapter2.tex:616` — «а $\hat G$ близка к единице». $\hat G$ теперь нормированный массовый расход (м. р.), и
   в «где» к eq:ch2-profile уже стоит «$\hat G$ постоянен». Исправить: «а $\hat G$ близок к единице».

## Сомнительное

1. Буква A для амплитуд, хотя A — площадь сечения: `chapter1.tex:789` «$A(t)=A_0\exp\int\sigma\,dt$» (и «уровня
   отклонений $A_0$»), `chapter3.tex:762` «Амплитуда $A_j$ полной полуволны», «$(t_j,\ln A_j)$». Каждая определена на
   месте, но стоит рядом с $A$ в $G=\rho wA$ и $N'_{\mathrm{TPC}}$. Предложение: строчная, как у $a_{\mathrm p}$:
   `$a(t)=a_0\exp\int\sigma\,dt$`, `$a_j$`, `$(t_j,\ln a_j)$`.
2. `chapter2.tex:613–614` — «$G^*_0$ --- безразмерный массовый расход … по которому вычислен масштаб скорости
   $w_0$». Определение круговое: $G^*_0=G_0/(\rho_{\mathrm{pc}}w_0A)$ сам зависит от $w_0$. По прил. А $w_0$ найден по
   размерному расходу. Сверка: $w_0\rho_{\mathrm{in}}A=2{,}169\cdot767\cdot5{,}49\cdot10^{-5}=0{,}0914$ кг/с ≈ 0,091 кг/с
   из п. 2.1. Вариант: «… изотермического течения до начала нагрева; по соответствующему размерному расходу вычислен
   масштаб скорости $w_0$ (приложение~\ref{appendix:1})».
3. `chapter2.tex:284` — `\mathrm{Re}=\frac{\rho w\,D_{\mathrm h}}{\mu}`. Формула верна, но переменные модели — $G_j$,
   а в «где» нет связи. Добавить: `\item $\rho w=G/A$ --- массовая скорость, кг/(м$^2\cdot$с);`.
4. `chapter2.tex:383–384` — в eq:ch2-dimless-system на выходе стоят `G^{*2}_{\mathrm{out}}` и `\rho^*_N` вперемешку.
   $G_{\mathrm{out}}$ нигде не расшифрован: в «где» к eq:ch2-momentum есть только $\rho_{\mathrm{in}}$, $\rho_{\mathrm{out}}$, $I$.
   Предложение: `G^{*2}_N` в двух местах. В «где» к eq:ch2-momentum:
   `\item $G_{\mathrm{in}}$, $G_{\mathrm{out}}$ --- массовый расход на входе в канал и на выходе из него, кг/с;`.
5. `chapter2.tex:789` — «На входной грани массовый расход равен $G^*_{\mathrm{in}}$, а поток энергии~---
   $G^*_{\mathrm{in}}h^*_{\mathrm{in}}$». Обе величины безразмерные. $G^*h^*$ становится потоком энергии лишь после
   умножения на $\rho_{\mathrm{pc}}w_0Ac_{p,\mathrm{pc}}/\beta_{\mathrm{pc}}$ и сдвига на $h_{\mathrm{pc}}$ (сдвиг
   сокращается балансом массы). Точнее: «безразмерный массовый расход … безразмерный поток энергии».
6. `appendix-d.tex:34` — «$\hat G_j(\hat{\mathbf U})$, $\hat G_{\mathrm{in}}(\hat{\mathbf U})$ --- массовые расходы».
   Это нормированные величины. Точнее: «нормированные массовые расходы».
7. `chapter2.tex:535` — `G'=G_{\mathrm{in}}-\bar G`: здесь штрих обозначает колебательную составляющую, а в
   eq:ch2-reduced та же глава пишет $\rho'(h)=d\rho/dh$. $G'$ можно прочитать как $dG/dh$. Допустимо, но стоит иметь в виду.
8. `chapter1.tex:627` — $f^*_q(z^*)$ в eq:ch1-ph-energy-dimless не определена; в размерном уравнении стоит уже
   безразмерная $f_q(z)$. Заменить на `f_q(Lz^*)` или добавить в «где» `$f^*_q(z^*)=f_q(Lz^*)$`.
9. `appendix-b.tex:312` — «$I$ --- единичная матрица». В прил. В единичная матрица обозначена $\mathbf E$, а $I$ —
   интеграл массового расхода. Предложение: $\mathbf E$.

## Проверено и верно

- eq:ch1-ph-dp-balance: все шесть слагаемых в Па — $\int\partial(\rho w)/\partial t\,dz$, $[\rho w^2]_0^L$,
  $\int\xi\rho w^2/(2D_{\mathrm h})dz$, $g\int\rho\,dz$, $(K\pm1)\rho w^2/2$. Также $G=\rho wA$, кг/с, и «где».
- eq:ch1-ph-mass, -momentum, -energy: кг/(м³·с); Па/м ($\delta_{\mathrm d}$ в м⁻¹); Вт/м³.
- eq:ch1-ph-mass-dimless … -energy-dimless заново выведены из размерных уравнений по eq:ch1-ph-dimless и совпадают:
  $\rho^*/\mathrm{Fr}$, $\Lambda+\tfrac12K\delta^*$ ($\delta_{\mathrm d}=\delta^*/L$),
  $N'_{\mathrm{TPC}}=q''_0\Pi_{\mathrm h}L\beta_{\mathrm{pc}}/(\rho_{\mathrm{pc}}w_0Ac_{p,\mathrm{pc}})$ — безразмерно.
- eq:ch1-ph-steady: $\rho^*w^*=\rho^*_{\mathrm{in}}$,
  $h^*=-N_{\mathrm{SPC}}+(N'_{\mathrm{TPC}}/\rho^*_{\mathrm{in}})z^*$; связь
  $N_{\mathrm{TPC}}=N'_{\mathrm{TPC}}/\rho^*_{\mathrm{in}}$ через расход $\rho_{\mathrm{in}}w_0A$.
- eq:ch1-ph-numbers и eq:ch1-ph-ledinegg (G в кг/с), eq:ch1-ph-mode (δG в кг/с), eq:ch1-ph-courant (условие
  $G=\mathrm{const}$). «Массовая скорость» в гл. 1 (стр. 308, 324, 584, 709, 759, 781) относится к ρw и ρ*w* у
  Амброзини — верно.
- eq:ch2-fv: все слагаемые в кг/с и Вт, $q_v=\dot Q/(AL)$ в Вт/м³. Проверены также eq:ch2-faces и $G_{\mathrm{in}}h_{\mathrm{in}}$ (Вт).
- eq:ch2-momentum: $A^{-1}dI/dt$, $g\int\rho\,dz$ и $A^{-2}[G^2/\rho\ldots]$ — всё в Па
  ((кг/с)²/(кг/м³·м⁴) = Па); $I$ — кг·м/с.
- eq:ch2-reduced заново выведено из eq:ch2-fv (баланс энергии минус $h_j$·баланс массы): Вт/м³ и кг/с; $\rho'$ —
  кг²/(Дж·м³). eq:ch2-integrator: $dI/dt=A(\Delta p-\Delta p_{\mathrm{ch}})$, кг·м/с² — это eq:ch2-momentum,
  умноженное на $A$; $I=\Delta z\sum_jG_j$.
- eq:ch2-cold выведено из eq:ch2-momentum при $dI/dt=0$, $\rho=\rho_{\mathrm{in}}$:
  $(K_{\mathrm{in}}+1)+(K_{\mathrm{out}}-1)$ даёт $K_{\mathrm{in}}+K_{\mathrm{out}}$, ускорение равно нулю,
  $G^2/(2\rho_{\mathrm{in}}A^2)$ — Па. В eq:ch2-friction Re безразмерно.
- eq:ch2-scales, eq:ch2-numbers: $G^*=G/(\rho_{\mathrm{pc}}w_0A)=\rho^*w^*$; $\rho_{\mathrm{pc}}w_0A$ — кг/с;
  $N'_{\mathrm{TPC}}$ и $N_{\mathrm{TPC}}=\beta\dot Q/(c_pG_{\mathrm{in}})$ безразмерны.
- eq:ch2-dimless-system выведена заново. Масса: деление на $\rho_{\mathrm{pc}}w_0A\Delta z^*$. Энергия: деление на
  $\rho_{\mathrm{pc}}w_0A(c_p/\beta)_{\mathrm{pc}}\Delta z^*$; члены с $h_{\mathrm{pc}}$ сокращаются балансом массы,
  правая часть равна $N'_{\mathrm{TPC}}$. Импульс: деление на $\rho_{\mathrm{pc}}w_0^2$; получаются
  $\Delta z^*\sum\rho^*/\mathrm{Fr}$, $\Delta z^*\sum\Lambda_jG^{*2}_j/\rho^*_j$, $(K_{\mathrm{in}}+1)/2$,
  $(K_{\mathrm{out}}-1)/2$, $\mp G^{*2}/\rho^*$. Совпадение множитель за множителем.
- eq:ch2-steady ($N'_{\mathrm{TPC}}/G^*=N_{\mathrm{TPC}}$), eq:ch2-residuals ($R_{\mathrm p}$), eq:ch2-amp ($A_G$
  безразмерна, $\bar G$ и $G'$ в кг/с), eq:ch2-window ($\hat G=G^*/G^*_0$), $e_G$, $\varepsilon_G$, $S_{\mathrm m}$,
  $\kappa_k$; $e_G$ в прил. В согласовано с текстом гл. 2.
- Прил. Б, eq:ch1-ph-tempa-discrete: баланс массы — кг/с, энергии — Вт, импульса — Н, во всех членах; $\widetilde G_k$
  и $G_k$ — кг/с; $F=A$.
- Гл. 3: eq:ch3-dT, eq:ch3-delta и $\delta_{\text{ст}}=G_{\mathrm{in}}/G_{\mathrm s}-1$ безразмерны;
  $\langle G_{\mathrm{in}}\rangle\approx0{,}06$–0,09 кг/с в tab:ch3-gci-flow; $\varepsilon_G=0{,}05\cdot10^{-3}$ % =
  5·10⁻⁷. Табл. А: $\Delta p^*=\Delta p/(\rho_{\mathrm{pc}}w_0^2)$ и Fr пересчитаны, согласуются.
- Перечень обозначений: A, $A_G$, G, I (кг·м/с), ρw, $N'_{\mathrm{TPC}}$ ($\rho_{\mathrm{pc}}w_0A$), $e_G$,
  $\varepsilon_G$, $\mathbf c_\theta$, δ, $\delta_{\text{ст}}$, $\delta_{\mathrm T}$ совпадают с текстом. Вне worknote
  и комментариев не осталось ṁ, $A_{\dot m}$, «потоков массы с плотностями» и G в значении массовой скорости.
- Рисунки. В TikZ fv_grid ($G_{\mathrm{in}}$, $G_{j-1}$, $G_j$ на гранях $j\mp\frac12$; ось G,
  $G_{j+1/2}\ge0$), network_scheme ($f\in\{G,h\}$) и channel_feedback (G, $\delta G_{\mathrm{in}}$) ṁ нет. PDF,
  перестроенные в 23:15, содержат «G, кг/с» (tempa_onset), «$G_{\mathrm{in}}$, кг/с» (rb_tempa_onset, rb_local) и
  «$A_G$, %» (rb_local). В fig_eos, rb_dev_tempa и rb_dev_pinn G нет. ṁ остался только в docstring и именах переменных
  скриптов (на рисунки не выводится) и в неиспользуемом ch3_grid (`\delta_{\dot m}`).
