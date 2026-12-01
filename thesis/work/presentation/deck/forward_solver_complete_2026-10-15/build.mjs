import fs from 'node:fs/promises';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
const dir=new URL('./',import.meta.url),dims=JSON.parse(await fs.readFile(new URL('assets/sizes.json',dir),'utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}}),s=p.slides.add();s.background.fill='#FFFFFF';
const BLUE='#0055BB',GRAY='#404040';
function text(name,x,y,w,h,value,pt=12,{color=GRAY,bold=false}={}){const o=s.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});o.text=value;o.text.style={typeface:'Montserrat',fontSize:pt*4/3,color,bold,verticalAlignment:'top',autoFit:'none',wrap:'square',insets:{left:0,right:0,top:0,bottom:0}};return o;}
const hd=(name,x,y,w,val)=>text(name,x,y,w,26,val,13,{color:BLUE,bold:true});
async function eq(name,x,y,pt,maxW){let[wi,hi]=dims['eq_'+name],w=wi*96*pt/12,h=hi*96*pt/12;if(maxW&&w>maxW){h*=maxW/w;w=maxW;}s.images.add({blob:new Uint8Array(await fs.readFile(new URL(`assets/eq_${name}.png`,dir))),contentType:'image/png',alt:await fs.readFile(new URL(`assets/eq_${name}.tex`,dir),'utf8'),fit:'contain',position:{left:x,top:y,width:w,height:h}});console.log(name,w.toFixed(1),h.toFixed(1));}
s.images.add({blob:new Uint8Array(await fs.readFile(new URL('assets/grid.png',dir))),contentType:'image/png',alt:'Расчётная схема канала. Синий центральный контрольный объём j, соседние объёмы j−1 и j+1 и крайние 1 и N. Грани j−1/2 и j+1/2 выделены синим. Синие стрелки массового расхода направлены по оси z при прямом течении. Оранжевые стрелки показывают подвод теплоты q_v. На входе G_in,h_in, на выходе G_out,h_out. Длина объёма Δz.',fit:'contain',position:{left:62,top:126,width:615,height:178}});
text('grid-caption',68,303,610,23,'Рисунок 4 — Контрольные объёмы канала, Δz = L/N',10.5);
hd('face-heading',68,335,610,'Донорные потоки при прямом течении, G > 0');
await eq('faces',76,366,12.5,600);
hd('balance-heading',68,454,610,'Балансы массы и энергии, j = 1…N');
await eq('balances',76,484,12.5,600);
hd('pressure-heading',68,584,610,'Перепад давления между камерами');
await eq('pressure',76,614,11.4,600);

hd('recovery-heading',706,132,525,'Восстановление расходов из h и I');
text('chi-def',706,162,525,22,'χj = (∂ρ/∂h)p при hj; ρj = ρ(hj), p = 25 МПа.',10.6);
await eq('coefficients',714,192,12.5,510);
await eq('recurrence',714,242,12.5,510);
await eq('flows',714,301,12.5,510);
hd('ode-heading',706,420,525,'Система N + 1 ОДУ');
await eq('state',714,451,12.5,510);
await eq('ode',714,483,12.5,510);
text('solver',706,584,525,42,'Радо IIA, 5-й порядок. Допуски: rtol = 10⁻¹⁰,\natol = 10⁻¹²; шаг по времени не более 0,05 с.',10.4);
hd('friction-heading',706,632,525,'Трение: Филоненко с поправкой Кириллова');
await eq('friction',714,663,11.5,510);
text('pressure-definitions',472,619,205,84,'qv = Q̇(t)/(AL)\nρin = ρ(hin)\nA — площадь сечения\nDh — гидравлический диаметр',9.8);
text('initial-definition',995,450,230,34,'U0 — заданное начальное состояние.',9.8);
text('friction-definitions',1016,662,215,54,'ρ̄j — средняя плотность по температуре от теплоносителя до стенки; μj — вязкость.',9.6);
s.speakerNotes.textFrame.setText(`Размерные уравнения принятой одномерной модели, A=const, равномерный нагрев q_v(t)=Qdot(t)/(A L), фиксированное термодинамическое давление p0=25 МПа в свойствах воды. ρ_in=ρ(h_in), Δz=L/N, χ_j=(∂ρ/∂h)_{p0}. Величины осреднены по сечению. Продольная теплопроводность, диссипация и работа давления в принятом энтальпийном балансе не учитываются. Тепловая инерция стенки не учитывается. Условия прямого течения относятся к показанным донорным формулам. Это не утверждение, что N+1 независимых динамических переменных принципиально невозможны при другой ветви схемы.

Грани: G_{j−1/2}=G_{j−1}, h_{j−1/2}=h_{j−1}; G_{j+1/2}=G_j, h_{j+1/2}=h_j. G_0=G_in, h_0=h_in; G_out=G_N, h_out=h_N. Энергетический поток через грань равен G_f h_f. На общей грани поток используется с противоположными знаками в соседних балансах. Из массы G_j=G_{j−1}−A Δz χ_j hdot_j; вычитание h_j-кратного баланса массы из баланса энергии даёт явную формулу hdot_j. Подстановка в массу даёт G_j=c_j G_{j−1}+d_j. Поэтому a_j,b_j являются коэффициентами аффинной зависимости G_j=a_j G_in+b_j. Они вычисляются рекурсивно по текущим h и t, а не являются дополнительными динамическими неизвестными. Дискретный I=Δz Σ_{j=1}^N G_j соответствует квадратуре по центрам объёмов; трапеции здесь не применяются. Требуется Σa_j≠0 и ρ_j>0. Начальные h_j(0), I(0), h_in, Δp и закон мощности Qdot(t) задают задачу Коши. U0 обозначает заданный вектор начального состояния; при известном начальном профиле G^0 I(0)=Δz ΣG^0_j.

Полная формула Δp_ch соответствует gravity, friction, local_in/out, reversible_in/out, convection в Supercritical_stability_PINN/filonenko_kirillov_20261004/K20_N1p5/full_momentum.py:22–33. Необратимые коэффициенты K_in/K_out и обратимые поправки +1/−1 не объединены со вкладом ускорения, чтобы сохранить физический смысл слагаемых. Условие границ камер в пакете проверено для прямого течения. Гидравлический диаметр D_h, сечение A, ускорение g и K заданы геометрией и контрольным режимом. Коэффициент ξ_j — Дарси. Re_j=G_j D_h/(A μ_j)>0. Вязкость μ_j соответствует IAPWS R12-08, плотность IAPWS-95. barρ_j — плотность, усреднённая по температуре от теплоносителя до стенки; температура стенки для поправки определяется из стационарного замыкания теплоотдачи в kirillov_fast/kirillov_friction, без расчёта её тепловой инерции. Приведена турбулентная формула Филоненко–Кириллова, используемая в рассматриваемых режимах; в коде есть продолжение к ламинарной области. Замыкания свойств и теплоотдачи остаются частью принятой модели, не заменяются константами.

Источник редуцирования: Supercritical_stability_PINN/independent_integrator_v5_20261004/v5_system.py, reduce (строки 192–213) и _rhs_torch. Код использует безразмерные величины и технические донорные веса w_j≈1−10^−12 от регуляризации оператора. На слайде идеальная донорная схема w=1. Побуквенное соответствие реализации: F_j=w_j G_j, рекурсия F_j=a_j G_in+b_j, G_in=[I−ΔzΣ(b_j/w_j)]/[ΔzΣ(a_j/w_j)], G_j=(a_jG_in+b_j)/w_j. Разница порядка регуляризации не является изменением принятой пространственной схемы. Допуски интегратора относятся к численно нормированному состоянию, не являются оценкой глобальной погрешности. Метод времени — неявный трёхстадийный Рунге–Кутта Radau IIA порядка 5. Исходный код и результаты расчётов этой правкой не изменяются.`);
await(await PresentationFile.exportPptx(p)).save(new URL('replacement.pptx',dir).pathname);
console.log('Authored slide body');
