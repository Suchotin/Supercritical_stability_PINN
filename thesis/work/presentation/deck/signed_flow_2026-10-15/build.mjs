import fs from 'node:fs/promises';
import {Presentation,PresentationFile,FileBlob} from '@oai/artifact-tool';
const dir=new URL('./',import.meta.url);
const original=await PresentationFile.importPptx(await FileBlob.load(new URL('source-original.pptx',dir).pathname));
await fs.writeFile(new URL('source-inspect.ndjson',dir),(await original.inspect({kind:'slide,textbox,image,layout',maxChars:100000})).ndjson);
const before=await original.slides.getItem(9).export({format:'png',scale:1.5});
await fs.writeFile(new URL('before.png',dir),new Uint8Array(await before.arrayBuffer()));
const dims=JSON.parse(await fs.readFile(new URL('assets/sizes.json',dir),'utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}});
const s=p.slides.add();s.background.fill='#FFFFFF';
function text(name,x,y,w,h,value,pt=12,{color='#4A4A4A',bold=false}={}){
 const o=s.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 o.text=value;o.text.style={typeface:'Montserrat',fontSize:pt*4/3,color,bold,autoFit:'none',wrap:'square',insets:{left:0,right:0,top:0,bottom:0}};return o;
}
const head=(name,x,y,w,value)=>text(name,x,y,w,27,value,14,{color:'#0055BB',bold:true});
async function eq(name,x,y,pt,maxW){let[wi,hi]=dims[name],w=wi*96*pt/12,h=hi*96*pt/12;if(w>maxW){h*=maxW/w;w=maxW;}
 s.images.add({blob:new Uint8Array(await fs.readFile(new URL(`assets/${name}.png`,dir))),contentType:'image/png',alt:name,fit:'contain',position:{left:x,top:y,width:w,height:h}});return y+h;}

text('scope',66,115,1150,30,'Замкнутое обобщение на прямое и обратное течение',13,{color:'#0055BB'});
head('unknowns',66,157,550,'Данные и неизвестные');
text('unknown-description',66,192,550,48,'Неизвестные: энтальпии h₁…hN, интеграл I\nи расходы на гранях. G > 0 направлен вверх.',11.6);
await eq('data',70,245,14,550);
await eq('boundary',70,283,14,550);
text('data-explanation',66,339,550,40,'Заданы Δp(t) между камерами, Q̇(t), hL(t), hR(t),\nгеометрия, свойства воды при 25 МПа и закон трения.',10.6);

head('fluxes',666,157,550,'Общие потоки через грани');
await eq('upwind',670,198,15,550);
text('flux-explanation',666,276,550,43,'Индекс j относится к объёму, j ± ½ — к его граням.\nG — массовый расход, кг/с. Φ — поток энтальпии, Вт.',11.3);
await eq('face',670,328,14,550);

head('dynamic-heading',66,393,560,'N + 1 дифференциальных уравнений');
await eq('psi',70,431,15.6,560);
await eq('dynamics',70,492,15.2,560);

head('algebraic-heading',666,393,550,'N + 1 уравнений для расходов');
await eq('constraints',670,429,15,550);
text('initial',666,523,550,28,'Заданы hⱼ(0), I(0). Начальные расходы находят из этих уравнений.',10.5);

head('pressure-heading',66,556,1150,'Перепад давления с учётом направления течения');
await eq('pressure',70,595,14.5,1150);
text('pressure-defs',66,652,1150,31,'K — коэффициенты потерь каждого соединения с камерой для обоих направлений. ξⱼ — заданный закон трения.\nПри Ḡⱼ = 0 сила трения равна нулю. Свойства воды и корреляции используют в их области применимости.',10.2);
text('method',66,686,1150,23,'Радо IIA: дифференциальные и алгебраические уравнения на стадиях решаются совместно методом Ньютона.',10.5,{color:'#0055BB'});

const notes=`В формулах на слайде возвращена исходная полуцелая индексация граней: G_{j−1/2}, G_{j+1/2}. Ниже в пояснении алгоритма F_f является сокращением G_{f+1/2}, Φ_f сокращением Φ_{f+1/2}, H_f сокращением h^{up}_{f+1/2}, barF_j=barG_j. Это только переименование одного и того же набора N+1 гранных расходов. Новых граней и уравнений из-за него не появляется.

Это предлагаемое обобщение пространственной постановки на оба направления течения. Оно не является описанием уже выполненного прямоточного расчёта V5. Исходный слайд и файл сохранены. Расходы F_f располагаются на гранях, энтальпии h_j в центрах. В отличие от исходного кода I определён трапецеидальной квадратурой: I=Δz(F_0/2+Σ_{1..N−1}F_f+F_N/2)=ΔzΣbarF_j. Это явная выбранная новая квадратура, а не тождество прежнему I=ΔzΣG_j.

Полная система балансов: Vχ_j hdot_j+F_j−F_{j−1}=0; V(ρ_j+h_jχ_j)hdot_j+Φ_j−Φ_{j−1}=q_vV; Idot=A(Δp−Δpch). На слайде энергия минус h_j масса определяет Ψ_j, hdot_j=Ψ_j, а масса даёт алгебраическое ограничение. Поэтому система эквивалентна этим балансам. Неизвестных 2N+2: h_1..h_N,I,F_0..F_N. Уравнений 2N+2: N+1 дифференциальных и N+1 алгебраических. Расходы могут быть положительными, отрицательными и нулевыми; энтальпии должны принадлежать области используемого уравнения состояния.

Граница f=0: H_0=h_L при F_0≥0, H_0=h_1 при F_0<0. Граница f=N: H_N=h_N при F_N≥0, H_N=h_R при F_N<0. При F_f=0 выбор H_f не влияет на Φ_f; граничный поток импульса также нулевой. Δp=p_L−p_R между большими камерами. K_0^{dir}=K_{0,in} при F_0≥0, K_{0,out} при F_0<0; K_N^{dir}=K_{N,out} при F_N≥0, K_{N,in} при F_N<0. Эти четыре неотрицательных коэффициента являются заданными данными. Их равенство при разных направлениях не предполагается. Плотности граничных потоков определяются по H_0,H_N. Последняя половинная разность F²/ρ в Δpch объединяет конвективный член и обратимые поправки исходного камерного замыкания. При неизменной плотности и постоянном расходе она обнуляется.

ρ(h)>0 и χ=dρ/dh берутся из согласованной формуляции IAPWS-95 при 25 МПа. Закон ξ(h,|barF|,q_v) — заданное материальное/эмпирическое замыкание, как закон ρ(h), а не дополнительная неизвестная. Его параметры и область применимости задают до расчёта. Re=|barF|D_h/(A μ(h)). Применение только формулы Филоненко при Re=0 недопустимо. Нужен определённый закон сопротивления на всём рассматриваемом диапазоне, в том числе ламинарная ветвь ξ=64/Re и непрерывное произведение ξ barF|barF| с нулевым пределом. Для переходной области и поправки Кириллова требуется явно выбранная исходная корреляция и замыкание температуры стенки. Здесь выбор корреляции не выдаётся за подтверждённую модель реверсивного теплообмена.

Реализация времени: Y=(h,I,F), M=diag(I_{N+1},0_{N+1}), M Ydot=f(t,Y). Вектор f содержит Ψ_j, A(Δp−Δpch), затем F_j−F_{j−1}+Vχ_jΨ_j и I−ΔzΣbarF_j (знак последних блоков произволен при равенстве нулю). Трёхстадийный Radau IIA: M(Y_i−Y_n)=dt Σ_{k=1}^3 a_ik f(t_n+c_k dt,Y_k), i=1,2,3. Все стадии решаются совместно методом Ньютона с пересчётом доноров; Y_{n+1}=Y_3. Коэффициенты: c=((4−√6)/10,(4+√6)/10,1); строки A=((88−7√6)/360,(296−169√6)/1800,(−2+3√6)/225),((296+169√6)/1800,(88+7√6)/360,(−2−3√6)/225),((16−√6)/36,(16+√6)/36,1/9). Последняя строка A равна b. Можно использовать RADAU5 с сингулярной постоянной матрицей M. Обычный scipy.solve_ivp(method='Radau') эту ДАУ напрямую не принимает.

Начальные h_j(0),I(0) задаются. F_f(0) находят из N+1 выписанных алгебраических уравнений. На каждой фиксированной комбинации знаков это линейная система по F, после её решения знаки проверяют и обновляют; при переключении можно применять активный набор или полугладкий Newton. Полнота замыкания не гарантирует существование единственной физической ветви для произвольных энтальпий и параметров. Вырожденные состояния и область EOS необходимо отслеживать. Пятый порядок является порядком метода Radau IIA на гладких регулярных участках, а не проверенным порядком данной новой реверсивной реализации. Результаты основного расчёта к ней автоматически не переносятся.

Источник по Radau IIA для ДАУ: E. Hairer, RADAU5, https://www.unige.ch/~hairer/software.html (раздел Stiff Differential Equations and Differential-Algebraic Problems). Общая физика исходной модели: Ambrosini, 2011, DOI 10.1016/j.anucene.2010.09.008, раздел 3.2. Источник текущей прямой редукции: Supercritical_stability_PINN/independent_integrator_v5_20261004/v5_system.py. Проектная ветвь входного реверса: Supercritical_stability_PINN/inlet_backflow_20261003; она использует другую дискретизацию и не тождественна этому предложению.`;
s.speakerNotes.textFrame.setText(notes);
await(await PresentationFile.exportPptx(p)).save(new URL('replacement.pptx',dir).pathname);
await fs.writeFile(new URL('body-layout.json',dir),await(await s.export({format:'layout'})).text());
console.log('Built one replacement body');
