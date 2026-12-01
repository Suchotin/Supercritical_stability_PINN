import fs from 'node:fs/promises';
import {Presentation, PresentationFile} from '@oai/artifact-tool';
const dir=new URL('./',import.meta.url);
const dims=JSON.parse(await fs.readFile(new URL('assets/equation-sizes.json',dir),'utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}});
const BLUE='#0055BB', GRAY='#404040';
let s;
function text(name,x,y,w,h,value,pt=12,{color=GRAY,bold=false,font='Montserrat',align='left'}={}){
 const o=s.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 o.text=value;
 o.text.style={typeface:font,fontSize:pt*4/3,color,bold,alignment:align,verticalAlignment:'top',autoFit:'none',wrap:'square',insets:{left:0,right:0,top:0,bottom:0}};
 return o;
}
function rich(name,x,y,w,h,parts,pt=12){
 const o=text(name,x,y,w,h,'',pt);
 o.text=[parts.map(part=>typeof part==='string'?part:{run:part.text,textStyle:{color:part.blue?BLUE:GRAY,bold:!!part.bold,italic:!!part.italic,typeface:part.font||'Montserrat',fontSize:`${pt}pt`}})];
 return o;
}
async function eq(name,x,y,pt,maxW){
 let [wi,hi]=dims[name],w=wi*96*pt/12,h=hi*96*pt/12;
 if(maxW&&w>maxW){h*=maxW/w;pt*=maxW/w;w=maxW;}
 s.images.add({blob:new Uint8Array(await fs.readFile(new URL(`assets/eq_${name}.png`,dir))),contentType:'image/png',alt:`Формула: ${name}. Исходник eq_${name}.tex`,fit:'contain',position:{left:x,top:y,width:w,height:h}});
 console.log(`slide ${p.slides.items.length} ${name}: ${w.toFixed(1)}×${h.toFixed(1)}, ${pt.toFixed(1)} pt`);
 return y+h;
}
async function img(name,x,y,w,h,alt){s.images.add({blob:new Uint8Array(await fs.readFile(new URL(`assets/${name}.png`,dir))),contentType:'image/png',alt,fit:'contain',position:{left:x,top:y,width:w,height:h}});}

s=p.slides.add();s.background.fill='#FFFFFF';
rich('point-heading',68,129,640,27,[{text:'Поточечная невязка',bold:true,blue:true},' в точке коллокации'],14);
await eq('point',80,168,17,620);
text('point-def',68,235,640,26,'r_E — невязка уравнения энергии в точке, Вт/м³.',11.5);
text('point-limit',68,267,640,43,'Малость невязки в отдельных точках не гарантирует\nвыполнения баланса между ними.',12);

rich('fv-heading',68,326,650,28,[{text:'Конечно-объёмная невязка',bold:true,blue:true},' для объёма j'],14);
await eq('fv',80,368,17,650);
text('fv-def',68,428,650,24,'Rⱼ — невязка баланса энергии объёма j, Вт; N — число объёмов.',11.5);
await eq('definitions',80,459,14,610);
text('variable-defs',68,505,650,53,'Φf — поток энергии, Вт; h — удельная энтальпия, Дж/кг.\nG — массовый расход, кг/с; qᵥ — источник нагрева, Вт/м³.\nA — площадь проходного сечения; L — длина; Q̇ — тепловая мощность, Вт.',10.5);

rich('shared-heading',755,129,475,28,[{text:'Одна грань, один поток',bold:true,blue:true}],14);
await img('diagram_shared',754,168,476,175,'Два смежных контрольных объёма j и j+1. Один поток Φf через общую грань входит с противоположными знаками в их энергетические невязки.');
text('shared-caption',755,347,475,36,'Рисунок 10 — Общий поток через внутреннюю грань',10.5,{align:'center'});
text('shared-explanation',755,390,475,45,'Поток вычисляется один раз и используется\nв двух соседних балансах с разными знаками.',12);
rich('training-heading',755,451,475,27,[{text:'Как эта невязка обучает PINN',bold:true,blue:true}],13);
text('training-body',755,486,475,90,'Сеть задаёт G и h в узлах. Производные по времени вычисляются автоматическим дифференцированием.\nНевязки балансов нормируются и входят в функцию потерь.',11.5);
rich('global-heading',68,561,660,28,[{text:'Сумма невязок и общий баланс энергии',bold:true,blue:true}],14);
await eq('global',80,595,17,1140);
rich('global-defect',68,681,1145,23,[{text:'Внутренние потоки сокращаются.',blue:true},' Сумма невязок равна дефекту общего баланса энергии.'],11.5);
s.speakerNotes.textFrame.setText('Размерная запись баланса принятой одномерной модели при постоянных A и термодинамическом давлении. r_E — поточечная невязка энергии, Вт/м³. R_j — невязка баланса энергии контрольного объёма j, Вт. Φ_f=G_f h_f — поток энтальпии через грань, положительный вдоль координаты z. q_v=Qdot/(AL) — подвод теплоты через стенку, распределённый по объёму воды; Qdot — полная тепловая мощность. Δz=L/N, N — число контрольных объёмов, ρ_j — плотность, h_j — удельная энтальпия, t — время. Φ_in=G_in h_in, Φ_out=G_out h_out. При равномерном нагреве Σ q_v A Δz=Qdot. Дискретная сумма запасов энергии используется вместо интеграла от непрерывного нейросетевого поля, поскольку именно она следует из суммы дискретных балансов. Общие внутренние потоки сокращаются алгебраически, но при ненулевых невязках PINN общий дефект может быть ненулевым. Для массы действует аналогичное телескопическое равенство. Код: Supercritical_stability_PINN/filonenko_kirillov_20261004/K20_N1p5/pinn_v13_cold_iapws95.ipynb, ячейки 15–16; full_momentum.py, transport_face_fluxes. Общая конечно-объёмная формулировка: https://pages.nist.gov/fipy/en/latest/numerical/discret.html. Схема выполнена для данной одномерной задачи.');

s=p.slides.add();s.background.fill='#FFFFFF';
rich('reconstruction-title',68,129,565,28,[{text:'МНК-реконструкция расхода',blue:true,bold:true}],14);
await img('plot_reconstruction',68,164,565,354,'При фиксированном времени значения расхода из PINN в соседних узлах аппроксимируются квадратичным полиномом. Его значение на общей грани определяет направление донорного выбора. Внизу показаны два смежных виртуальных контрольных объёма. Иллюстративный профиль, не результаты расчёта.');
text('reconstruction-caption',68,522,565,26,'Рисунок 11 — Оценка расхода на грани по значениям сети',10.3,{align:'center'});
await eq('poly_local',76,562,15,550);
text('poly-defs',68,611,565,60,'zₖ — координата узла; zf — координата грани;\nrₑ — радиус окрестности; rₛ — масштаб координаты;\na₀, a₁, a₂ — коэффициенты полинома.',11.3);
text('lsmps-source',68,673,565,27,'МНК Type-B LSMPS: Zhang и др., 2026, разд. 2.3.',10.5);

rich('step-one',680,129,550,28,[{text:'1. Значения в узлах',blue:true,bold:true}],14);
text('network-values',680,166,550,49,'В момент t сеть выдаёт расходы Gₖ(t) и энтальпии hₖ(t). Из соседних узлов выбирается окрестность грани.',12);

rich('step-two',680,237,550,28,[{text:'2. Аппроксимация и оценка на грани',blue:true,bold:true}],14);
await eq('lsq_short',688,276,15,540);
text('fit-explanation',680,338,550,46,'Подбираются коэффициенты полинома. Ближние узлы имеют больший вес ωₖ.',12);
await eq('face_estimate',688,393,16,540);

rich('step-three',680,452,550,28,[{text:'3. Потоки через внутреннюю грань',blue:true,bold:true}],14);
await eq('donor',688,493,15,540);
text('donor-explanation',680,566,550,71,'Знак G̃f выбирает наветренный объём.\nИз него берутся расход Gf и поток энтальпии Φf.\nЭти потоки подставляются в невязки балансов.',11.7);
text('fixed-weights',680,651,550,49,'При фиксированных узлах матрица МНК постоянна.\nОбучение изменяет значения Gₖ и hₖ.',11.3);
s.speakerNotes.textFrame.setText('Источник LSFVP-PINN: Z. Zhang, X. Liu, S. Chen. LSMPS-PINN and LSFVP-PINN: Complementary meshless operator learning strategies for solving partial differential equations. Engineering Analysis with Boundary Elements 187 (2026), 106747. DOI https://doi.org/10.1016/j.enganabound.2026.106747, раздел 2.3. Общая формула на слайде дополнена средним объёмным источником sbar_i: для энергии нагреваемого канала это q_v. В статье абстрактная формула записана без источника. F_f — вектор плотности потока; n_f — внешняя нормаль; S_f — площадь грани; ∂V_i — граница контрольного объёма. u_theta,i представляет сохраняемую величину на единицу объёма; при конечно-объёмной аппроксимации она трактуется как средняя по объёму. Для скалярного уравнения норма — абсолютное значение. В реализации разные уравнения нормируются и имеют веса, поэтому их размерные невязки не складываются без масштабирования. Временные точки также входят в выборку оценок невязки. При фиксированных контрольных объёмах d/dt является производной по времени при фиксированной пространственной дискретизации. На слайде приведена последовательность вычисления потоков только для PINN. Численное интегрирование ОДУ описано отдельным слайдом перед разделом PINN. Общая формула LSFVP с источником сохранена в этих заметках: r_i=du_i/dt+sum(F_f dot n_f S_f)/|V_i|-sbar_i, для энергии u=rho h и sbar=q_v. МНК: k — номер соседнего узла, z_k его координата, G_k массовый расход в узле; z_f координата центра грани. a_f=(a0,a1,a2), η — масштабированная координата, ω_k=(1-|z_k-z_f|/r_e)^2 при |z_k-z_f|<r_e и 0 вне окрестности, r_e — радиус влияния, r_s — масштаб координаты. На слайде сумма по k включает выбранные соседние узлы. МНК-матрицы фиксированы и предварительно вычисляются по геометрии. Схематический рисунок построен по условному полиному p(z)=2+0.3z+0.05z^2; это не данные расчета. Если все значения Gtilde_f положительны, в этой реализации всегда выбирается левый донор. Центральная МНК тогда не изменяет величину окончательных потоков. p_f(z_f)=a0 при η=0 — реконструированный расход на грани, его знак выбирает ближайший наветренный объём. В текущем коде P_DEG=2, P_CONV=0, UPWIND=True; A_C используется для знака G, A_L/A_R для донорных G и Gh. Малая диагональная регуляризация матрицы МНК на слайде опущена. Конвективная аппроксимация первого порядка, несмотря на квадратичный вспомогательный полином. Для границы входа применяется отдельное граничное значение потока; формула донорного выбора на слайде относится к внутренней грани. Общие грани z_f построены один раз, общие массивы G_f/Gh_f используются в разностях соседних значений. Частицы — фиксированные расчётные узлы. Окрестность МНК центрирована в грани, в 1D это интервал, а не окружность вокруг частицы. Код: Supercritical_stability_PINN/filonenko_kirillov_20261004/K20_N1p5/pinn_v13_cold_iapws95.ipynb, ячейки 15–16; full_momentum.py, transport_face_fluxes.');

await(await PresentationFile.exportPptx(p)).save(new URL('replacement-slides.pptx',dir).pathname);
for(let i=0;i<2;i++){
 const slide=p.slides.getItem(i);
 const png=await slide.export({format:'png',scale:1.5});
 await fs.writeFile(new URL(`body-${i+1}.png`,dir),new Uint8Array(await png.arrayBuffer()));
 const layout=await slide.export({format:'layout'});
 await fs.writeFile(new URL(`body-${i+1}.layout.json`,dir),await layout.text());
}
