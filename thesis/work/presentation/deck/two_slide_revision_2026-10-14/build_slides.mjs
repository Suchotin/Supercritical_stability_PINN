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
text('shared-caption',755,347,475,36,'Рисунок 9 — Общий поток через внутреннюю грань',10.5,{align:'center'});
text('shared-explanation',755,390,475,45,'Поток вычисляется один раз и используется\nв двух соседних балансах с разными знаками.',12);
rich('same-balance',755,451,475,26,[{text:'Единая пространственная дискретизация',bold:true,blue:true}],12.5);
rich('fv-vs-pinn-1',755,486,475,40,[{text:'Численное решение: ',bold:true},'интегрирование системы по времени методом Радо IIA.'],11.5);
rich('fv-vs-pinn-2',755,532,475,40,[{text:'PINN: ',bold:true},'минимизация невязок той же дискретной системы.'],11.5);

rich('global-heading',68,561,660,28,[{text:'Сумма невязок и общий баланс энергии',bold:true,blue:true}],14);
await eq('global',80,595,17,1140);
rich('global-defect',68,681,1145,23,[{text:'Внутренние потоки сокращаются.',blue:true},' Сумма невязок равна дефекту общего баланса энергии.'],11.5);
s.speakerNotes.textFrame.setText('Размерная запись баланса принятой одномерной модели при постоянных A и термодинамическом давлении. r_E — поточечная невязка энергии, Вт/м³. R_j — невязка баланса энергии контрольного объёма j, Вт. Φ_f=G_f h_f — поток энтальпии через грань, положительный вдоль координаты z. q_v=Qdot/(AL) — подвод теплоты через стенку, распределённый по объёму воды; Qdot — полная тепловая мощность. Δz=L/N, N — число контрольных объёмов, ρ_j — плотность, h_j — удельная энтальпия, t — время. Φ_in=G_in h_in, Φ_out=G_out h_out. При равномерном нагреве Σ q_v A Δz=Qdot. Дискретная сумма запасов энергии используется вместо интеграла от непрерывного нейросетевого поля, поскольку именно она следует из суммы дискретных балансов. Общие внутренние потоки сокращаются алгебраически, но при ненулевых невязках PINN общий дефект может быть ненулевым. Для массы действует аналогичное телескопическое равенство. Сравнение с МКО: одинаковые пространственные уравнения, разные способы определения временного решения. Код: Supercritical_stability_PINN/filonenko_kirillov_20261004/K20_N1p5/pinn_v13_cold_iapws95.ipynb, ячейки 15–16; full_momentum.py, transport_face_fluxes. Общая конечно-объёмная формулировка: https://pages.nist.gov/fipy/en/latest/numerical/discret.html. Схема выполнена для данной одномерной задачи.');

s=p.slides.add();s.background.fill='#FFFFFF';
rich('lsfvp-heading',68,129,550,29,[{text:'LSFVP-PINN',blue:true,bold:true},': баланс с источником'],14);
await eq('generic_residual',76,171,16,550);
await eq('generic_loss',76,244,14.5,550);
text('generic-defs',68,321,555,105,'uθ,i — сохраняемая величина на единицу объёма;\n|Vᵢ| — объём; Ff — плотность потока; Sf — площадь грани;\nnf — внешняя единичная нормаль; s̄ᵢ — средний источник.\nrᵢ — невязка баланса, делённая на объём.\nθ — параметры сети; Nr — число оценок невязки.',11.5);
rich('mapping-heading',68,439,550,27,[{text:'Для энергии обогреваемого канала',blue:true,bold:true}],13);
await eq('mapping',76,476,15,550);
text('mapping-def',68,586,555,42,'Rᵢ — невязка баланса энергии объёма i, Вт.\ne_z — единичный вектор вдоль канала.',11);
text('source-conservation',68,644,555,53,'В исходном LSFVP-PINN строгое попарное сокращение\nпотоков не гарантировано (Zhang и др., 2026, разд. 2.3).',11.5);

rich('our-reconstruction-heading',680,129,550,29,[{text:'Реконструкция расхода на грани',blue:true,bold:true}],14);
await img('diagram_stencil',680,163,550,155,'Два смежных виртуальных контрольных объёма V_j и V_{j+1} со своими центрами и общей гранью z_f. Интервал выбора узлов МНК радиусом r_e центрирован на общей грани. Синие точки включены в МНК.');
text('stencil-caption',680,323,550,26,'Рисунок 10 — Объёмы и окрестность МНК в работе',10.5,{align:'center'});
text('stencil-defs',680,355,550,26,'Взвешенный МНК Type-B LSMPS (Zhang и др., 2026)',11);
await eq('lsq',688,389,14.5,540);
await eq('weights',688,457,13.5,540);
text('lsq-defs',680,518,550,43,'Gₖ — расход в узле zₖ; rₑ — радиус окрестности;\nrₛ — масштаб координаты; a₀, a₁, a₂ — коэффициенты.',11);
rich('donor-heading',680,572,550,27,[{text:'Потоки в реализации: донорная схема',blue:true,bold:true}],12.5);
await eq('donor',688,605,15,540);
text('donor-note',680,680,550,24,'Знак G̃f определяет выбор наветренного объёма.',11);
s.speakerNotes.textFrame.setText('Источник LSFVP-PINN: Z. Zhang, X. Liu, S. Chen. LSMPS-PINN and LSFVP-PINN: Complementary meshless operator learning strategies for solving partial differential equations. Engineering Analysis with Boundary Elements 187 (2026), 106747. DOI https://doi.org/10.1016/j.enganabound.2026.106747, раздел 2.3. Общая формула на слайде дополнена средним объёмным источником sbar_i: для энергии нагреваемого канала это q_v. В статье абстрактная формула записана без источника. F_f — вектор плотности потока; n_f — внешняя нормаль; S_f — площадь грани; ∂V_i — граница контрольного объёма. u_theta,i представляет сохраняемую величину на единицу объёма; при конечно-объёмной аппроксимации она трактуется как средняя по объёму. Для скалярного уравнения норма — абсолютное значение. В реализации разные уравнения нормируются и имеют веса, поэтому их размерные невязки не складываются без масштабирования. Временные точки также входят в выборку оценок невязки. При фиксированных контрольных объёмах d/dt является производной по времени при фиксированной пространственной дискретизации. МНК: k — номер соседнего узла, z_k его координата, G_k массовый расход в узле; z_f координата центра грани. a_f=(a0,a1,a2), η — масштабированная координата, ω_k — вес, r_e — радиус влияния, r_s — масштаб координаты. p_f(0)=a0 — реконструированный расход на грани, его знак выбирает ближайший наветренный объём. В текущем коде P_DEG=2, P_CONV=0, UPWIND=True; A_C используется для знака G, A_L/A_R для донорных G и Gh. Малая диагональная регуляризация матрицы МНК на слайде опущена. Конвективная аппроксимация первого порядка, несмотря на квадратичный вспомогательный полином. Для границы входа применяется отдельное граничное значение потока; формула донорного выбора на слайде относится к внутренней грани. Общие грани z_f построены один раз, общие массивы G_f/Gh_f используются в разностях соседних значений. Частицы — фиксированные расчётные узлы. Окрестность МНК центрирована в грани, в 1D это интервал, а не окружность вокруг частицы. Код: Supercritical_stability_PINN/filonenko_kirillov_20261004/K20_N1p5/pinn_v13_cold_iapws95.ipynb, ячейки 15–16; full_momentum.py, transport_face_fluxes.');

await(await PresentationFile.exportPptx(p)).save(new URL('replacement-slides.pptx',dir).pathname);
for(let i=0;i<2;i++){
 const slide=p.slides.getItem(i);
 const png=await slide.export({format:'png',scale:1.5});
 await fs.writeFile(new URL(`body-${i+1}.png`,dir),new Uint8Array(await png.arrayBuffer()));
 const layout=await slide.export({format:'layout'});
 await fs.writeFile(new URL(`body-${i+1}.layout.json`,dir),await layout.text());
}
