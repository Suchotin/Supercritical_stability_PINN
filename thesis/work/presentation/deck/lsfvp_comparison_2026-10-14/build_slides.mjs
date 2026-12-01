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
rich('paper-heading',68,129,555,30,[{text:'Исходная запись LSFVP-PINN',blue:true,bold:true}],14);
await eq('paper_loss',76,184,17,555);
text('paper-meaning',68,338,555,45,'В функции потерь суммируются квадраты невязок баланса контрольных объёмов.',12);
text('paper-defs',68,394,555,90,'uθ,i — сохраняемая величина на единицу объёма;\n|Vᵢ| — объём; Ff — плотность потока;\nnf — внешняя единичная нормаль; Sf — площадь грани;\nθ — параметры сети; Nr — число оценок невязки;\n∂Vᵢ — граница объёма; rᵢ — невязка на единицу объёма.',11.3);

rich('work-heading',680,129,550,30,[{text:'В работе: энергия обогреваемого канала',blue:true,bold:true}],13);
await eq('energy_residual',688,184,17,540);
await eq('energy_map',688,258,15.5,540);
text('energy-meaning',680,316,550,48,'Тот же принцип баланса применяется к переносу энтальпии с объёмным источником нагрева.',12);
text('energy-defs',680,380,550,92,'rⱼ — энергетическая невязка, Вт/м³;\nRⱼ — невязка баланса объёма, Вт; Φf — поток энтальпии, Вт;\nqᵥ — объёмная плотность тепловыделения, Вт/м³;\nAΔz — объём ячейки. G, h, ρ определены в модели.',11.3);

rich('paper-flux-heading',68,490,555,28,[{text:'Как формируются потоки в статье',blue:true,bold:true}],13);
text('paper-flux',68,529,555,68,'Потоки на гранях восстанавливаются методом Type-B LSMPS по значениям в соседних узлах.',12);
text('paper-cancellation',68,611,555,61,'Авторы отмечают: строгое сокращение внутренних потоков в исходной бессеточной формулировке обеспечивается не полностью.',11.3);

rich('work-flux-heading',680,490,550,28,[{text:'Как формируются потоки в работе',blue:true,bold:true}],13);
text('work-flux',680,529,550,68,'МНК оценивает расход для выбора наветренного объёма. Итоговые потоки определяются донорной схемой.',12);
text('work-cancellation',680,611,550,61,'Общий поток на внутренней грани входит в два соседних баланса с противоположными знаками.',11.3);
text('source',68,688,1145,22,'Zhang и др., 2026, разд. 2.3. Источниковый член qᵥ соответствует задаче нагрева канала.',10.5);
s.speakerNotes.textFrame.setText('Источник: Z. Zhang, X. Liu, S. Chen. LSMPS-PINN and LSFVP-PINN: Complementary meshless operator learning strategies for solving partial differential equations. Engineering Analysis with Boundary Elements 187 (2026), 106747. https://doi.org/10.1016/j.enganabound.2026.106747, раздел 2.3. Слева воспроизведена структура общей функции потерь из раздела 2.3.2, где абстрактная формула записана без источника. Это не означает, что статья или метод в целом не допускают источников: тест раздела 3.1 содержит S(x,t). Символ r_i введен здесь для выражения внутри нормы. N_r обозначает число оценок невязки, включая выбранные пространственные и временные положения. Сохраняемая величина u_theta,i трактуется как объемное среднее в конечно-объемной аппроксимации. F_f — вектор плотности потока, dot n_f — его нормальная компонента, S_f — площадь грани. Справа приведена размерная невязка энергии принятой одномерной модели при постоянном термодинамическом давлении и A=const, дополненная q_v. Для 1D: |V|=A dz, F_E=(Gh/A)e_z; положительная правая нормаль и отрицательная левая дают разность Phi справа минус Phi слева. R_j обозначает невязку полного баланса объема, введенную на предыдущем слайде; r_j=R_j/(A dz). G — массовый расход, h — удельная энтальпия, rho — плотность. В реальном коде невязки разных уравнений безразмерны, дополнительно нормируются и взвешиваются. Правая формула не является всей многокомпонентной функцией потерь PINN. В статье прямо указано, что strictly discrete flux cancellation is not fully enforced. Это не означает, что потоки всегда различаются. Код работы: Supercritical_stability_PINN/filonenko_kirillov_20261004/K20_N1p5/full_momentum.py, transport_face_fluxes; notebook pinn_v13_cold_iapws95.ipynb, P_DEG=2, P_CONV=0, UPWIND=True. Центральный МНК оценивает Gtilde для выбора донора, окончательные Gf и Ghf берутся из ближайшего наветренного узла. Общие массивы гранных потоков используются в разностях соседних элементов. Строгое сокращение внутренних потоков не означает нулевого глобального дефекта при ненулевых невязках PINN. Эти особенности описывают реализацию, без утверждения их самостоятельной научной новизны.');
await(await PresentationFile.exportPptx(p)).save(new URL('replacement-slides.pptx',dir).pathname);
const png=await s.export({format:'png',scale:1.5});
await fs.writeFile(new URL('body-1.png',dir),new Uint8Array(await png.arrayBuffer()));
