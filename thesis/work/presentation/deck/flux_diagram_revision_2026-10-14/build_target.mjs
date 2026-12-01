import fs from 'node:fs/promises';
import {Presentation, PresentationFile} from '@oai/artifact-tool';

const dir=new URL('./',import.meta.url);
const dims=JSON.parse(await fs.readFile(new URL('assets/sizes.json',dir),'utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}});
const s=p.slides.add();
s.background.fill='#FFFFFF';
const BLUE='#0055BB', GRAY='#404040', INK='#1E1E1E';

function text(name,x,y,w,h,value,pt=12,{color=GRAY,bold=false,font='Montserrat',align='left',italic=false}={}){
  const o=s.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
  o.text=value;
  o.text.style={typeface:font,fontSize:pt*4/3,color,bold,italic,alignment:align,verticalAlignment:'top',autoFit:'none',wrap:'square',insets:{left:0,right:0,top:0,bottom:0}};
  return o;
}
function rich(name,x,y,w,h,parts,pt=14){
  const o=text(name,x,y,w,h,'',pt);
  o.text=[parts.map(part=>typeof part==='string'?part:{run:part.text,textStyle:{color:part.blue?BLUE:GRAY,bold:!!part.bold,italic:!!part.italic,typeface:'Montserrat',fontSize:`${pt}pt`}})];
  return o;
}
async function formula(name,x,y,pt,center=null){
  const [iw,ih]=dims[name];
  const width=iw*96*pt/12,height=ih*96*pt/12;
  if(center!==null)x=center-width/2;
  s.images.add({blob:new Uint8Array(await fs.readFile(new URL(`assets/${name}.png`,dir))),contentType:'image/png',alt:name,fit:'contain',position:{left:x,top:y,width,height}});
  return y+height;
}
function shape(name,geometry,x,y,w,h,fill='none',stroke=INK,width=1,style='solid'){
  return s.shapes.add({geometry,name,position:{left:x,top:y,width:w,height:h},fill,line:{fill:stroke,width,style}});
}
function line(name,x1,y1,x2,y2,color=INK,width=1,style='solid'){
  return shape(name,'line',Math.min(x1,x2),Math.min(y1,y2),Math.abs(x2-x1),Math.abs(y2-y1),'none',color,width,style);
}
function dot(name,x,y,r=3,fill=INK,stroke=fill){return shape(name,'ellipse',x-r,y-r,2*r,2*r,fill,stroke,.75);}
function arrow(name,x1,y,x2,color=INK){
  line(`${name}-shaft`,x1,y,x2,y,color,1.3);
  const right=x2>x1, x=right?x2-6:x2;
  s.shapes.add({geometry:'custom',name:`${name}-head`,position:{left:x,top:y-3,width:6,height:6},fill:color,line:{fill:color,width:0},customPaths:[{width:6,height:6,commands:[{moveTo:{x:right?6:0,y:3}},{lineTo:{x:right?0:6,y:0}},{lineTo:{x:right?0:6,y:6}},{close:{}}]}]});
}

// The original title, master artwork and page marker are retained during assembly.
rich('point-heading',68,129,618,30,[{text:'Поточечная невязка',blue:true,bold:true},' (PINN) в точке ',{text:'zᵢ',italic:true}],14);
await formula('eq_res_point',89,166,16);
text('point-explanation',68,232,620,49,'Малость невязки в точках коллокации не гарантирует выполнения баланса между ними.',12);

rich('fv-heading',68,292,618,30,[{text:'Конечно-объёмная невязка',blue:true,bold:true},' для объёма ',{text:'j',italic:true}],14);
await formula('eq_res_fv',89,333,15);
await formula('eq_source',89,386,12);
rich('shared-flux-explanation',68,433,615,52,['Поток определяется по противопоточной схеме и входит в соседние балансы ',{text:'с противоположными знаками',blue:true},'.'],13);
await formula('eq_res_sum',89,487,15);
rich('global-defect',68,570,620,76,[{text:'Дефект общего баланса энергии',blue:true},' равен сумме локальных невязок. Для массы справедливо аналогичное равенство.'],12);

// The diagram was completed and visually checked as a standalone asset first.
s.images.add({blob:new Uint8Array(await fs.readFile(new URL('./flux_comparison.png',dir))),contentType:'image/png',alt:'Общая грань и единый поток энергии; локальные виртуальные объёмы LSFVP-PINN. На рисунке расшифрованы R_i, R_j, Φ_f, G_f, h_f и условные обозначения.',fit:'contain',position:{left:712,top:126,width:530,height:335.4}});
text('diagram-caption',710,466,532,34,'Рисунок 9 — Формирование потоков на гранях.\nСхема б — по описанию Zhang и др. (2026)',10,{align:'center'});
rich('lsfvp-heading',711,510,532,26,[{text:'LSFVP-PINN',blue:true,bold:true},': баланс вокруг частицы'],13);
text('source-free-note',711,539,532,23,'Для закона сохранения без источника:',11.5);
await formula('eq_res_lsfvp',0,562,14,978);
text('lsfvp-flux-explanation',711,644,528,45,'Потоки в центрах граней восстанавливаются методом наименьших квадратов.',11.5);

s.speakerNotes.textFrame.setText('Источник сравнения: Z. Zhang, X. Liu, S. Chen. LSMPS-PINN and LSFVP-PINN: Complementary meshless operator learning strategies for solving partial differential equations. Engineering Analysis with Boundary Elements 187 (2026), 106747. https://doi.org/10.1016/j.enganabound.2026.106747. Раздел 2.2: восстановление потоков в центрах граней и отсутствие строго обеспеченного попарного сокращения из-за бессеточной топологии. Рисунок является собственной схемой по описанию метода. Для левой части использованы балансы принятой одномерной модели канала при постоянном термодинамическом давлении. В невязках энергии знаки +Φf и −Φf соответствуют одному потоку через общую грань. На схеме б выделены различные грани f_i и f_j. Стрелки физических потоков между этими отдельными гранями не изображены. R_i и R_j — невязки баланса энергии контрольных объёмов i и j, Вт. Общие потоки присутствуют в одномерной реализации независимо от выбора центральной или противопоточной аппроксимации. Поточечная невязка имеет размерность Вт/м³, конечно-объёмная — Вт; сравнивать их численные значения без нормировки нельзя. Точное сокращение внутренних потоков не означает нулевую сумму обучаемых невязок.');
await(await PresentationFile.exportPptx(p)).save(new URL('./replacement-slide.pptx',dir).pathname);
const png=await s.export({format:'png',scale:1.5});
await fs.writeFile(new URL('./replacement-slide.png',dir),new Uint8Array(await png.arrayBuffer()));
const layout=await s.export({format:'layout'});
await fs.writeFile(new URL('./replacement-slide.layout.json',dir),await layout.text());
console.log('Slide content authored with Artifact Tool');
