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
rich('shared-flux-explanation',68,433,615,52,['Общий поток входит в невязки соседних объёмов ',{text:'с противоположными знаками',blue:true},'.'],13);
await formula('eq_res_sum',89,487,15);
rich('global-defect',68,570,620,76,[{text:'Дефект общего баланса энергии',blue:true},' равен сумме локальных невязок. Для массы справедливо аналогичное равенство.'],12);

// A. Finite-volume topology. Only the shared interface flux is shown.
text('a-heading',720,132,216,28,'а) Конечные объёмы',12,{align:'center'});
shape('cell-i-fill','rect',784,225,64,64,'#E0E0E0','#999999',.6);
shape('cell-j-fill','rect',848,225,64,64,'#F1F1F1','#999999',.6);
for(let k=0;k<=3;k++){
  line(`grid-v-${k}`,720+64*k,161,720+64*k,353,'#999999',.75);
  line(`grid-h-${k}`,720,161+64*k,912,161+64*k,'#999999',.75);
}
line('shared-face-f',848,225,848,289,INK,1.6);
arrow('common-flux',826,243,872);
text('common-flux-label',870,221,44,24,'Φf',15,{font:'Times New Roman',italic:true,color:INK});
text('face-f-label',837,293,28,24,'f',14,{font:'Times New Roman',italic:true,color:INK,align:'center'});
dot('volume-i',816,257);dot('volume-j',880,257);
text('Vi',799,264,36,25,'Vᵢ',15,{font:'Times New Roman',italic:true,color:INK,align:'center'});
text('Vj',863,264,36,25,'Vⱼ',15,{font:'Times New Roman',italic:true,color:INK,align:'center'});
text('flux-contributions',719,363,221,30,'в Rᵢ: +Φf     в Rⱼ: −Φf',13,{font:'Times New Roman',color:INK,align:'center'});
text('energy-flux-definition',710,386,242,21,'Φf = Gf hf — поток энергии',10.5,{font:'Times New Roman',color:INK,align:'center'});

// B. Meshless virtual volumes. Arrows represent normals, not opposing physical fluxes.
text('b-heading',982,132,252,28,'б) Виртуальные объёмы',12,{align:'center'});
const particles=[[994,180],[1041,168],[1090,183],[1143,171],[1208,184],[987,231],[1005,322],[1054,336],[1110,325],[1164,333],[1223,314],[1230,248]];
particles.forEach(([x,y],i)=>dot(`particle-${i}`,x,y,2.3,'#999999'));
shape('virtual-volume-i','rect',1008,214,64,64,'#E0E0E0',INK,1,'dashed');
shape('virtual-volume-j','rect',1137,223,64,64,'#F1F1F1','#666666',1,'dashed');
dot('particle-i',1040,246);dot('particle-j',1169,255);
text('virtual-Vi',1023,252,34,25,'Vᵢ',15,{font:'Times New Roman',italic:true,color:INK,align:'center'});
text('virtual-Vj',1152,261,34,25,'Vⱼ',15,{font:'Times New Roman',italic:true,color:INK,align:'center'});
for(const [i,x,y] of [[0,1040,214],[1,1040,278],[2,1008,246],[3,1072,246],[4,1169,223],[5,1169,287],[6,1137,255],[7,1201,255]])dot(`face-center-${i}`,x,y,3,'#FFFFFF','#666666');
arrow('outward-normal-i',1076,246,1101);
arrow('outward-normal-j',1133,255,1108);
text('face-i-label',1062,196,30,24,'fᵢ',13,{font:'Times New Roman',italic:true,color:INK});
text('face-j-label',1127,204,30,24,'fⱼ',13,{font:'Times New Roman',italic:true,color:INK});
text('normal-i-label',1077,220,39,24,'nᵢ',14,{font:'Times New Roman',italic:true,color:INK});
text('normal-j-label',1103,263,39,24,'nⱼ',14,{font:'Times New Roman',italic:true,color:INK});
text('normals-caption',990,352,242,23,'nᵢ, nⱼ — внешние нормали',10.5,{align:'center'});
text('diagram-legend',978,378,264,22,'● частицы   ○ центры граней',10.5,{align:'center'});
text('diagram-caption',713,406,526,47,'Рисунок 9 — а: общая грань f; б: разные грани fᵢ и fⱼ\n(схема по описанию Zhang и др., 2026)',10.5,{align:'center'});

rich('lsfvp-heading',711,462,532,26,[{text:'LSFVP-PINN',blue:true,bold:true},': баланс вокруг частицы'],13);
text('source-free-note',711,493,532,23,'Для закона сохранения без источника:',11.5);
await formula('eq_res_lsfvp',0,518,14,978);
text('lsfvp-flux-explanation',711,594,528,60,'Потоки восстанавливаются в центрах граней методом наименьших квадратов. Их попарное сокращение не гарантировано.',11.5);
rich('this-work',711,654,528,41,[{text:'В работе',blue:true,bold:true},': общие потоки через грани, как в методе конечных объёмов.'],11.5);

s.speakerNotes.textFrame.setText('Источник сравнения: Z. Zhang, X. Liu, S. Chen. LSMPS-PINN and LSFVP-PINN: Complementary meshless operator learning strategies for solving partial differential equations. Engineering Analysis with Boundary Elements 187 (2026), 106747. https://doi.org/10.1016/j.enganabound.2026.106747. Раздел 2.2: восстановление потоков в центрах граней и отсутствие строго обеспеченного попарного сокращения из-за бессеточной топологии. Рисунок является собственной схемой по описанию метода. Для левой части использованы балансы принятой одномерной модели канала при постоянном термодинамическом давлении. В невязках энергии знаки +Φf и −Φf соответствуют одному потоку через общую грань. Стрелки nᵢ и nⱼ справа обозначают внешние нормали к разным граням. Поточечная невязка имеет размерность Вт/м³, конечно-объёмная — Вт; сравнивать их численные значения без нормировки нельзя. Точное сокращение внутренних потоков не означает нулевую сумму обучаемых невязок.');
await(await PresentationFile.exportPptx(p)).save(new URL('./replacement-slide.pptx',dir).pathname);
const png=await s.export({format:'png',scale:1.5});
await fs.writeFile(new URL('./replacement-slide.png',dir),new Uint8Array(await png.arrayBuffer()));
const layout=await s.export({format:'layout'});
await fs.writeFile(new URL('./replacement-slide.layout.json',dir),await layout.text());
console.log('Slide content authored with Artifact Tool');
