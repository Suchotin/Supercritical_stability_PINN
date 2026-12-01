import fs from 'node:fs/promises';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
const root=new URL('./',import.meta.url);
const dims=JSON.parse(await fs.readFile(new URL('assets/sizes.json',root),'utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}});
const s=p.slides.add();s.background.fill='#FFFFFF';
const BLUE='#0055BB',GRAY='#404040';
function text(name,x,y,w,h,value,pt=12,{color=GRAY,bold=false}={}){
 const o=s.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 o.text=value;o.text.style={typeface:'Montserrat',fontSize:pt*4/3,color,bold,alignment:'left',verticalAlignment:'top',autoFit:'none',wrap:'square',insets:{left:0,right:0,top:0,bottom:0}};
 return o;
}
const heading=(name,x,y,w,value,pt=15)=>text(name,x,y,w,28,value,pt,{color:BLUE,bold:true});
async function eq(name,x,y,pt,maxW){
 let [wi,hi]=dims[name],w=wi*96*pt/12,h=hi*96*pt/12;
 if(maxW&&w>maxW){h*=maxW/w;w=maxW;}
 s.images.add({blob:new Uint8Array(await fs.readFile(new URL('assets/eq_'+name+'.png',root))),contentType:'image/png',
 alt:await fs.readFile(new URL('assets/eq_'+name+'.tex',root),'utf8'),fit:'contain',position:{left:x,top:y,width:w,height:h}});
 console.log(name,w.toFixed(1),h.toFixed(1));
}
heading('vanilla-heading',68,132,790,'Vanilla PINN: поточечная невязка');
heading('loss-heading',820,132,385,'Физическая часть функции потерь',12.4);
await eq('point',75,171,18,620);
await eq('loss',820,166,17.5,385);
text('vanilla-explanation',68,252,1140,48,'Производные сети вычисляются автоматическим дифференцированием в точках коллокации.\nМалость невязки в этих точках сама по себе не гарантирует выполнения интегрального баланса.',12.4);

heading('cpinn-heading',68,325,535,'cPINN: согласование потоков');
text('cpinn-description',68,365,535,68,'Для каждой подобласти обучается отдельная сеть.\nВнутри — поточечная невязка; на интерфейсе —\nштраф за рассогласование потоков по нормали:',12.1);
await eq('interface',83,440,18,510);
text('interface-definitions',68,490,535,42,'a, b — соседние подобласти; n — одна выбранная\nнормаль к их общему интерфейсу.',10.7);
text('cpinn-average',68,544,535,48,'В исходной реализации также согласуются значения\nрешения через их среднее на интерфейсе.',11.6);

heading('lsfvp-heading',675,325,535,'LSFVP-PINN: баланс объёма');
await eq('volume',680,366,16.9,530);
text('source-adaptation',675,448,535,22,'Запись для закона сохранения с объёмным источником qᵢ.',10.4);
heading('type-b-heading',675,485,535,'Type-B LSMPS: реконструкция на гранях',12.8);
text('type-b-explanation',675,516,535,49,'Взвешенный МНК восстанавливает по соседним значениям\nсети величины и производные, необходимые для потока Ff.',11.5);
text('lsfvp-caveat',675,576,535,35,'Авторы не гарантируют строгого попарного\nсокращения внутренних потоков.',10.5);

text('motivation',68,619,1140,30,'Для модели канала: невязки балансов с потоками через грани контрольных объёмов.',13,{color:BLUE,bold:true});
text('common-definitions',68,654,535,43,'uθ — поле сети; Fθ — плотность потока по полю сети.\nrᵢ — невязка; Nr — число её пространственно-временных оценок.\nq — объёмный источник; qᵢ — его среднее по Vᵢ.',9.4);
text('volume-definitions',675,654,535,43,'uθ,i — значение сети в частице i; Vᵢ — контрольный объём.\nFf — плотность потока; Sf — площадь грани; ∂Vᵢ — граница объёма.\nnf — внешняя единичная нормаль; θ — параметры сети.',9.4);
text('source-cpinn',68,702,535,14,'Jagtap и др., 2020, разд. 3.1.',8.7);
text('source-lsfvp',675,702,535,14,'Zhang и др., 2026, разд. 2.1, 2.3.',8.7);
s.speakerNotes.textFrame.setText(await fs.readFile(new URL('notes.txt',root),'utf8'));
await(await PresentationFile.exportPptx(p)).save(new URL('replacement.pptx',root).pathname);
const preview=await s.export({format:'png',scale:1.5});
await fs.writeFile(new URL('replacement-preview.png',root),new Uint8Array(await preview.arrayBuffer()));
