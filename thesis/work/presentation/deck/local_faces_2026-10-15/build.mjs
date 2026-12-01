import fs from 'node:fs/promises';
import {Presentation, PresentationFile} from '@oai/artifact-tool';
const dir=new URL('./',import.meta.url);
const dims=JSON.parse(await fs.readFile(new URL('assets/sizes.json',dir),'utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}});
const s=p.slides.add();s.background.fill='#FFFFFF';
const BLUE='#0055BB',GRAY='#404040';
function text(name,x,y,w,h,value,pt=12,{color=GRAY,bold=false}={}){
 const o=s.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 o.text=value;o.text.style={typeface:'Montserrat',fontSize:pt*4/3,color,bold,alignment:'left',verticalAlignment:'top',autoFit:'none',wrap:'square',insets:{left:0,right:0,top:0,bottom:0}};return o;
}
const heading=(name,x,y,w,value)=>text(name,x,y,w,30,value,14,{color:BLUE,bold:true});
async function eq(name,x,y,pt,maxW){
 let [wi,hi]=dims['eq_'+name],w=wi*96*pt/12,h=hi*96*pt/12;
 if(maxW&&w>maxW){h*=maxW/w;w=maxW;}
 s.images.add({blob:new Uint8Array(await fs.readFile(new URL(`assets/eq_${name}.png`,dir))),contentType:'image/png',alt:await fs.readFile(new URL(`assets/eq_${name}.tex`,dir),'utf8'),fit:'contain',position:{left:x,top:y,width:w,height:h}});
 console.log(name,w.toFixed(1),h.toFixed(1));
}
heading('volumes-heading',68,132,650,'1. Локальные объёмы и собственные грани');
s.images.add({blob:new Uint8Array(await fs.readFile(new URL('assets/multiple_volumes.png',dir))),contentType:'image/png',alt:'Условная схема трёх локальных виртуальных объёмов V_i, V_j, V_k около частиц вдоль z. Объёмы разнесены по вертикали для наглядности. Выделены собственные грани f_i и f_j двух объёмов; общая грань не изображена. Для каждой выбранной грани показаны точка реконструкции, окрестность радиуса r_e и локальный полином Type-B. Стрелки n_fi и n_fj показывают внешние нормали. Геометрия условная: статья не задаёт алгоритм построения и согласования граней.',fit:'contain',position:{left:68,top:165,width:650,height:315}});
text('geometry-caption',68,483,650,38,'Рисунок 11 — Выбранные грани локальных объёмов.\nСтрелки — внешние нормали. Геометрия условная.',10.4);
heading('type-b-heading',68,526,650,'2. Type-B: локальная аппроксимация');
await eq('polynomial',75,561,15.2,640);
await eq('fit',75,615,14.3,640);
text('reconstruction-definitions',68,684,650,31,'uθ,k — значение сети; a — коэффициенты полинома.\nΛf — частицы в радиусе re; ωfk — веса МНК; rs — масштаб координаты.',9.6);

heading('balance-heading',758,132,470,'3. Поток и невязка баланса');
await eq('estimates',765,176,15,455);
await eq('flux',765,244,14.7,455);
text('flux-definitions',758,290,470,38,'Ff — плотность потока;\nν — коэффициент диффузии в примере.',10.2);
await eq('residual',765,331,14.5,455);
await eq('loss',765,406,14.5,455);
text('residual-definitions',758,465,470,76,'rᵢ — невязка на единицу объёма; sᵢ — источник.\n|Vᵢ| — объём; ∂Vᵢ — его граница.\nnf — внешняя нормаль; Sf — площадь грани.\nNr — число пространственно-временных оценок.',10.2);

heading('conservation-heading',758,548,470,'Ограничение консервативности');
text('conservation-text',758,585,470,99,'В МКО общий поток входит в соседние балансы\nс противоположными знаками.\nВ LSFVP строгое сокращение внутренних\nпотоков не гарантируется. Построение\nи согласование граней в статье не уточняется.',10.8);
text('source',758,695,470,18,'Zhang и др., 2026, разд. 2.3, 3.2.',9.8);
s.speakerNotes.textFrame.setText(await fs.readFile(new URL('notes.txt',dir),'utf8'));
await(await PresentationFile.exportPptx(p)).save(new URL('replacement.pptx',dir).pathname);
const preview=await s.export({format:'png',scale:1.5});
await fs.writeFile(new URL('replacement-preview.png',dir),new Uint8Array(await preview.arrayBuffer()));
console.log('Replacement slide authored');
