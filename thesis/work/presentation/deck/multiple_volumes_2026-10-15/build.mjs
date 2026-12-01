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
heading('volumes-heading',68,132,650,'1. Объёмы вокруг частиц и окрестность МНК');
s.images.add({blob:new Uint8Array(await fs.readFile(new URL('assets/multiple_volumes.png',dir))),contentType:'image/png',alt:'Условная одномерная схема шести виртуальных объёмов вокруг частиц вдоль координаты z. В центре выделена общая геометрическая грань f двух объёмов V_i и V_(i+1). Показаны её вклады +Phi_f^(i) и -Phi_f^(i+1) в два баланса; равенство этих величин не утверждается и не опровергается схемой. Над объёмами показаны значения сети u_theta,k, полином Type-B и окрестность радиуса r_e вокруг точки грани z_f. Это иллюстрация условий согласования, не опубликованная геометрия объёмов Zhang.',fit:'contain',position:{left:68,top:165,width:650,height:315}});
text('geometry-caption',68,483,650,36,'Рисунок 11 — Объёмы вокруг частиц (условная схема).\nГеометрия объёмов в статье не уточняется.',10.4);
heading('type-b-heading',68,526,650,'2. Type-B: локальная аппроксимация');
await eq('polynomial',75,561,15.2,640);
await eq('fit',75,615,14.3,640);
text('reconstruction-definitions',68,684,650,31,'uθ,k — значение сети; a — коэффициенты полинома.\nΛf — частицы в радиусе re; ωfk — веса МНК; rs — масштаб координаты.',9.6);

heading('balance-heading',758,132,470,'3. Поток и невязка баланса');
await eq('estimates',765,176,15,455);
await eq('flux',765,244,14.7,455);
text('flux-definitions',758,290,470,38,'Φf — поток через сечение A; ν — коэффициент диффузии\nв приведённом примере.',10.2);
await eq('residual',765,337,15,455);
await eq('loss',765,397,15,455);
text('residual-definitions',758,480,470,54,'rᵢ — невязка баланса объёма Vᵢ; sᵢ — источник.\nΦi,+ и Φi,− — потоки на правой и левой гранях.\nNr — число оценок невязки в пространстве и времени.',10.2);

heading('conservation-heading',758,548,470,'Условие сокращения внутренних потоков');
await eq('cancellation',765,584,14,455);
text('conservation-text',758,627,470,60,'МКО использует единый поток на общей грани.\nДля LSFVP авторы не гарантируют строгое\nсокращение внутренних потоков.',11.1);
text('source',758,695,470,18,'Zhang и др., 2026, разд. 2.3, 3.2.',9.8);
s.speakerNotes.textFrame.setText(`Слайд описывает исходный LSFVP-PINN и условие согласования соседних балансов, а не собственный донорный оператор для канала. Источник: Zhen Zhang, Xiaoxing Liu, Shunhua Chen. LSMPS-PINN and LSFVP-PINN: Complementary meshless operator learning strategies for solving partial differential equations. Engineering Analysis with Boundary Elements 187 (2026), 106747. DOI https://doi.org/10.1016/j.enganabound.2026.106747. Локальный источник: thesis/sources/S02_Zhang_2026_LSMPS_LSFVP_PINN.pdf, разделы 2.3.1, 2.3.2, 3.2.3.
В разделе 2.3 авторы вводят виртуальные объёмы вокруг частиц и вычисляют поток в центрах граней методом Type-B LSMPS. Конкретный алгоритм построения объёмов и отождествления граней не приведён. В разделе 3.2.3 авторы возмущают внутренние частицы и говорят об искажении контрольных объёмов, но не задают геометрическую процедуру. На рисунке показана наша условная одномерная конструкция из шести соседних интервалов. Она иллюстрирует несколько объёмов вдоль канала и то, какие вклады нужно согласовать, а не воспроизводит неопубликованную геометрию статьи.
Радиус r_e задаёт окрестность точки грани z_f для МНК и не определяет ширину виртуального объёма. Полином p_f построен по значениям сети в этой окрестности. Чёрные точки показывают значения u_theta,k, синяя кривая — локальную квадратичную аппроксимацию, полый кружок — значение в точке грани. Форма кривой условная и не является результатом задачи канала или численными данными статьи. Параметр r_s нормирует координату, omega_fk=(1-|z_k-z_f|/r_e)^2 внутри окрестности; a0,a1,a2 — коэффициенты полинома. Theta — параметры нейронной сети, k — индекс частицы.
Реконструированное значение и производная определяют физический поток. Диффузионный пример Phi=A F=-A nu du/dz приведён для иллюстрации исходной статьи; он не означает включение продольной теплопроводности в модель канала ВКР. Поток Phi здесь скалярный и ориентирован вдоль положительной оси z. В одномерном балансе Phi_(i,+) — поток на правой грани, Phi_(i,-) — на левой; знаки в дивергенции плюс и минус соответственно. На выделенной общей грани Phi_f^(i)=Phi_(i,+), Phi_f^(i+1)=Phi_(i+1,-). Стрелки-связи под объёмами указывают вклады в два уравнения, не направление движения теплоносителя. Для сокращения нужен один и тот же поток с противоположными знаками. Если обе реконструкции выполнены в одной точке с одинаковыми данными, соседями, весами и базисом, Type-B даёт одинаковый результат. Повторное вычисление само по себе не создаёт ошибки.
В статье после формулы физического функционала авторы отмечают, что строгое дискретное сокращение потоков не обеспечено полностью из-за бессеточной топологии. Статья не устанавливает, что соседние потоки обязательно различаются, что МНК принципиально неконсервативен или что восстановленные потоки физически неверны. Слайд сохраняет именно это ограниченное утверждение. При едином потоке на общей грани МНК может входить в консервативный оператор.
Невязка на слайде — одномерная специализация баланса с добавленным общим источником для уравнения du/dt+div F=s. В общей формуле статьи источник опущен; в её тестовых задачах источники встречаются. s_i — источник на единицу объёма, u_theta,i — приближение среднего значения u в виртуальном объёме по сети в его центральной частице. N_r — число пространственно-временных оценок. В задаче энергии канала u=rho h, Phi=Gh, |V|=A Delta z, s=q_v. Для ненулевых невязок даже точное сокращение внутренних потоков не гарантирует нулевой глобальный дефект баланса; он равен сумме объёмных невязок с весами |V_i|.`);
await(await PresentationFile.exportPptx(p)).save(new URL('replacement.pptx',dir).pathname);
const preview=await s.export({format:'png',scale:1.5});
await fs.writeFile(new URL('replacement-preview.png',dir),new Uint8Array(await preview.arrayBuffer()));
console.log('Replacement slide authored');
