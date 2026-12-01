import fs from 'node:fs/promises';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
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
async function eq(name,x,y,pt,maxW){let [wi,hi]=dims['eq_'+name],w=wi*96*pt/12,h=hi*96*pt/12;if(maxW&&w>maxW){h*=maxW/w;w=maxW;}
s.images.add({blob:new Uint8Array(await fs.readFile(new URL(`assets/eq_${name}.png`,dir))),contentType:'image/png',alt:await fs.readFile(new URL(`assets/eq_${name}.tex`,dir),'utf8'),fit:'contain',position:{left:x,top:y,width:w,height:h}});console.log(name,w.toFixed(1),h.toFixed(1));}
heading('reconstruction-heading',68,132,560,'1. Type-B: восстановление на грани');
s.images.add({blob:new Uint8Array(await fs.readFile(new URL('assets/reconstruction.png',dir))),contentType:'image/png',alt:'Одномерная схема Type-B. Прежняя принятая форма профиля с максимумом и спадом вправо. Синим показан полином МНК, чёрным значения сети. Окрестность радиуса r_e центрирована в грани z_f. Внизу отдельно выделен один виртуальный объём V_i вокруг частицы z_i; остальные объёмы не показаны.',fit:'contain',position:{left:68,top:162,width:560,height:306}});
text('figure-caption',68,472,560,23,'Рисунок 11 — Type-B в центре грани (схематично)',10.5);
await eq('polynomial',76,506,15.5,550);
await eq('fit',76,566,15.5,550);
text('reconstruction-definitions',68,643,570,54,'uθ,k — значение сети в частице zk; θ — параметры сети.\nΛf — соседи в радиусе re от zf; ωfk — веса МНК;\nrs — масштаб координаты; a — коэффициенты полинома.',10.4);
heading('flux-heading',680,132,550,'2. Вычисление потока');
text('flux-explanation',680,172,550,48,'Значения и производные на грани определяют полный поток. Например, для диффузии:',12);
await eq('diffusion',688,227,17,535);
text('diffusivity-definition',680,305,550,24,'ν — коэффициент диффузии.',11.3);
heading('residual-heading',680,343,550,'3. Невязка баланса и обучение');
await eq('residual',688,382,16,535);
await eq('loss',688,462,16,535);
text('residual-definitions',680,514,550,72,'rᵢ — невязка баланса на единицу объёма.\n|Vᵢ| — объём; ∂Vᵢ — его граница.\nFf — плотность потока; nf — внешняя единичная нормаль;\nSf — площадь грани; Nr — число оценок невязки.',10.9);
heading('conservation-heading',680,594,550,'Ограничение консервативности');
text('conservation-limitation',680,632,550,62,'В МКО общий поток сокращается в сумме соседних балансов. В LSFVP строгое сокращение внутренних потоков не обеспечено полностью.',11.5);
text('source',680,697,550,18,'Zhang и др., 2026, разд. 2.3, 3.2.',9.8);
s.speakerNotes.textFrame.setText(`Zhen Zhang, Xiaoxing Liu, Shunhua Chen. LSMPS-PINN and LSFVP-PINN: Complementary meshless operator learning strategies for solving partial differential equations. Engineering Analysis with Boundary Elements 187 (2026), 106747. DOI https://doi.org/10.1016/j.enganabound.2026.106747. Local source thesis/sources/S02_Zhang_2026_LSMPS_LSFVP_PINN.pdf. Section 2.3.1 defines control volumes V_i around fixed particles. Equations (20)–(25) define Type-B weighted least squares with the constant term in the basis. The 1D quadratic formulation shown is the specialization of that operator evaluated at the face centre z_f. Lambda_f = {k: |z_k-z_f|<r_e}; omega_fk = (1-|z_k-z_f|/r_e)^2. r_s is the coordinate normalization scale and is distinct from the support radius r_e. a=(a_0,a_1,a_2). u_theta,k is the network prediction at the k-th particle at fixed time. For fixed particle locations the weighted reconstruction operator is precomputable. The curve is a schematic illustration, retaining the shape of the user-approved profile, with arbitrary rescaled u; it is not a numerical result from Zhang and is not the channel mass flow G. Only one virtual control volume V_i is highlighted. Its simple 1D geometry is schematic: the paper does not specify in detail the construction of all virtual volumes, and the figure makes no assertion that they are separated, overlap, or form a common face partition. The neighborhood is centred at the reconstruction target, z_f. Type-B supplies values and derivatives needed to construct the full physical flux. The scalar diffusion example F=-nu grad u follows section 3.2 and illustrates why the derivative a_1/r_s enters the flux. It is not a heat-conduction model for the user's channel. The residual and physical loss are from section 2.3.2, equation (29), written with an introduced symbol r_i. N_r counts residual evaluations at the selected spatial and temporal positions. n_f is the outward unit normal of V_i; F_f is the flux vector and S_f is face area. The generic formula in the paper is source-free. Source terms can be included as -S_i; source terms already appear in the paper's tests and their absence in the displayed generic equation is not a limitation of the method. The authors state after equation (29): 'While strict discrete flux cancellation is not fully enforced due to the meshless topology'. Thus no claim is made that the method is unphysical, that adjacent fluxes always differ, or that local balances are absent. Standard FVM cancellation requires one common numerical flux on a shared face with opposite outward normals. Even when such cancellation is exact, nonzero PINN residuals leave a nonzero global balance defect. This slide describes the original LSFVP method, not the donor-flux implementation used for the user's channel.`);
await(await PresentationFile.exportPptx(p)).save(new URL('replacement.pptx',dir).pathname);
console.log('Replacement slide authored');
