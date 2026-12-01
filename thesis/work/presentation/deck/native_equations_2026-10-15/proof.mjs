import fs from 'node:fs/promises';
import {Presentation,PresentationFile,mathFromLatex,mathToMathMl} from '@oai/artifact-tool';
const p=Presentation.create({slideSize:{width:1280,height:720}}),s=p.slides.add();s.background.fill='#FFFFFF';
const forms=[String.raw`G_{j-\frac12}=G_{j-1},\quad h_{j-\frac12}=h_{j-1},\quad G_{j+\frac12}=G_j,\quad h_{j+\frac12}=h_j`,String.raw`A\Delta z\frac{d(\rho_j h_j)}{dt}+G_{j+\frac12}h_{j+\frac12}-G_{j-\frac12}h_{j-\frac12}=q_vA\Delta z`,String.raw`\mathbf U=\begin{pmatrix}h_1\\ h_N\\ I\end{pmatrix},\quad\sum_{j=1}^{N}\rho_j=\int_0^L\rho(z)\,dz`];
for (let i=0;i<forms.length;i++) {const o=s.shapes.add({geometry:'textbox',name:'math-'+i,position:{left:60,top:50+i*180,width:1160,height:160},fill:'none',line:{fill:'none',width:0}});o.text=[{latex:forms[i],displayMode:'block'}];o.text.style={typeface:'Cambria Math',fontSize:27,color:'#0055BB',verticalAlignment:'middle',autoFit:'none',wrap:'none',insets:{left:0,right:0,top:0,bottom:0}};}
await(await PresentationFile.exportPptx(p)).save(new URL('proof.pptx',import.meta.url).pathname);
await fs.writeFile(new URL('proof.png',import.meta.url),new Uint8Array(await (await p.export({slide:s,format:'png',scale:1.5})).arrayBuffer()));
for(let i=0;i<forms.length;i++)await fs.writeFile(new URL('formula'+i+'.mathml',import.meta.url),mathToMathMl(mathFromLatex({latex:forms[i],displayMode:'block'})));
