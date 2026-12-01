import fs from 'node:fs/promises';
import{Presentation,PresentationFile}from'@oai/artifact-tool';
const p=Presentation.create({slideSize:{width:1280,height:720}});
for(let i=0;i<4;i++) {const s=p.slides.add();s.background.fill='#FFFFFF';const o=s.shapes.add({geometry:'textbox',name:'testmath',position:{left:60,top:100,width:1160,height:520},fill:'none',line:{fill:'none',width:0}});o.text=[{latex:'x',displayMode:'block'}];o.text.style={typeface:'Cambria Math',fontSize:30,color:'#0055BB',verticalAlignment:'middle',autoFit:'none',wrap:'none',insets:{left:0,right:0,top:0,bottom:0}};}
await(await PresentationFile.exportPptx(p)).save(new URL('complex-base.pptx',import.meta.url).pathname);
