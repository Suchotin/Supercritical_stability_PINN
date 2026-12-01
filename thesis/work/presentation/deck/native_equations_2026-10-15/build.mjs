import fs from 'node:fs/promises';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
const root=new URL('./',import.meta.url);
const equations=JSON.parse(await fs.readFile(new URL('build_input.json',root),'utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}});
for(let i=0;i<16;i++)p.slides.add();
for(const x of equations){
 const s=p.slides.getItem(x.slide_number-1);
 const [left,top,width,height]=x.box;
 const o=s.shapes.add({geometry:'textbox',name:x.name,position:{left,top,width,height},fill:'none',line:{fill:'none',width:0}});
 o.text=[{latex:'x',displayMode:'block'}];
 o.text.style={typeface:'Cambria Math',fontSize:x.font_px,color:'#262626',verticalAlignment:'middle',autoFit:'none',wrap:'none',insets:{left:0,right:0,top:0,bottom:0}};
}
const s=p.slides.getItem(9);
const title=s.shapes.add({geometry:'textbox',name:'face_heading_new',position:{left:57.6,top:306,width:633.6,height:28},fill:'none',line:{fill:'none',width:0}});
title.text='Потоки и энтальпии на гранях:';title.text.style={typeface:'Montserrat',fontSize:19.2,color:'#0055BB',verticalAlignment:'middle',autoFit:'none',insets:{left:0,right:0,top:0,bottom:0}};
await (await PresentationFile.exportPptx(p)).save(new URL('native-containers.pptx',root).pathname);
console.log('Authored 25 native equation containers and heading');
