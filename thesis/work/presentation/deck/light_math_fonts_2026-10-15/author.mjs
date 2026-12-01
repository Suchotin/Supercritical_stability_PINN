import fs from 'node:fs/promises';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
const p=Presentation.create({slideSize:{width:1280,height:720}});
const s=p.slides.add();
const shape=s.shapes.add({geometry:'textbox',name:'math-font-style',position:{left:50,top:50,width:500,height:100},fill:'none',line:{fill:'none',width:0}});
shape.text=[{latex:'x',displayMode:'block'}];
shape.text.style={typeface:'STIX Two Math',fontSize:20,color:'#262626',autoFit:'none',wrap:'none'};
await(await PresentationFile.exportPptx(p)).save(new URL('font-style.pptx',import.meta.url).pathname);
