import fs from 'node:fs/promises';
import {Presentation,PresentationFile,mathFromMathMl} from '@oai/artifact-tool';
const html=await fs.readFile(new URL('mathml_proof.html',import.meta.url),'utf8');
const mathmls=JSON.parse(await fs.readFile(new URL('clean-mathml.json',import.meta.url),'utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}}),s=p.slides.add();s.background.fill='#FFFFFF';
for(let i=0;i<mathmls.length;i++) {
const o=s.shapes.add({geometry:'textbox',name:'native-math-'+i,position:{left:60,top:50+i*180,width:1160,height:160},fill:'none',line:{fill:'none',width:0}});
const m=mathFromMathMl({mathml:mathmls[i],displayMode:'block'});function fix(n){if(!n||typeof n!=='object')return;if(n.nary&&!n.nary.body)n.nary.body={token:{text:'',kind:4}};if(n.matrix&&!n.matrix.columns)n.matrix.columns=Array.from({length:Math.max(...n.matrix.rows.map(r=>r.cells.length))},()=>({justification:2}));for(const v of Object.values(n))if(Array.isArray(v))v.forEach(fix);else fix(v);}fix(m);o.text=[{math:m}];o.text.style={typeface:'Cambria Math',fontSize:27,color:'#0055BB',verticalAlignment:'middle',autoFit:'none',wrap:'none',insets:{left:0,right:0,top:0,bottom:0}};
}
await(await PresentationFile.exportPptx(p)).save(new URL('proof_mathml.pptx',import.meta.url).pathname);
await fs.writeFile(new URL('proof_mathml.png',import.meta.url),new Uint8Array(await (await p.export({slide:s,format:'png',scale:1.5})).arrayBuffer()));
