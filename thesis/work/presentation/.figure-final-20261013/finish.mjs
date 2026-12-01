import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawnSync } from 'node:child_process';
import JSZip from 'jszip';
import { FileBlob, PresentationFile } from '@oai/artifact-tool';
const root='/Users/suchotin/pinn/thesis/work/presentation';
const build=path.join(root,'.figure-final-20261013');
const source=path.join(root,'Prezentatsiya_VKR.pptx');
const candidate=path.join(build,'candidate.pptx');
const final=path.join(root,'output','Prezentatsiya_VKR_рисунок_и_расшифровка_2026-10-13.pptx');
const preview=path.join(root,'output','figure_final_2026-10-13','slide_final.png');
const python='/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3';
const validators='/Users/suchotin/.codex/plugins/cache/openai-primary-runtime/presentations/26.909.12148/skills/presentations/container_tools';
const previous=JSON.parse(await fs.readFile(path.join(build,'changed-parts.json'),'utf8'));
if(crypto.createHash('sha256').update(await fs.readFile(source)).digest('hex')!==previous.sourceHash) throw new Error('User changed source; must rebase edit');
const checks={};
for(const [label,script,args] of [
 ['source_chart_limitation','native_quantitative_chart_gate.py',[source,'--expected-chart-slides','6']],
 ['package_integrity','inspect_presentation_package_integrity.py',[candidate]],
 ['layout','inspect_presentation_layout_geometry.py',[candidate,'--expected-slide-size-emu','12192000,6858000']],
]){
 const result=spawnSync(python,[path.join(validators,script),...args],{encoding:'utf8'});
 checks[label]={exitCode:result.status,stdout:result.stdout,stderr:result.stderr};
 if(label!=='source_chart_limitation'&&result.status!==0)throw new Error(label+' failed: '+result.stdout+result.stderr);
}
if(checks.source_chart_limitation.exitCode===0)throw new Error('Finalizer failure differs from baseline; investigate');
checks.fullFinalization={passed:false,reason:'Unchanged template charts on slide 6 refer to an external Excel workbook. Only the scientific picture and its editable caption on slide 2 were requested.'};
await fs.copyFile(candidate,final,fs.constants.COPYFILE_EXCL);
const a=await JSZip.loadAsync(await fs.readFile(source));
const b=await JSZip.loadAsync(await fs.readFile(final));
const changed=[];
for(const n of Object.keys(a.files).filter(n=>!a.files[n].dir)){
 if(!(await a.file(n).async('nodebuffer')).equals(await b.file(n).async('nodebuffer')))changed.push(n);
}
if(changed.length!==2||!changed.includes('ppt/slides/slide2.xml')||!changed.includes('ppt/media/image10.png'))throw new Error('Unexpected final changes');
checks.changedParts=changed;
await fs.writeFile(path.join(build,'scoped-validation.json'),JSON.stringify(checks,null,2));
const p=await PresentationFile.importPptx(await FileBlob.load(final));
const snap=await p.inspect({kind:'slide',maxChars:10000});
const slides=snap.ndjson.split('\n').filter(Boolean).map(JSON.parse).filter(r=>r.kind==='slide');
await Promise.all(slides.map(async r=>{
 const png=await p.resolve(r.id).export({format:'png',scale:1});
 await fs.writeFile(path.join(build,'final-slide-'+r.slide+'.png'),new Uint8Array(await png.arrayBuffer()));
}));
const r=slides.find(r=>r.slide===2);
const png=await p.resolve(r.id).export({format:'png',scale:1.5});
await fs.writeFile(preview,new Uint8Array(await png.arrayBuffer()));
console.log('Final:',final);
console.log('Final preview:',preview);
console.log('Rendered slides:',slides.length);
console.log('Only requested slide and picture changed.');
