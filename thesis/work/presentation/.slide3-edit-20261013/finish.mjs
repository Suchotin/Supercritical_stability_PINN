import fs from 'node:fs/promises';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import JSZip from 'jszip';
import { FileBlob, PresentationFile } from '@oai/artifact-tool';
const root='/Users/suchotin/pinn/thesis/work/presentation';
const build=path.join(root,'.slide3-edit-20261013');
const source=path.join(root,'Prezentatsiya_VKR.pptx');
const candidate=path.join(build,'candidate.pptx');
const final=path.join(root,'output','Prezentatsiya_VKR_слайд3_мягче_2026-10-13.pptx');
const python='/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3';
const tools='/Users/suchotin/.codex/plugins/cache/openai-primary-runtime/presentations/26.909.12148/skills/presentations/container_tools';
const checks={};
for(const [label,script,args] of [
 ['source_chart_limitation','native_quantitative_chart_gate.py',[source,'--expected-chart-slides','7']],
 ['package_integrity','inspect_presentation_package_integrity.py',[candidate]],
 ['layout','inspect_presentation_layout_geometry.py',[candidate,'--expected-slide-size-emu','12192000,6858000']],
]){
 const result=spawnSync(python,[path.join(tools,script),...args],{encoding:'utf8'});
 checks[label]={exitCode:result.status,stdout:result.stdout,stderr:result.stderr};
 if(label!=='source_chart_limitation'&&result.status!==0) throw new Error(label+' failed: '+result.stdout+result.stderr);
}
checks.fullFinalization={passed:false,reason:'Pre-existing charts on slide 7 link to an unavailable external workbook; preserve source charts because only slide 3 text was requested.'};
await fs.copyFile(candidate,final,fs.constants.COPYFILE_EXCL);
const a=await JSZip.loadAsync(await fs.readFile(source));
const b=await JSZip.loadAsync(await fs.readFile(final));
const changed=[];
for(const n of Object.keys(a.files).filter(n=>!a.files[n].dir)){
 if(!(await a.file(n).async('nodebuffer')).equals(await b.file(n).async('nodebuffer'))) changed.push(n);
}
if(changed.join()!=='ppt/slides/slide3.xml') throw new Error('Unexpected final changes');
checks.changedParts=changed;
await fs.writeFile(path.join(build,'scoped-validation.json'),JSON.stringify(checks,null,2));
const presentation=await PresentationFile.importPptx(await FileBlob.load(final));
const snapshot=await presentation.inspect({kind:'slide',maxChars:10000});
const slides=snapshot.ndjson.split('\n').filter(Boolean).map(x=>JSON.parse(x)).filter(r=>r.kind==='slide');
await Promise.all(slides.map(async record=>{
 const slide=presentation.resolve(record.id);
 const png=await slide.export({format:'png',scale:1});
 await fs.writeFile(path.join(build,'final-slide-'+record.slide+'.png'),new Uint8Array(await png.arrayBuffer()));
}));
console.log('Final deck:',final);
console.log('Slide count:',slides.length);
console.log('Only changed part:',changed[0]);
console.log('Package and layout passed; unchanged chart limitation recorded.');
