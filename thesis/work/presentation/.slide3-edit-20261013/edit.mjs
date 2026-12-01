import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import JSZip from 'jszip';
import { FileBlob, PresentationFile } from '@oai/artifact-tool';
import { finalizePresentation } from '/Users/suchotin/.codex/plugins/cache/openai-primary-runtime/presentations/26.909.12148/skills/presentations/container_tools/artifact_tool_utils.mjs';

const workspaceDir='/Users/suchotin/pinn/thesis/work/presentation';
const buildDir=path.join(workspaceDir,'.slide3-edit-20261013');
const source=path.join(workspaceDir,'Prezentatsiya_VKR.pptx');
const candidatePath=path.join(buildDir,'candidate.pptx');
const finalPath=path.join(workspaceDir,'output','Prezentatsiya_VKR_слайд3_мягче_2026-10-13.pptx');
const skillDir='/Users/suchotin/.codex/plugins/cache/openai-primary-runtime/presentations/26.909.12148/skills/presentations';
const paras=[
  [['Расчёт устойчивости течения помогает обосновать выбор дросселирования на входе ТВС ВВЭР СКД. Ограниченность экспериментальных данных делает актуальным развитие дополнительных методов расчёта колебаний волн плотности (DWO).',false]],
  [['В работе разработан физически информированный нейросетевой метод расчёта возникновения и развития DWO ',false],['по уравнениям модели канала',true],[', без экспериментальных и расчётных данных при обучении. Последовательное обучение на временных окнах позволяет рассчитывать длительные переходные процессы. Сопоставление с численным решением той же модели позволило ',false],['оценить погрешность метода и определить его ограничения',true],['.',false]],
  [['Непрерывное представление полей расхода и энтальпии позволяет вычислять их значения и производные. Дальнейшее развитие метода может быть полезно для ',false],['исследования устойчивости течения',true],[' при различных условиях обогрева и гидравлических сопротивлениях.',false]],
];
const newText=paras.map(p=>p.map(r=>r[0]).join('')).join('\n');
if(/\d/.test(newText)) throw new Error('Unexpected digit in body text');
const sourceBytes=await fs.readFile(source);
const zip=await JSZip.loadAsync(sourceBytes);
const entry='ppt/slides/slide3.xml';
const xml=await zip.file(entry).async('string');
const shape=xml.match(/<p:sp>\s*<p:nvSpPr><p:cNvPr id="3" name="Текст 2"[\s\S]*?<\/p:sp>/)?.[0];
if(!shape) throw new Error('Original body shape not found');
const tx=shape.match(/<p:txBody>[\s\S]*?<\/p:txBody>/)?.[0];
const originalParas=[...tx.matchAll(/<a:p>[\s\S]*?<\/a:p>/g)].map(m=>m[0]);
if(originalParas.length!==3) throw new Error('Unexpected paragraph count');
const escape=s=>s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
const rewritten=paras.map((runs,i)=>{
  const pPr=originalParas[i].match(/<a:pPr[\s\S]*?<\/a:pPr>/)[0];
  const rPr=originalParas[i].match(/<a:rPr[\s\S]*?<\/a:rPr>/)[0];
  const end=originalParas[i].match(/<a:endParaRPr[\s\S]*?<\/a:endParaRPr>/)?.[0]??'';
  return '<a:p>'+pPr+runs.map(([t,blue])=>'<a:r>'+rPr.replace(/<a:srgbClr val="[^"]*"\/>/,'<a:srgbClr val="'+(blue?'0055BB':'404040')+'"/>')+'<a:t>'+escape(t)+'</a:t></a:r>').join('')+end+'</a:p>';
}).join('');
const newTx=tx.replace(/<a:p>[\s\S]*<\/a:p>/,rewritten);
zip.file(entry,xml.replace(shape,shape.replace(tx,newTx)));
await fs.writeFile(candidatePath,await zip.generateAsync({type:'nodebuffer',compression:'DEFLATE'}));
await fs.writeFile(path.join(buildDir,'slide3-text.txt'),newText);

const originalZip=await JSZip.loadAsync(sourceBytes);
const candidateZip=await JSZip.loadAsync(await fs.readFile(candidatePath));
const changed=[];
for(const name of Object.keys(originalZip.files).filter(n=>!originalZip.files[n].dir)){
  const before=await originalZip.file(name).async('nodebuffer');
  const after=await candidateZip.file(name).async('nodebuffer');
  if(!before.equals(after)) changed.push(name);
}
if(changed.length!==1||changed[0]!==entry) throw new Error('Unexpected changed package parts: '+changed.join(','));
const imported=await PresentationFile.importPptx(await FileBlob.load(candidatePath));
const snap=await imported.inspect({kind:'slide,textbox,image',maxChars:40000});
await fs.writeFile(path.join(buildDir,'after-inspect.ndjson'),snap.ndjson);
const records=snap.ndjson.split('\n').filter(Boolean).map(x=>JSON.parse(x));
const anchor=records.find(r=>r.kind==='slide'&&r.slide===3);
const slide=imported.resolve(anchor.id);
const preview=await slide.export({format:'png',scale:1.5});
await fs.writeFile(path.join(buildDir,'slide3-after.png'),new Uint8Array(await preview.arrayBuffer()));
console.log('Changed package part:',changed[0]);
console.log('Body characters:',newText.length);
const pxml=await zip.file('ppt/presentation.xml').async('string');
const sz=pxml.match(/<p:sldSz[^>]*cx="(\d+)"[^>]*cy="(\d+)"/);
const result=await finalizePresentation({
  workspaceDir,candidatePath,finalPath,
  explicitTotalSlideCount:10,
  pythonExecutable:'/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',
  integrityValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu',sz[1]+','+sz[2]],
  verifyArtifactToolImport:true,
  receiptPath:path.join(buildDir,'validation.json'),
});
await fs.writeFile(path.join(buildDir,'result.json'),JSON.stringify(result,null,2));
console.log('Final:',finalPath);
