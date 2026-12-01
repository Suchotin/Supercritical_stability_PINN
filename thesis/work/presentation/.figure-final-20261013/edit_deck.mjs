import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import JSZip from 'jszip';
import { FileBlob, PresentationFile } from '@oai/artifact-tool';
import { finalizePresentation } from '/Users/suchotin/.codex/plugins/cache/openai-primary-runtime/presentations/26.909.12148/skills/presentations/container_tools/artifact_tool_utils.mjs';

const root='/Users/suchotin/pinn/thesis/work/presentation';
const build=path.join(root,'.figure-final-20261013');
const source=path.join(root,'Prezentatsiya_VKR.pptx');
const candidate=path.join(build,'candidate.pptx');
const final=path.join(root,'output','Prezentatsiya_VKR_рисунок_и_расшифровка_2026-10-13.pptx');
const figure=path.join(root,'output','figure_final_2026-10-13','pinn_result_final.png');
const skill='/Users/suchotin/.codex/plugins/cache/openai-primary-runtime/presentations/26.909.12148/skills/presentations';
const python='/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3';
const sourceBytes=await fs.readFile(source);
const sourceHash=crypto.createHash('sha256').update(sourceBytes).digest('hex');
const original=await JSZip.loadAsync(sourceBytes);
const zip=await JSZip.loadAsync(sourceBytes);
const sourcePresentation=await PresentationFile.importPptx(await FileBlob.load(source));
const before=await sourcePresentation.inspect({kind:'slide,textbox,image',maxChars:40000});
await fs.writeFile(path.join(build,'before.ndjson'),before.ndjson);
const records=before.ndjson.split('\n').filter(Boolean).map(JSON.parse);
const imageRecord=records.find(r=>r.kind==='image'&&r.name==='significance_figure');
if(!imageRecord) throw new Error('Significance figure not found in the current source');
const slideRecord=records.find(r=>r.kind==='slide'&&r.slide===imageRecord.slide);
const beforePng=await sourcePresentation.resolve(slideRecord.id).export({format:'png',scale:1.5});
await fs.writeFile(path.join(build,'slide-before.png'),new Uint8Array(await beforePng.arrayBuffer()));

const entries=Object.keys(zip.files).filter(n=>/^ppt\/slides\/slide\d+\.xml$/.test(n));
let targetName,targetXml;
for(const name of entries){
 const xml=await zip.file(name).async('string');
 if(xml.includes('name="significance_figure"')){ if(targetName) throw new Error('Multiple significance slides');targetName=name;targetXml=xml; }
}
if(!targetName) throw new Error('Target XML not found');
const pics=[...targetXml.matchAll(/<p:pic>[\s\S]*?<\/p:pic>/g)].map(m=>m[0]);
const pic=pics.find(s=>s.includes('name="significance_figure"'));
const rid=pic.match(/<a:blip[^>]*r:embed="([^"]+)"/)[1];
const relName=path.posix.join(path.posix.dirname(targetName),'_rels',path.posix.basename(targetName)+'.rels');
let relXml=await zip.file(relName).async('string');
const relations=[...relXml.matchAll(/<Relationship\s[^>]+\/>/g)].map(m=>m[0]);
const picRel=relations.find(r=>r.includes('Id="'+rid+'"'));
const target=picRel.match(/Target="([^"]+)"/)[1];
const mediaName=path.posix.normalize(path.posix.join(path.posix.dirname(targetName),target));
let count=0;
for(const name of Object.keys(zip.files).filter(n=>n.endsWith('.rels'))){
 const text=await zip.file(name).async('string');
 if(text.includes('Target="'+target+'"'))count++;
}
if(count!==1) throw new Error('The scientific image is shared; needs isolated replacement');
zip.file(mediaName,await fs.readFile(figure));

// Preserve aspect ratio while making room for the editable explanation below the figure.
const width=Number(pic.match(/<a:ext cx="(\d+)"/)[1]);
const height=Math.round(width*4.10/5.45);
const newPic=pic.replace(/(<a:ext cx="\d+" cy=")\d+("\/?>)/,'$1'+height+'$2');
let revised=targetXml.replace(pic,newPic);
const shapes=[...revised.matchAll(/<p:sp>[\s\S]*?<\/p:sp>/g)].map(m=>m[0]);
const captionShape=shapes.find(s=>s.includes('name="significance_caption"'));
if(!captionShape) throw new Error('Editable caption not found');
const escape=t=>t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
const run=(text,{sub=false,italic=false}={})=>'<a:r><a:rPr lang="ru-RU" sz="'+(sub?'900':'1200')+'" b="0"'+(italic?' i="1"':'')+(sub?' baseline="-25000"':'')+'><a:solidFill><a:srgbClr val="404040"/></a:solidFill><a:latin typeface="Montserrat"/></a:rPr><a:t>'+escape(text)+'</a:t></a:r>';
const symbol=(base,index='')=>run(base,{italic:true})+(index?run(index,{sub:true}):'');
const explain=[
 run('а — рост мощности; б — постоянная мощность после импульса; '),
 symbol('Q̇'),run(', '),symbol('Q̇','s'),run(' — тепловая мощность и её стационарное значение; '),
 symbol('t','p'),run(', '),symbol('t','on'),run(' — длительность импульса и момент возникновения колебаний; '),
 symbol('G','in'),run(' — массовый расход на входе; '),
 symbol('K','out'),run(' — коэффициент местного сопротивления на выходе; '),
 symbol('N','SPC'),run(' — число недогрева до псевдофазового перехода; «числ» и PINN — численное и нейросетевое решения.'),
].join('');
const title=run('Рисунок 1 — Массовый расход на входе в численном и нейросетевом решениях');
const para=(text,align,after=0)=>'<a:p><a:pPr algn="'+align+'"><a:lnSpc><a:spcPct val="100000"/></a:lnSpc><a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="'+after+'"/></a:spcAft><a:buNone/></a:pPr>'+text+'</a:p>';
const txBody='<p:txBody><a:bodyPr wrap="square" lIns="0" rIns="0" tIns="0" bIns="0" anchor="t"><a:noAutofit/></a:bodyPr><a:lstStyle/>'+para(explain,'l',300)+para(title,'ctr')+'</p:txBody>';
const newCaption=captionShape
 .replace(/<a:xfrm>[\s\S]*?<\/a:xfrm>/,'<a:xfrm><a:off x="6720840" y="4949700"/><a:ext cx="5120640" cy="1645920"/></a:xfrm>')
 .replace(/<p:txBody>[\s\S]*?<\/p:txBody>/,txBody);
revised=revised.replace(captionShape,newCaption);
zip.file(targetName,revised);
await fs.writeFile(candidate,await zip.generateAsync({type:'nodebuffer',compression:'DEFLATE'}));
const afterPresentation=await PresentationFile.importPptx(await FileBlob.load(candidate));
const after=await afterPresentation.inspect({kind:'slide,textbox,image',maxChars:40000});
await fs.writeFile(path.join(build,'after.ndjson'),after.ndjson);
const afterRecords=after.ndjson.split('\n').filter(Boolean).map(JSON.parse);
const targetRecord=afterRecords.find(r=>r.kind==='slide'&&r.slide===imageRecord.slide);
const afterPng=await afterPresentation.resolve(targetRecord.id).export({format:'png',scale:1.5});
await fs.writeFile(path.join(build,'slide-after.png'),new Uint8Array(await afterPng.arrayBuffer()));
const afterLayout=await afterPresentation.resolve(targetRecord.id).export({format:'layout'});
await fs.writeFile(path.join(build,'slide-after.layout.json'),await afterLayout.text());
const changed=[];
for(const name of Object.keys(original.files).filter(n=>!original.files[n].dir)){
 if(!(await original.file(name).async('nodebuffer')).equals(await zip.file(name).async('nodebuffer')))changed.push(name);
}
if(changed.length!==2||!changed.includes(targetName)||!changed.includes(mediaName))throw new Error('Unexpected changed parts: '+changed.join(','));
if(crypto.createHash('sha256').update(await fs.readFile(source)).digest('hex')!==sourceHash) throw new Error('Source changed while working');
await fs.writeFile(path.join(build,'changed-parts.json'),JSON.stringify({sourceHash,slideNumber:imageRecord.slide,changed},null,2));
console.log('Changed slide:',imageRecord.slide,'parts:',changed);
try{
 await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath:final,
   explicitTotalSlideCount:records.filter(r=>r.kind==='slide').length,
   pythonExecutable:python,
   integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
   layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
   layoutArgs:['--expected-slide-size-emu','12192000,6858000'],
   verifyArtifactToolImport:true,receiptPath:path.join(build,'validation.json')});
 console.log('Finalization passed:',final);
}catch(error){
 await fs.writeFile(path.join(build,'finalization-failure.json'),JSON.stringify({message:error.message,validator:error.validator,report:error.report},null,2));
 console.log('Finalizer limitation:',error.validator,error.message.slice(0,350));
 process.exitCode=2;
}
