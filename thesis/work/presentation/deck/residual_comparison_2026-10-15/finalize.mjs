import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {PresentationFile,FileBlob} from '@oai/artifact-tool';
const build=path.dirname(fileURLToPath(import.meta.url));
const workspace='/Users/suchotin/pinn/thesis/work/presentation';
const skill='/Users/suchotin/.codex/plugins/cache/openai-primary-runtime/presentations/26.909.12148/skills/presentations';
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const meta=JSON.parse(await fs.readFile(path.join(build,'assembly.json'),'utf8'));
const finalPath=path.join(workspace,'output','Prezentatsiya_VKR_PINN_законы_сохранения_2026-10-15_v2.pptx');
const result=await finalizePresentation({workspaceDir:workspace,candidatePath:path.join(build,'candidate.pptx'),finalPath,
 pythonExecutable:'/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit'],
 explicitTotalSlideCount:17,requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],
 fontPolicy:{basis:'reference',families:['Montserrat','Times New Roman'],referencePath:path.join(build,'source-original.pptx'),referenceSha256:meta.source_sha256},
 verifyArtifactToolImport:true,receiptPath:path.join(build,'validation-v2.json')});
const p=await PresentationFile.importPptx(await FileBlob.load(finalPath));
await fs.mkdir(path.join(build,'final-render'),{recursive:true});
for(let i=0;i<p.slides.items.length;i++){
const s=p.slides.getItem(i);const b=await s.export({format:'png',scale:i===7?1.5:0.8});await fs.writeFile(path.join(build,'final-render',`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await b.arrayBuffer()));
}
console.log(JSON.stringify({finalPath,...result}));
