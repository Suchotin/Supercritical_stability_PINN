import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {PresentationFile,FileBlob} from '@oai/artifact-tool';
const build=path.dirname(fileURLToPath(import.meta.url));
const workspace='/Users/suchotin/pinn/thesis/work/presentation';
const skill='/Users/suchotin/.codex/plugins/cache/openai-primary-runtime/presentations/26.909.12148/skills/presentations';
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const meta=JSON.parse(await fs.readFile(path.join(build,'assembly.json'),'utf8'));
const finalPath=path.join(workspace,'output','Prezentatsiya_VKR_замкнутая_система_индексы_2026-10-15.pptx');
const result=await finalizePresentation({workspaceDir:workspace,candidatePath:path.join(build,'candidate.pptx'),finalPath,
 pythonExecutable:'/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit'],
 explicitTotalSlideCount:meta.slide_count,requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],verifyArtifactToolImport:true,receiptPath:path.join(build,'half-index-validation.json')});
const p=await PresentationFile.importPptx(await FileBlob.load(finalPath));
const s=p.slides.getItem(10);const im=await s.export({format:'png',scale:1.8});
await fs.writeFile(path.join(build,'after.png'),new Uint8Array(await im.arrayBuffer()));
await fs.writeFile(path.join(build,'after-layout.json'),await(await s.export({format:'layout'})).text());
console.log(JSON.stringify({finalPath,...result}));
