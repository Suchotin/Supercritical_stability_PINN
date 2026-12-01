import path from 'node:path';
import fs from 'node:fs';
import crypto from 'node:crypto';
import {fileURLToPath,pathToFileURL} from 'node:url';
const buildDir=path.dirname(fileURLToPath(import.meta.url));
const workspaceDir='/Users/suchotin/pinn/thesis/work/presentation';
const skillDir='/Users/suchotin/.codex/plugins/cache/openai-primary-runtime/presentations/26.909.12148/skills/presentations';
const source=path.join(buildDir,'source-original.pptx');
const {finalizePresentation}=await import(pathToFileURL(path.join(skillDir,'container_tools/artifact_tool_utils.mjs')).href);
const result=await finalizePresentation({
 workspaceDir,candidatePath:path.join(buildDir,'candidate.pptx'),
 finalPath:path.join(workspaceDir,'output','Prezentatsiya_VKR_связная_структура_2026-10-14_v2.pptx'),
 pythonExecutable:'/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',
 integrityValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit'],
 explicitTotalSlideCount:19,
 requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],
 fontPolicy:{basis:'reference',families:['Montserrat','Times New Roman','Calibri'],referencePath:source,referenceSha256:crypto.createHash('sha256').update(fs.readFileSync(source)).digest('hex')},
 verifyArtifactToolImport:true,receiptPath:path.join(buildDir,'final-validation-v4.json')
});
console.log(JSON.stringify(result));
