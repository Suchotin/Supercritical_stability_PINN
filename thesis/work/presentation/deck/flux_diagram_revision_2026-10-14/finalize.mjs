import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
const buildDir=path.dirname(fileURLToPath(import.meta.url));
const workspaceDir='/Users/suchotin/pinn/thesis/work/presentation';
const skillDir='/Users/suchotin/.codex/plugins/cache/openai-primary-runtime/presentations/26.909.12148/skills/presentations';
const {finalizePresentation}=await import(pathToFileURL(path.join(skillDir,'container_tools/artifact_tool_utils.mjs')).href);
const result=await finalizePresentation({
  workspaceDir,
  candidatePath:path.join(buildDir,'candidate.pptx'),
  finalPath:'/Users/suchotin/pinn/thesis/work/presentation/output/Prezentatsiya_VKR_с_отдельной_схемой_2026-10-14.pptx',
  pythonExecutable:'/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',
  integrityValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit'],
  explicitTotalSlideCount:16,
  requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],
  // Calibri is inherited by text on the unchanged source slide 2.
  fontPolicy:{basis:'design',families:['Montserrat','Times New Roman','Calibri']},
  verifyArtifactToolImport:true,
  receiptPath:path.join(buildDir,'final-validation.json')
});
console.log(JSON.stringify(result));
