import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
const build=path.dirname(fileURLToPath(import.meta.url));
const workspace='/Users/suchotin/pinn/thesis/work/presentation';
const skill='/Users/suchotin/.codex/plugins/cache/openai-primary-runtime/presentations/26.909.12148/skills/presentations';
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const finalPath=path.join(workspace,'output','Prezentatsiya_VKR_editable_formulas_2026-10-15.pptx');
const result=await finalizePresentation({workspaceDir:workspace,candidatePath:path.join(build,'candidate.pptx'),finalPath,
 pythonExecutable:'/Users/suchotin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit'],
 explicitTotalSlideCount:16,requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],
 verifyArtifactToolImport:true,receiptPath:path.join(build,'validation.json')});
await fs.copyFile(path.join(build,'equations.tex'),path.join(workspace,'output','Prezentatsiya_VKR_equations_2026-10-15.tex'));
console.log(JSON.stringify({finalPath,...result}));
