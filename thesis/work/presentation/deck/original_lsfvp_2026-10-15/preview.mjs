import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from '@oai/artifact-tool';
const root=new URL('./',import.meta.url);
const p=await PresentationFile.importPptx(await FileBlob.load(new URL('candidate.pptx',root).pathname));
for(const i of [8,9]){
const s=p.slides.getItem(i);const b=await s.export({format:'png',scale:1.5});await fs.writeFile(new URL(`draft-${i+1}.png`,root),new Uint8Array(await b.arrayBuffer()));
await fs.writeFile(new URL(`draft-${i+1}.layout.json`,root),await(await s.export({format:'layout'})).text());
}
console.log('Draft rendered');
