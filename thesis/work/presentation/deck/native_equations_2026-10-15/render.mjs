import fs from 'node:fs/promises';
import {PresentationFile,FileBlob}from'@oai/artifact-tool';
const root=new URL('./',import.meta.url);
const p=await PresentationFile.importPptx(await FileBlob.load(new URL('candidate.pptx',root).pathname));
for(const n of [5,6,7,8,9,10,11,13,14]){
 const s=p.slides.getItem(n-1);const b=await s.export({format:'png',scale:1.2});await fs.writeFile(new URL(`draft-${n}.png`,root),new Uint8Array(await b.arrayBuffer()));
}
console.log('All equation slides rendered');
