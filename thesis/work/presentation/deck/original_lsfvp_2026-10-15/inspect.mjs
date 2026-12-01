import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from '@oai/artifact-tool';
const root=new URL('./',import.meta.url);
const p=await PresentationFile.importPptx(await FileBlob.load(new URL('source-original.pptx',root).pathname));
for(const i of [7,8,9]){
const s=p.slides.getItem(i);const b=await s.export({format:'png',scale:1.25});await fs.writeFile(new URL(`before-${i+1}.png`,root),new Uint8Array(await b.arrayBuffer()));
}
await fs.writeFile(new URL('before-layout.json',root),await(await p.slides.getItem(8).export({format:'layout'})).text());
console.log('Source rendered: slides 8–10');
