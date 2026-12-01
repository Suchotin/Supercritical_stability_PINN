import fs from 'node:fs/promises';
import {FileBlob,PresentationFile} from '@oai/artifact-tool';
const dir=new URL('./',import.meta.url);
const p=await PresentationFile.importPptx(await FileBlob.load(new URL('candidate.pptx',dir).pathname));
for(const i of [8,9,10]){
 const slide=p.slides.getItem(i);
 const img=await slide.export({format:'png',scale:1.5});
 await fs.writeFile(new URL(`after-slide${i+1}.png`,dir),new Uint8Array(await img.arrayBuffer()));
 const layout=await slide.export({format:'layout'});
 await fs.writeFile(new URL(`after-slide${i+1}.layout.json`,dir),await layout.text());
}
await fs.writeFile(new URL('after-inspect.ndjson',dir),(await p.inspect({kind:'slide,textbox',maxChars:100000})).ndjson);
console.log('Candidate rendered');
