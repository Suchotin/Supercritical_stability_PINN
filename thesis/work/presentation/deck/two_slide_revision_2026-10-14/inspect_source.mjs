import fs from 'node:fs/promises';
import {FileBlob, PresentationFile} from '@oai/artifact-tool';
const dir=new URL('./',import.meta.url);
const p=await PresentationFile.importPptx(await FileBlob.load(new URL('source-original.pptx',dir).pathname));
const snapshot=await p.inspect({kind:'slide,layout,textbox',maxChars:80000});
await fs.writeFile(new URL('before-inspect.ndjson',dir),snapshot.ndjson);
console.log(JSON.stringify({masters:p.masters.items.map(m=>({id:m.id,name:m.name})),layouts:p.layouts.items.map(l=>({id:l.id,name:l.name,placeholders:l.placeholders.summary()}))}));
for(const i of [8,9]){
 const s=p.slides.getItem(i);
 const png=await s.export({format:'png',scale:1.5});
 await fs.writeFile(new URL(`before-slide${i+1}.png`,dir),new Uint8Array(await png.arrayBuffer()));
 const layout=await s.export({format:'layout'});
 await fs.writeFile(new URL(`before-slide${i+1}.layout.json`,dir),await layout.text());
}
console.log('Source inspected and relevant slides rendered');
