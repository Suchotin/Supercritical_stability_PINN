import fs from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {FileBlob,PresentationFile} from '@oai/artifact-tool';
const dir=new URL('./',import.meta.url);
const source=process.argv[2]||'candidate.pptx',out=process.argv[3]||'candidate_render';
await fs.mkdir(new URL(out+'/',dir),{recursive:true});
const p=await PresentationFile.importPptx(await FileBlob.load(fileURLToPath(new URL(source,dir))));
for(let i=0;i<p.slides.items.length;i++){
 const s=p.slides.getItem(i);const png=await s.export({format:'png',scale:1.25});
 await fs.writeFile(new URL(`${out}/slide-${i+1}.png`,dir),new Uint8Array(await png.arrayBuffer()));
 if(i>=7&&i<=13){const l=await s.export({format:'layout'});await fs.writeFile(new URL(`${out}/slide-${i+1}.layout.json`,dir),await l.text());}
 console.log('Rendered',i+1);
}
await fs.writeFile(new URL(`${out}/inspect.ndjson`,dir),(await p.inspect({kind:'slide,textbox',maxChars:200000})).ndjson);
