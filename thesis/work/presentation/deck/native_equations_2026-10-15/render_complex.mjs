import fs from'node:fs/promises';import{PresentationFile,FileBlob}from'@oai/artifact-tool';
const p=await PresentationFile.importPptx(await FileBlob.load(new URL('complex-native.pptx',import.meta.url).pathname));
for(let i=0;i<p.slides.items.length;i++){await fs.writeFile(new URL(`complex-${i+1}.png`,import.meta.url),new Uint8Array(await(await p.export({slide:p.slides.items[i],format:'png',scale:1.2})).arrayBuffer()));}
