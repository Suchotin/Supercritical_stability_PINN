from pathlib import Path
import zipfile,hashlib,json,posixpath
from lxml import etree as E
base=Path('/Users/suchotin/pinn/thesis/work/presentation')
out=base/'deck/native_equations_2026-10-15'
ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
files=list((base/'deck').rglob('*.png'))+list((base/'deck').rglob('*.jpg'))+list((base/'deck').rglob('*.svg'))
hashes={}
for f in files:
 hashes.setdefault(hashlib.sha256(f.read_bytes()).hexdigest(),[]).append(str(f))
texs=list((base/'deck').rglob('*.tex'))
result=[]
with zipfile.ZipFile(base/'Prezentatsiya_VKR.pptx') as z:
 pres=E.fromstring(z.read('ppt/presentation.xml'));pr=E.fromstring(z.read('ppt/_rels/presentation.xml.rels'))
 rel={r.get('Id'):posixpath.normpath(posixpath.join('ppt',r.get('Target'))) for r in pr}
 for num,tag in enumerate(pres.findall('p:sldIdLst/p:sldId',ns),1):
  part=rel[tag.get('{%s}id'%ns['r'])];root=E.fromstring(z.read(part));rp=posixpath.join(posixpath.dirname(part),'_rels',posixpath.basename(part)+'.rels')
  rmap={r.get('Id'):posixpath.normpath(posixpath.join(posixpath.dirname(part),r.get('Target'))) for r in E.fromstring(z.read(rp))}
  for pic in root.findall('.//p:pic',ns):
   cn=pic.find('p:nvPicPr/p:cNvPr',ns);blip=pic.find('.//a:blip',ns)
   if blip is None: continue
   mp=rmap.get(blip.get('{%s}embed'%ns['r']));data=z.read(mp);sha=hashlib.sha256(data).hexdigest();matches=hashes.get(sha,[])
   tx=[]
   for path in matches:
    p=Path(path)
    ts=[p.with_suffix('.tex')]+[q for q in texs if q.stem==p.stem]
    for t in ts:
     if t.exists() and str(t) not in [x['path'] for x in tx]: tx.append({'path':str(t),'content':t.read_text()})
   e={'slide_number':num,'slide_part':part,'picture_id':cn.get('id'),'picture_name':cn.get('name'),'descr':cn.get('descr'),'media_path':mp,'sha256':sha,'matching_images':matches,'latex_sources':tx}
   xf=pic.find('p:spPr/a:xfrm',ns)
   if xf is not None: e['transform']=E.tostring(xf).decode()
   result.append(e)
   if not matches:
    (out/'extracted').mkdir(exist_ok=True)
    (out/'extracted'/f's{num}_{cn.get("id")}_{Path(mp).name}').write_bytes(data)
(out/'inventory_all.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
for e in result:
 print(e['slide_number'],e['picture_id'],e['picture_name'],e['media_path'],(' -> '+Path(e['matching_images'][0]).name) if e['matching_images'] else 'UNMATCHED',(' TEX='+str(len(e['latex_sources']))) if e['latex_sources'] else '')
