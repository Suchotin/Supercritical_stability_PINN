from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
import json,hashlib,posixpath
D=Path(__file__).resolve().parent
A='http://schemas.openxmlformats.org/drawingml/2006/main';P='http://schemas.openxmlformats.org/presentationml/2006/main';R='http://schemas.openxmlformats.org/officeDocument/2006/relationships';M='http://schemas.openxmlformats.org/officeDocument/2006/math';A14='http://schemas.microsoft.com/office/drawing/2010/main'
ns={'a':A,'p':P,'r':R,'m':M,'a14':A14}
def dump(x):return E.tostring(x,encoding='UTF-8',xml_declaration=True,standalone=True)
def name(x):return x.xpath('.//p:cNvPr/@name',namespaces=ns)[0]
def move(x,left=None,top=None,width=None,height=None):
 t=x.find('.//a:xfrm',ns)
 for tag,keys,values in [('off',['x','y'],[left,top]),('ext',['cx','cy'],[width,height])]:
  n=t.find('{'+A+'}'+tag)
  for k,v in zip(keys,values):
   if v is not None:n.set(k,str(round(v*9525)))
with ZipFile(D/'source-original.pptx') as z:data={n:z.read(n) for n in z.namelist()}
original=dict(data)
with ZipFile(D/'native-containers.pptx') as z:templates={i:E.fromstring(z.read(f'ppt/slides/slide{i}.xml')) for i in range(1,17)}
xs=json.loads((D/'build_input.json').read_text())
for sn in sorted({x['slide_number'] for x in xs}):
 part=f'ppt/slides/slide{sn}.xml';root=E.fromstring(data[part]);tree=root.find('p:cSld/p:spTree',ns)
 for x in [v for v in xs if v['slide_number']==sn]:
  tpl=next(v for v in templates[sn].find('p:cSld/p:spTree',ns) if v.xpath('.//p:cNvPr/@name',namespaces=ns)==[x['name']])
  new=deepcopy(tpl);cn=new.find('p:nvSpPr/p:cNvPr',ns);cn.set('name','equation:'+x['picture_name']);cn.set('descr','LaTeX:\n'+x['latex'])
  am=new.find('.//a14:m',ns)
  for ch in list(am):am.remove(ch)
  om=E.fromstring(x['omml_compatible'].encode());am.append(om)
  if x['picture_name']=='eq_faces_new':
   cn.set('id','9002');tree.append(new)
  else:
   old=next(v for v in tree if v.xpath('.//p:cNvPr/@id',namespaces=ns)==[str(x['picture_id'])])
   cn.set('id',str(x['picture_id']));tree.replace(old,new)
 if sn==10:
  for obj in tree:
   names=obj.xpath('.//p:cNvPr/@name',namespaces=ns)
   if not names:continue
   nm=names[0]
   if nm=='fig_grid_fvm':
    # Preserve picture framing but replace its asset via a unique relationship.
    move(obj,left=57.6,top=126,width=633.6,height=183.7)
    obj.find('.//a:blip',ns).set('{'+R+'}embed','rIdNativeGrid')
   elif nm=='TextBox 3':
    move(obj,top=285,height=22)
    texts=obj.findall('.//a:t',ns)
    texts[0].text='Рисунок 4 — Контрольные объёмы и потоки через грани'
    for t in texts[1:]:t.text=''
    for pr in obj.findall('.//a:rPr',ns):pr.set('sz','1200')
   elif nm=='TextBox 4':move(obj,top=412,height=30)
   elif nm=='TextBox 6':move(obj,top=546,height=30)
   elif nm=='TextBox 8':move(obj,top=634,height=54)
  head=deepcopy(next(v for v in templates[10].find('p:cSld/p:spTree',ns) if v.xpath('.//p:cNvPr/@name',namespaces=ns)==['face_heading_new']))
  head.find('p:nvSpPr/p:cNvPr',ns).set('id','9001');tree.append(head)
  relpart='ppt/slides/_rels/slide10.xml.rels';rels=E.fromstring(data[relpart]);prns=E.QName(rels).namespace
  E.SubElement(rels,'{'+prns+'}Relationship',Id='rIdNativeGrid',Type=R+'/image',Target='../media/grid_native_faces.png')
  data[relpart]=dump(rels);data['ppt/media/grid_native_faces.png']=(D.parent/'forward_solver_complete_2026-10-15/assets/grid.png').read_bytes()
 data[part]=dump(root)
# Remove the unused old equation relationships and media only if not referenced by any surviving picture.
removed=[]
for sn in sorted({x['slide_number'] for x in xs}):
 part=f'ppt/slides/slide{sn}.xml';rp=f'ppt/slides/_rels/slide{sn}.xml.rels';root=E.fromstring(data[part]);used=set(root.xpath('//@r:embed | //@r:link | //@r:id',namespaces=ns));rels=E.fromstring(data[rp])
 for rel in list(rels):
  if rel.get('Type','').endswith('/image') and rel.get('Id') not in used:
   removed.append(posixpath.normpath(posixpath.join('ppt/slides',rel.get('Target'))));rels.remove(rel)
 data[rp]=dump(rels)
usedparts=set()
for path,b in data.items():
 if not path.endswith('.rels'):continue
 owner=posixpath.dirname(posixpath.dirname(path))
 for rel in E.fromstring(b):
  if rel.get('TargetMode')!='External':usedparts.add(posixpath.normpath(posixpath.join(owner,rel.get('Target',''))))
for part in removed:
 if part not in usedparts:data.pop(part,None)
# Record LaTeX source alongside the deck, not inside visible presentation content.
source='\n\n'.join('% Слайд '+str(x['slide_number'])+' — '+x['picture_name']+'\n\\[\n'+x['latex']+'\n\\]' for x in xs)+'\n'
(D/'equations.tex').write_text(source)
with ZipFile(D/'candidate.pptx','w',ZIP_DEFLATED) as z:
 for n,b in data.items():z.writestr(n,b)
count=sum(len(E.fromstring(b).xpath('.//a14:m',namespaces=ns)) for n,b in data.items() if n.startswith('ppt/slides/slide') and n.endswith('.xml'))
assert count==25,count
assert all(data[p]==original[p] for p in original if p.startswith('ppt/slides/slide') and p.endswith('.xml') and int(p.split('slide')[-1][:-4]) not in {x['slide_number'] for x in xs})
print('Native equation objects:',count,'; source unchanged:',hashlib.sha256((D.parent.parent/'Prezentatsiya_VKR.pptx').read_bytes()).hexdigest()==hashlib.sha256((D/'source-original.pptx').read_bytes()).hexdigest())
