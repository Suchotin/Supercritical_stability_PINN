from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
import posixpath,re,json,hashlib
ROOT=Path(__file__).resolve().parent
P='http://schemas.openxmlformats.org/presentationml/2006/main'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
REL='http://schemas.openxmlformats.org/package/2006/relationships'
CT='http://schemas.openxmlformats.org/package/2006/content-types'
NS={'p':P,'a':A,'r':R}
def xml(x):return E.fromstring(x)
def dump(x):return E.tostring(x,encoding='UTF-8',xml_declaration=True,standalone=True)
def rp(part):d,b=posixpath.split(part);return f'{d}/_rels/{b}.rels'
def resolve(part,target):return target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(part),target))
with ZipFile(ROOT/'source-original.pptx') as z:original={n:z.read(n) for n in z.namelist()}
with ZipFile(ROOT/'replacement.pptx') as z:repl={n:z.read(n) for n in z.namelist()}
data=dict(original);cts=xml(data['[Content_Types].xml']);rcts=xml(repl['[Content_Types].xml'])
ctmap={e.get('PartName').lstrip('/'):e.get('ContentType') for e in rcts if E.QName(e).localname=='Override'}
ext={e.get('Extension') for e in cts if E.QName(e).localname=='Default'}
for e in rcts:
 if E.QName(e).localname=='Default' and e.get('Extension') not in ext:cts.append(deepcopy(e))
number=max(int(re.search(r'slide(\d+)\.xml$',n).group(1)) for n in data if re.fullmatch(r'ppt/slides/slide\d+\.xml',n))+1
dest=f'ppt/slides/slide{number}.xml'
mapping={'ppt/slides/slide1.xml':dest}
def copy_part(part):
 if part in mapping:return mapping[part]
 pp=PurePosixPath(part);out=str(pp.parent/f'signed_flow_{pp.name}');assert out not in data
 mapping[part]=out;data[out]=repl[part]
 if part in ctmap:E.SubElement(cts,f'{{{CT}}}Override',PartName='/'+out,ContentType=ctmap[part])
 if rp(part) in repl:
  rr=xml(repl[rp(part)])
  for e in rr:
   if e.get('TargetMode')!='External':e.set('Target',posixpath.relpath(copy_part(resolve(part,e.get('Target'))),posixpath.dirname(out)))
  data[rp(out)]=dump(rr)
 return out
root=xml(original['ppt/slides/slide10.xml']);tree=root.find('p:cSld/p:spTree',NS)
for obj in list(tree):
 if E.QName(obj).localname in ('nvGrpSpPr','grpSpPr'):continue
 if obj.xpath('.//p:cNvPr/@name',namespaces=NS)==['deck:solver']:continue
 tree.remove(obj)
rels=xml(original['ppt/slides/_rels/slide10.xml.rels'])
for e in list(rels):
 if not e.get('Type','').endswith('/slideLayout'):rels.remove(e)
ridmap={}
for i,rr in enumerate(xml(repl['ppt/slides/_rels/slide1.xml.rels']),100):
 if rr.get('Type','').endswith('/slideLayout'):continue
 nr=deepcopy(rr);newid=f'rId{i}';ridmap[rr.get('Id')]=newid;nr.set('Id',newid)
 if rr.get('TargetMode')!='External':nr.set('Target',posixpath.relpath(copy_part(resolve('ppt/slides/slide1.xml',rr.get('Target'))),'ppt/slides'))
 rels.append(nr)
for obj in xml(repl['ppt/slides/slide1.xml']).find('p:cSld/p:spTree',NS):
 if E.QName(obj).localname in ('nvGrpSpPr','grpSpPr'):continue
 obj=deepcopy(obj)
 for e in obj.xpath('.//p:cNvPr',namespaces=NS):e.set('id',str(int(e.get('id'))+2000))
 for e in obj.iter():
  for attr,val in list(e.attrib.items()):
   if attr.startswith('{'+R+'}') and val in ridmap:e.set(attr,ridmap[val])
 tree.append(obj)

# Preserve mathematical indices as native formatted runs in explanatory text.
tokens={'h₁':('h','1'),'hN':('h','N'),'hⱼ':('h','j'),'F₀':('F','0'),'FN':('F','N'),'Ff':('F','f'),'F̄ⱼ':('F̄','j'),'Hf':('H','f'),'Φf':('Φ','f'),'hL':('h','L'),'hR':('h','R'),'ξⱼ':('ξ','j')}
pat=re.compile('('+'|'.join(map(re.escape,sorted(tokens,key=len,reverse=True)))+')')
for para in root.xpath('.//a:p',namespaces=NS):
 for run in list(para.findall(f'{{{A}}}r')):
  t=run.find(f'{{{A}}}t');val='' if t is None else t.text or ''
  if not pat.search(val):continue
  pr=run.find(f'{{{A}}}rPr');pr=deepcopy(pr) if pr is not None else E.Element(f'{{{A}}}rPr')
  default=para.find(f'{{{A}}}pPr/{{{A}}}defRPr');size=int(pr.get('sz',default.get('sz','1200') if default is not None else '1200'));at=para.index(run)
  for token in pat.split(val):
   if not token:continue
   segments=[(token,False)] if token not in tokens else [(tokens[token][0],False),(tokens[token][1],True)]
   for value,sub in segments:
    nr=E.Element(f'{{{A}}}r');npr=deepcopy(pr)
    if sub:npr.set('baseline','-25000');npr.set('sz',str(round(size*.75)))
    nr.append(npr);nt=E.SubElement(nr,f'{{{A}}}t');nt.text=value;nt.set('{http://www.w3.org/XML/1998/namespace}space','preserve');para.insert(at,nr);at+=1
  para.remove(run)
data[dest]=dump(root);data[rp(dest)]=dump(rels)
E.SubElement(cts,f'{{{CT}}}Override',PartName='/'+dest,ContentType='application/vnd.openxmlformats-officedocument.presentationml.slide+xml')
pres=xml(data['ppt/presentation.xml']);ids=pres.find('p:sldIdLst',NS);pr=xml(data['ppt/_rels/presentation.xml.rels'])
rid='rId'+str(max(int(e.get('Id')[3:]) for e in pr if re.fullmatch(r'rId\d+',e.get('Id','')))+1)
E.SubElement(pr,f'{{{REL}}}Relationship',Id=rid,Type=R+'/slide',Target=f'slides/slide{number}.xml')
entry=E.Element(f'{{{P}}}sldId',id=str(max(int(e.get('id')) for e in ids)+1));entry.set('{'+R+'}id',rid);ids.insert(10,entry)
data['ppt/presentation.xml']=dump(pres);data['ppt/_rels/presentation.xml.rels']=dump(pr);data['[Content_Types].xml']=dump(cts)
if 'docProps/app.xml' in data:
 x=xml(data['docProps/app.xml'])
 for e in x.iter():
  if E.QName(e).localname=='Slides':e.text=str(len(ids))
 data['docProps/app.xml']=dump(x)
with ZipFile(ROOT/'candidate.pptx','w',ZIP_DEFLATED) as z:
 for n,b in data.items():z.writestr(n,b)
changed=[n for n,b in original.items() if data.get(n)!=b]
assert all(not n.startswith(('ppt/slides/','ppt/slideLayouts/','ppt/slideMasters/','ppt/media/')) for n in changed),changed
(ROOT/'assembly.json').write_text(json.dumps({'slide_count':len(ids),'inserted_slide':11,'inserted_part':dest,'existing_parts_changed':changed},ensure_ascii=False,indent=2))
print('Inserted slide 11, total',len(ids),'; all original slides and artwork byte-preserved')
