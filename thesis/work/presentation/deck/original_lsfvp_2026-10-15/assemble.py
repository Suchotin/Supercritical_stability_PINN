from pathlib import Path,PurePosixPath
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
import posixpath,re,json,hashlib
ROOT=Path(__file__).resolve().parent
P='http://schemas.openxmlformats.org/presentationml/2006/main';A='http://schemas.openxmlformats.org/drawingml/2006/main';R='http://schemas.openxmlformats.org/officeDocument/2006/relationships';CT='http://schemas.openxmlformats.org/package/2006/content-types';NS={'p':P,'a':A,'r':R}
def xml(x):return E.fromstring(x)
def dump(x):return E.tostring(x,encoding='UTF-8',xml_declaration=True,standalone=True)
def rp(part):d,b=posixpath.split(part);return f'{d}/_rels/{b}.rels'
def resolve(part,t):return t.lstrip('/') if t.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(part),t))
with ZipFile(ROOT/'source-original.pptx') as z:original={n:z.read(n) for n in z.namelist()}
with ZipFile(ROOT/'replacement.pptx') as z:repl={n:z.read(n) for n in z.namelist()}
data=dict(original);cts=xml(data['[Content_Types].xml']);rcts=xml(repl['[Content_Types].xml'])
ctmap={e.get('PartName').lstrip('/'):e.get('ContentType') for e in rcts if E.QName(e).localname=='Override'}
ext={e.get('Extension') for e in cts if E.QName(e).localname=='Default'}
for e in rcts:
 if E.QName(e).localname=='Default' and e.get('Extension') not in ext:cts.append(deepcopy(e))
dest='ppt/slides/slide9.xml';mapping={'ppt/slides/slide1.xml':dest}
def copy_part(part):
 if part in mapping:return mapping[part]
 pp=PurePosixPath(part);out=str(pp.parent/f'original_lsfvp_{pp.name}');assert out not in data
 mapping[part]=out;data[out]=repl[part]
 if part in ctmap:E.SubElement(cts,f'{{{CT}}}Override',PartName='/'+out,ContentType=ctmap[part])
 if rp(part) in repl:
  rr=xml(repl[rp(part)])
  for e in rr:
   if e.get('TargetMode')!='External':e.set('Target',posixpath.relpath(copy_part(resolve(part,e.get('Target'))),posixpath.dirname(out)))
  data[rp(out)]=dump(rr)
 return out
root=xml(original[dest]);tree=root.find('p:cSld/p:spTree',NS)
for obj in list(tree):
 if E.QName(obj).localname in ('nvGrpSpPr','grpSpPr'):continue
 if obj.xpath('.//p:cNvPr/@name',namespaces=NS)==['deck:lsfvp_reconstruction']:
  obj.find('.//a:t',NS).text='LSFVP-PINN: реконструкция потоков'
  continue
 tree.remove(obj)
rels=xml(original[rp(dest)])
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
 for e in obj.xpath('.//p:cNvPr',namespaces=NS):e.set('id',str(int(e.get('id'))+3000))
 for e in obj.iter():
  for attr,val in list(e.attrib.items()):
   if attr.startswith('{'+R+'}') and val in ridmap:e.set(attr,ridmap[val])
 tree.append(obj)
# Native mathematical subscripts keep definitions editable.
tokens={'uθ,k':('u','θ,k'),'zk':('z','k'),'Λf':('Λ','f'),'re':('r','e'),'zf':('z','f'),'ωfk':('ω','fk'),'rs':('r','s'),'rᵢ':('r','i'),'Vᵢ':('V','i'),'Ff':('F','f'),'nf':('n','f'),'Sf':('S','f'),'Nr':('N','r')}
pat=re.compile('('+'|'.join(map(re.escape,sorted(tokens,key=len,reverse=True)))+')')
for para in root.xpath('.//a:p',namespaces=NS):
 for run in list(para.findall(f'{{{A}}}r')):
  t=run.find(f'{{{A}}}t');value='' if t is None else t.text or ''
  if not pat.search(value):continue
  pr=run.find(f'{{{A}}}rPr');pr=deepcopy(pr) if pr is not None else E.Element(f'{{{A}}}rPr');default=para.find(f'{{{A}}}pPr/{{{A}}}defRPr');size=int(pr.get('sz',default.get('sz','1200') if default is not None else '1200'));at=para.index(run)
  for token in pat.split(value):
   if not token:continue
   segments=[(token,False)] if token not in tokens else [(tokens[token][0],False),(tokens[token][1],True)]
   for value,sub in segments:
    nr=E.Element(f'{{{A}}}r');npr=deepcopy(pr)
    if sub:npr.set('baseline','-25000');npr.set('sz',str(round(size*.75)))
    nr.append(npr);nt=E.SubElement(nr,f'{{{A}}}t');nt.text=value;nt.set('{http://www.w3.org/XML/1998/namespace}space','preserve');para.insert(at,nr);at+=1
  para.remove(run)
data[dest]=dump(root);data[rp(dest)]=dump(rels)
# Mark the validity condition on the original simplified N+1 formula without changing the model.
r10=xml(data['ppt/slides/slide10.xml']);found=0
for t in r10.xpath('//a:t',namespaces=NS):
 if t.text=='Система в нормальной форме':t.text='При прямом течении';found+=1
assert found==1,found
data['ppt/slides/slide10.xml']=dump(r10)
data['[Content_Types].xml']=dump(cts)
with ZipFile(ROOT/'candidate.pptx','w',ZIP_DEFLATED) as z:
 for n,b in data.items():z.writestr(n,b)
changed=[n for n,b in original.items() if data.get(n)!=b]
assert set(changed)=={'ppt/slides/slide9.xml','ppt/slides/_rels/slide9.xml.rels','ppt/slides/slide10.xml','[Content_Types].xml'},changed
(ROOT/'assembly.json').write_text(json.dumps({'slide_count':16,'replaced_slide':9,'small_condition_edit':10,'existing_parts_changed':changed,'source_sha256':hashlib.sha256((ROOT/'source-original.pptx').read_bytes()).hexdigest()},ensure_ascii=False,indent=2))
print('Replaced slide 9; forward-flow label on slide 10; all other original parts preserved')
