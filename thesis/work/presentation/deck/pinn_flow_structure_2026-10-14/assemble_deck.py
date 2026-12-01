from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
import posixpath, re, json, hashlib

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'source-current.pptx'
REPLACEMENT=HERE/'replacement-slides.pptx'
OUT=HERE/'candidate.pptx'
P='http://schemas.openxmlformats.org/presentationml/2006/main'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
REL='http://schemas.openxmlformats.org/package/2006/relationships'
CT='http://schemas.openxmlformats.org/package/2006/content-types'
ns={'p':P,'a':A}
def xml(data):return E.fromstring(data)
def dump(root):return E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
def relpath(part):
 d,b=posixpath.split(part);return f'{d}/_rels/{b}.rels'
def resolve(part,target):return target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(part),target))
with ZipFile(SOURCE) as z:original={n:z.read(n) for n in z.namelist()}
with ZipFile(REPLACEMENT) as z:repl={n:z.read(n) for n in z.namelist()}
data=dict(original)
cts=xml(original['[Content_Types].xml'])
new_cts=xml(repl['[Content_Types].xml'])
ct_lookup={e.get('PartName').lstrip('/'):e.get('ContentType') for e in new_cts if E.QName(e).localname=='Override'}
extensions={e.get('Extension') for e in cts if E.QName(e).localname=='Default'}
for e in new_cts:
 if E.QName(e).localname=='Default' and e.get('Extension') not in extensions:cts.append(deepcopy(e))
mapping={'ppt/slides/slide1.xml':'ppt/slides/slide9.xml','ppt/slides/slide2.xml':'ppt/slides/slide17.xml'}
def copy_part(part):
 if part in mapping:return mapping[part]
 pp=PurePosixPath(part);target=str(pp.parent/f'flow_explain_{pp.name}')
 assert target not in data,target
 mapping[part]=target;data[target]=repl[part]
 if part in ct_lookup:E.SubElement(cts,f'{{{CT}}}Override',PartName='/'+target,ContentType=ct_lookup[part])
 rp=relpath(part)
 if rp in repl:
  rr=xml(repl[rp])
  for r in rr:
   if r.get('TargetMode')=='External':continue
   dest=copy_part(resolve(part,r.get('Target')))
   r.set('Target',posixpath.relpath(dest,posixpath.dirname(target)))
  data[relpath(target)]=dump(rr)
 return target

tokens={'zf':('z','f'),'Gf':('G','f'),'r_E':('r','E'),'e_z':('e','z'),'G̃f':('G̃','f'),'uθ,i':('u','θ,i'),'Φf':('Φ','f'),'Ff':('F','f'),'Sf':('S','f'),'nf':('n','f'),'Nr':('N','r'),'pf':('p','f')}
subs={'ᵢ':'i','ⱼ':'j','ₖ':'k','ᵥ':'v','ₑ':'e','ₛ':'s','₀':'0','₁':'1','₂':'2'}
pat=re.compile('('+'|'.join(map(re.escape,tokens))+'|['+''.join(subs)+'])')
def native_subscripts(obj):
 for para in obj.xpath('.//a:p',namespaces=ns):
  for run in list(para.findall(f'{{{A}}}r')):
   t=run.find(f'{{{A}}}t');val='' if t is None else t.text or ''
   if not pat.search(val):continue
   default=para.find(f'{{{A}}}pPr/{{{A}}}defRPr');base=run.find(f'{{{A}}}rPr')
   base=deepcopy(base if base is not None else default)
   if base is None:base=E.Element(f'{{{A}}}rPr')
   base.tag=f'{{{A}}}rPr';size=int(base.get('sz','1150'));at=para.index(run)
   for token in pat.split(val):
    if not token:continue
    segments=[(token,False,False)]
    if token in tokens:segments=[(tokens[token][0],False,True),(tokens[token][1],True,True)]
    elif token in subs:segments=[(subs[token],True,True)]
    for content,sub,math in segments:
     nr=E.Element(f'{{{A}}}r');pr=deepcopy(base)
     if sub:pr.set('baseline','-25000');pr.set('sz',str(round(size*.75)))
     if math:
      pr.set('i','1')
      lat=pr.find(f'{{{A}}}latin')
      if lat is None:lat=E.SubElement(pr,f'{{{A}}}latin')
      lat.set('typeface','Times New Roman')
     nr.append(pr);nt=E.SubElement(nr,f'{{{A}}}t');nt.text=content
     nt.set('{http://www.w3.org/XML/1998/namespace}space','preserve')
     para.insert(at,nr);at+=1
   para.remove(run)

for rindex,dest,title in [(1,'ppt/slides/slide9.xml','PINN: невязки балансов энергии'),(2,'ppt/slides/slide17.xml','PINN: вычисление потоков на гранях')]:
 src=xml(original['ppt/slides/slide9.xml']);tree=src.find('p:cSld/p:spTree',ns)
 for obj in list(tree):
  names=obj.xpath('.//p:cNvPr/@name',namespaces=ns)
  if E.QName(obj).localname in ('nvGrpSpPr','grpSpPr'):continue
  if names==['deck:lsfvp']:
   ts=obj.xpath('.//a:t',namespaces=ns);ts[0].text=title
   for t in ts[1:]:t.text=''
   if rindex==2:obj.find('p:nvSpPr/p:cNvPr',ns).set('name','deck:lsfvp_reconstruction')
  else:tree.remove(obj)
 # Retain original source layout and route replacement relationships to unique IDs.
 rels=xml(original['ppt/slides/_rels/slide9.xml.rels'])
 for rr in list(rels):
  if not rr.get('Type','').endswith('/slideLayout'):rels.remove(rr)
 replacement_part=f'ppt/slides/slide{rindex}.xml'
 ridmap={}
 for k,rr in enumerate(xml(repl[relpath(replacement_part)]),101):
  if rr.get('Type','').endswith('/slideLayout'):continue
  nr=deepcopy(rr);ridmap[rr.get('Id')]=f'rId{k}';nr.set('Id',f'rId{k}')
  if rr.get('TargetMode')!='External':
   part=copy_part(resolve(replacement_part,rr.get('Target')))
   nr.set('Target',posixpath.relpath(part,'ppt/slides'))
  rels.append(nr)
 rt=xml(repl[replacement_part]).find('p:cSld/p:spTree',ns)
 for obj0 in rt:
  if E.QName(obj0).localname in ('nvGrpSpPr','grpSpPr'):continue
  obj=deepcopy(obj0)
  for e in obj.xpath('.//p:cNvPr',namespaces=ns):e.set('id',str(int(e.get('id'))+1000))
  for e in obj.iter():
   for attr,value in list(e.attrib.items()):
    if attr.startswith('{'+R+'}') and value in ridmap:e.set(attr,ridmap[value])
  native_subscripts(obj);tree.append(obj)
 data[dest]=dump(src);data[relpath(dest)]=dump(rels)
 # Both edited slide parts already exist in the current source.

# Move the reference numerical solution before the PINN block.
pres=xml(original['ppt/presentation.xml']);ids=pres.find('p:sldIdLst',ns)
presrels=xml(original['ppt/_rels/presentation.xml.rels'])
rid_by_part={resolve('ppt/presentation.xml',r.get('Target')):r.get('Id') for r in presrels if r.get('Type','').endswith('/slide')}
entries={e.get(f'{{{R}}}id'):e for e in ids}
slide_order=[1,2,3,4,5,6,10,7,8,9,17,11,12,13,14,15,16]
for e in list(ids):ids.remove(e)
for n in slide_order:ids.append(entries[rid_by_part[f'ppt/slides/slide{n}.xml']])
data['ppt/presentation.xml']=dump(pres)
# Reorder matching sections only if present.
section_lists=pres.xpath('//*[local-name()="section"]/*[local-name()="sldIdLst"]')
if section_lists:
 raise RuntimeError('Section order needs explicit update')
# Figure captions now follow the order in which they are presented.
figure_map={4:5,5:6,6:7,7:8,8:9,11:4}
for n in [7,8,10]:
 part=f'ppt/slides/slide{n}.xml';root=xml(data[part]);changed=False
 for t in root.xpath('//a:t',namespaces=ns):
  old=t.text or ''
  value=re.sub(r'(Рисунок\s+|рис\.\s*)(\d+)\b',lambda m:m[1]+str(figure_map.get(int(m[2]),int(m[2]))),old)
  if value!=old:t.text=value;changed=True
 if changed:data[part]=dump(root)

# Keep established factual qualifications on the numerical-method slide.
part='ppt/slides/slide10.xml';root=xml(data[part])
for t in root.xpath('//a:t',namespaces=ns):
 if t.text:
  t.text=t.text.replace('относительная точность 10','относительный допуск 10')
  t.text=t.text.replace('теплота подводится равномерно, стенка не моделируется','равномерный нагрев, без тепловой инерции стенки')
data[part]=dump(root)

# Refresh cached slide numbers in notes and explicit slide-number placeholders.

for number,fileno in enumerate(slide_order,1):
 part=f'ppt/slides/slide{fileno}.xml'
 for candidate in [part]:
  root=xml(data[candidate]);changed=False
  for t in root.xpath('//a:fld[@type="slidenum"]/a:t',namespaces=ns):
   if t.text!=str(number):t.text=str(number);changed=True
  if changed:data[candidate]=dump(root)
 for rr in xml(data[relpath(part)]):
  if not rr.get('Type','').endswith('/notesSlide'):continue
  note_part=resolve(part,rr.get('Target'));root=xml(data[note_part]);changed=False
  for t in root.xpath('//p:sp[p:nvSpPr/p:nvPr/p:ph[@type="sldNum"]]//a:t',namespaces=ns):
   if t.text!=str(number):t.text=str(number);changed=True
  if changed:data[note_part]=dump(root)
if 'docProps/app.xml' in data:
 app=xml(data['docProps/app.xml'])
 for e in app.xpath('//*[local-name()="Slides"]'):e.text='17'
 data['docProps/app.xml']=dump(app)
data['[Content_Types].xml']=dump(cts)
with ZipFile(OUT,'w',ZIP_DEFLATED) as z:
 for name,content in data.items():z.writestr(name,content)
changed=[n for n in original if original[n]!=data[n]]
assert all(data[n]==original[n] for n in original if n.startswith(('ppt/slideMasters/','ppt/slideLayouts/','ppt/theme/','ppt/fonts/','ppt/media/')))
proof={'source':str(SOURCE),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'changed_original_parts':changed,'added_parts':[n for n in data if n not in original],'slide_order':slide_order,'slide_count':17,'original_artwork_layouts_masters_fonts_preserved':True}
(HERE/'preservation-check.json').write_text(json.dumps(proof,indent=2,ensure_ascii=False))
print(json.dumps({'candidate':str(OUT),'changed_original_parts':changed,'slide_count':17},ensure_ascii=False))
