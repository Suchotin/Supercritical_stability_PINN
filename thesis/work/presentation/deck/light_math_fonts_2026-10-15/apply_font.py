from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
import json,re,sys,hashlib
D=Path(__file__).resolve().parent
font=sys.argv[1] if len(sys.argv)>1 else 'STIX Two Math'
source=D.parent.parent/'output/Prezentatsiya_VKR_editable_formulas_2026-10-15.pptx'
A='http://schemas.openxmlformats.org/drawingml/2006/main';M='http://schemas.openxmlformats.org/officeDocument/2006/math';A14='http://schemas.microsoft.com/office/drawing/2010/main';P='http://schemas.openxmlformats.org/presentationml/2006/main';NS={'a':A,'m':M,'a14':A14,'p':P}
def q(n,t):return '{'+n+'}'+t
with ZipFile(D/'font-style.pptx')as z:
 style=E.fromstring(z.read('ppt/slides/slide1.xml')).find('.//a:defRPr',NS)
 stylefonts=[deepcopy(style.find(q(A,n)))for n in ['latin','ea','cs']]
def setfont(rp,f=font):
 for tpl in stylefonts:
  el=rp.find(tpl.tag)
  if el is None:el=deepcopy(tpl);rp.append(el)
  el.set('typeface',f)
with ZipFile(source)as z:data={n:z.read(n)for n in z.namelist()}
changed=[];count=0
for name,b in list(data.items()):
 if not re.fullmatch(r'ppt/slides/slide\d+\.xml',name):continue
 root=E.fromstring(b)
 for shape in root.findall('.//p:sp',NS):
  am=shape.find('.//a14:m',NS)
  if am is None:continue
  count+=1
  for rp in shape.findall('.//a:defRPr',NS):setfont(rp,'Cambria Math')
  for run in am.findall('.//m:r',NS):
   rp=run.find(q(A,'rPr'))
   if rp is None:
    rp=E.Element(q(A,'rPr'));run.insert(1 if run.find(q(M,'rPr'))is not None else 0,rp)
   setfont(rp)
  for el in list(am.iter()):
   if not isinstance(el.tag,str)or not el.tag.startswith('{'+M+'}'):continue
   local=E.QName(el).localname
   if False:
    prop=el.find(q(M,local+'Pr'))
    if prop is None:prop=E.Element(q(M,local+'Pr'));el.insert(0,prop)
    cp=prop.find(q(M,'ctrlPr'))
    if cp is None:cp=E.SubElement(prop,q(M,'ctrlPr'))
    rp=cp.find(q(A,'rPr'))
    if rp is None:rp=E.SubElement(cp,q(A,'rPr'))
    setfont(rp)
 if root.findall('.//a14:m',NS):
  data[name]=E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True);changed.append(name)
assert count==25,count
with ZipFile(D/'candidate.pptx','w',ZIP_DEFLATED)as z:
 for n,b in data.items():z.writestr(n,b)
(D/'assembly.json').write_text(json.dumps({'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'font':font,'native_math_count':count,'changed_parts':changed},indent=2)+'\n')
print('Applied',font,'to',count,'native equation blocks')
