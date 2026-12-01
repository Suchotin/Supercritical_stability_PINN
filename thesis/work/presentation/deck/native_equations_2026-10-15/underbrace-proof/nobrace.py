from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
import json
D=Path(__file__).resolve().parent
M='http://schemas.openxmlformats.org/officeDocument/2006/math';A='http://schemas.openxmlformats.org/drawingml/2006/main'
NS={'m':M,'a14':'http://schemas.microsoft.com/office/drawing/2010/main','a':A};mt=lambda x:'{'+M+'}'+x
orig=E.fromstring(json.loads((D.parent/'converted_equations.json').read_text())[5]['omml_compatible'].encode())
with ZipFile(D.parent/'complex-normalized.pptx') as z, ZipFile(D/'nobrace-variants.pptx','w',compression=ZIP_DEFLATED) as out:
 for name in z.namelist():
  data=z.read(name)
  if name in [f'ppt/slides/slide{i}.xml' for i in range(1,5)]:
   i=int(name.split('slide')[-1].split('.')[0]);r=E.fromstring(data);node=r.find('.//a14:m',NS)
   for child in list(node):node.remove(child)
   m=deepcopy(orig)
   for g in list(m.findall('.//'+mt('groupChr'))):
    parent=g.getparent();pos=parent.index(g)
    for ch in list(g.find(mt('e'))):parent.insert(pos,ch);pos+=1
    parent.remove(g)
    lim=parent.getparent().find(mt('lim'))
    if i>1:
     pr=E.Element(mt('argPr'));E.SubElement(pr,mt('argSz')).set(mt('val'),'-2' if i==3 else '-1');lim.insert(0,pr)
    if i==4:
     text=lim.find('.//'+mt('t'));text.text='начальные и граничные условия' if 'начальное' in text.text else 'невязка уравнения'
   node.append(m)
   for rp in r.findall('.//a:defRPr',NS):rp.set('sz','2250')
   data=E.tostring(r,xml_declaration=True,encoding='UTF-8')
   (D/f'no-brace-{i}.xml').write_bytes(E.tostring(m,encoding='UTF-8'))
  out.writestr(name,data)
