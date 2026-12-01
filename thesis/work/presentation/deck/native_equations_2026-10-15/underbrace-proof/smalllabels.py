from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
D=Path(__file__).resolve().parent;M='http://schemas.openxmlformats.org/officeDocument/2006/math';A='http://schemas.openxmlformats.org/drawingml/2006/main';W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NS={'m':M,'a14':'http://schemas.microsoft.com/office/drawing/2010/main','a':A};mt=lambda x:'{'+M+'}'+x
orig=E.parse(str(D/'no-brace-1.xml')).getroot()
with ZipFile(D.parent/'complex-normalized.pptx') as z, ZipFile(D/'small-labels.pptx','w',compression=ZIP_DEFLATED) as out:
 for name in z.namelist():
  data=z.read(name)
  if name in [f'ppt/slides/slide{i}.xml' for i in range(1,5)]:
   i=int(name.split('slide')[-1].split('.')[0]);r=E.fromstring(data);node=r.find('.//a14:m',NS)
   for ch in list(node):node.remove(ch)
   m=deepcopy(orig)
   for rr in m.xpath('.//m:lim/m:r[m:rPr/m:nor]',namespaces=NS):
    if i==1:
     pr=E.Element('{'+A+'}rPr');pr.set('sz','1575');rr.insert(1,pr)
    if i==2:
     pr=E.Element('{'+W+'}rPr');E.SubElement(pr,'{'+W+'}sz').set('{'+W+'}val','31');rr.insert(1,pr)
    if i==3:
     nor=rr.find(mt('rPr'));rr.remove(nor);pr=E.Element(mt('argPr'));E.SubElement(pr,mt('argSz')).set(mt('val'),'-1');rr.getparent().insert(0,pr)
    if i==4:
     pr=E.Element('{'+A+'}rPr');pr.set('sz','1575');E.SubElement(pr,'{'+A+'}latin').set('typeface','Cambria Math');rr.insert(1,pr)
   node.append(m)
   for rp in r.findall('.//a:pPr/a:defRPr',NS):rp.set('sz','2250')
   data=E.tostring(r,xml_declaration=True,encoding='UTF-8');(D/f'small-label-{i}.xml').write_bytes(E.tostring(m,encoding='UTF-8'))
  out.writestr(name,data)
