from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
D=Path(__file__).resolve().parent
M='http://schemas.openxmlformats.org/officeDocument/2006/math'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
NS={'m':M,'a14':'http://schemas.microsoft.com/office/drawing/2010/main','a':A}
mt=lambda x:'{'+M+'}'+x
at=lambda x:'{'+A+'}'+x
with ZipFile(D.parent/'complex-normalized.pptx') as z:
 orig=E.fromstring(z.read('ppt/slides/slide3.xml'))
 omml=orig.find('.//a14:m',NS)[0]
 with ZipFile(D/'brace-variants.pptx','w',compression=ZIP_DEFLATED) as out:
  for name in z.namelist():
   data=z.read(name)
   if name in [f'ppt/slides/slide{i}.xml' for i in range(1,5)]:
    i=int(name.split('slide')[-1].split('.')[0]);r=E.fromstring(data);node=r.find('.//a14:m',NS)
    for child in list(node):node.remove(child)
    m=deepcopy(omml)
    for gc in m.findall('.//'+mt('groupChrPr')):
     if i==2:
      ctrl=E.SubElement(gc,mt('ctrlPr'));rp=E.SubElement(ctrl,at('rPr'));rp.set('sz','2250');rp.set('i','0');E.SubElement(rp,at('latin')).set('typeface','Cambria Math');E.SubElement(rp,at('ea')).set('typeface','Cambria Math');E.SubElement(rp,at('cs')).set('typeface','Cambria Math')
     if i==3:
      for child in list(gc):gc.remove(child)
     if i==4:
      gc.find(mt('vertJc')).set(mt('val'),'bot')
    node.append(m);data=E.tostring(r,xml_declaration=True,encoding='UTF-8')
   out.writestr(name,data)
