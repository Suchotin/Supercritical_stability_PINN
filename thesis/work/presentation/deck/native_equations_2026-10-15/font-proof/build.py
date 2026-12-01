from pathlib import Path
from lxml import etree
import zipfile,json,copy
D=Path(__file__).resolve().parent;A='http://schemas.openxmlformats.org/drawingml/2006/main';M='http://schemas.openxmlformats.org/officeDocument/2006/math';A14='http://schemas.microsoft.com/office/drawing/2010/main';P='http://schemas.openxmlformats.org/presentationml/2006/main';ns={'a':A,'p':P,'a14':A14,'m':M}
q=lambda n,t:'{'+n+'}'+t
om=json.loads((D.parent/'converted_equations.json').read_text())[0]['omml_compatible']
def setfont(rp,font):
 for n in ['latin','ea','cs']:
  r=rp.find(q(A,n))
  if r is None:r=etree.SubElement(rp,q(A,n))
  r.set('typeface',font)
with zipfile.ZipFile(D/'base.pptx')as zi,zipfile.ZipFile(D/'font-variants.pptx','w',zipfile.ZIP_DEFLATED)as zo:
 for name in zi.namelist():
  data=zi.read(name)
  if name.startswith('ppt/slides/slide')and name.endswith('.xml')and'/_rels/'not in name:
   idx=int(name.split('slide')[-1].split('.')[0])-1;font=['Cambria Math','STIX Two Math','STIX Two Math','STIX Two Math','Times New Roman','Latin Modern Math'][idx]
   root=etree.fromstring(data);shape=root.xpath('//p:sp[p:nvSpPr/p:cNvPr[@name="math"]]',namespaces=ns)[0];am=shape.find('.//'+q(A14,'m'))
   for c in list(am):am.remove(c)
   am.append(etree.fromstring(om.encode()))
   for rp in shape.findall('.//'+q(A,'defRPr')):setfont(rp,font)
   if idx>=2:
    for run in am.findall('.//'+q(M,'r')):
     rp=run.find(q(A,'rPr'))
     if rp is None:rp=etree.Element(q(A,'rPr'));run.insert(1 if run.find(q(M,'rPr'))is not None else 0,rp)
     setfont(rp,font)
   if idx>=3:
    for el in list(am.iter()):
     if not isinstance(el.tag,str)or not el.tag.startswith('{'+M+'}'):continue
     local=etree.QName(el).localname
     if local in ['f','d','rad','acc','bar','groupChr','sSub','sSup','sSubSup','nary','m','eqArr','limLow','limUpp','func']:
      prop=el.find(q(M,local+'Pr'))
      if prop is None:prop=etree.Element(q(M,local+'Pr'));el.insert(0,prop)
      cp=prop.find(q(M,'ctrlPr'))
      if cp is None:cp=etree.SubElement(prop,q(M,'ctrlPr'))
      rp=etree.SubElement(cp,q(A,'rPr'));setfont(rp,font)
   data=etree.tostring(root,encoding='UTF-8',xml_declaration=True)
  zo.writestr(name,data)
print('Built six font proof variants')
