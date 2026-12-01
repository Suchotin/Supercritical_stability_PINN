from pathlib import Path
from lxml import etree
import json
D=Path(__file__).resolve().parent
M='http://schemas.openxmlformats.org/officeDocument/2006/math'
ns={'m':M}
def tag(t):return '{'+M+'}'+t
xs=json.loads((D/'converted_equations.json').read_text())
for v in xs:
 r=etree.fromstring(v['omml'].encode())
 for eq in list(r.xpath('.//m:eqArr',namespaces=ns)):
  ma=etree.Element(tag('m'));mp=etree.SubElement(ma,tag('mPr'));mcs=etree.SubElement(mp,tag('mcs'));mc=etree.SubElement(mcs,tag('mc'));mcp=etree.SubElement(mc,tag('mcPr'));etree.SubElement(mcp,tag('count')).set(tag('val'),'1');etree.SubElement(mcp,tag('mcJc')).set(tag('val'),'center')
  for e in eq.findall(tag('e')):
   mr=etree.SubElement(ma,tag('mr'));mr.append(e)
  eq.getparent().replace(eq,ma)
 v['omml_compatible']=etree.tostring(r,encoding='unicode')
(D/'converted_equations.json').write_text(json.dumps(xs,ensure_ascii=False,indent=2)+'\n')
p=D/'patch_complex.py';s=p.read_text().replace("['omml'].encode()","['omml_compatible'].encode()");p.write_text(s)
