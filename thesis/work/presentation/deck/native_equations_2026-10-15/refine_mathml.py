from pathlib import Path
from lxml import etree
import json,copy
D=Path(__file__).resolve().parent
xs=json.loads((D/'converted_equations.json').read_text())
MM='http://www.w3.org/1998/Math/MathML';M='http://schemas.openxmlformats.org/officeDocument/2006/math';q=lambda t:'{'+MM+'}'+t;tag=lambda t:'{'+M+'}'+t
xsl=etree.XSLT(etree.parse('/Applications/Microsoft Word.app/Contents/Resources/mathml2omml.xsl'))
def inherit(n,variant=None):
 var=n.get('mathvariant',variant)
 if var is not None and n.tag in [q('mi'),q('mo'),q('mn')]:n.set('mathvariant',var)
 for ch in n:inherit(ch,var)
for i,x in enumerate(xs):
 el=etree.fromstring(x['mathml'].encode());inherit(el)
 for n in el.iter(q('mspace')):
  w=n.get('width','0em');klass=n.get('class','')
  txt='\u2003\u2003' if w=='2em' or klass=='qquad' else '\u2003' if w=='1em' or klass=='quad' else '\u2009' if not w.startswith('-') else ''
  n.tag=q('mtext');n.attrib.clear();n.text=txt
 # Join a preceding integer digit into the powered number base, e.g. 1 + 0^-3 -> 10^-3.
 for sup in list(el.iter(q('msup'))):
  prev=sup.getprevious()
  if prev is None or prev.tag!=q('mn')or not(prev.text or'').isdigit():continue
  b=sup[0];bn=b[0] if b.tag==q('mrow')and len(b)==1 else b
  if bn.tag==q('mn') and (bn.text or'').isdigit():bn.text=prev.text+bn.text;prev.getparent().remove(prev)
 if x.get('picture_name')=='Picture 1025' and x.get('slide_number')==9:
  row=el.find(q('mrow'));children=list(row)
  left=next(c for c in children if c.tag==q('mstyle') and c.find('.//'+q('mfenced')) is not None and c.find('.//'+q('mfenced')).get('open')=='[')
  sup=next(c for c in children if c.tag==q('msup') and c.find('.//'+q('mfenced')) is not None and c.find('.//'+q('mfenced')).get('open')==']')
  li,si=children.index(left),children.index(sup)
  fence=etree.Element(q('mfenced'),open='[',close=']',separators='');body=etree.SubElement(fence,q('mrow'))
  for c in children[li+1:si]:row.remove(c);body.append(c)
  base=sup[0];base.clear();base.append(fence);row.remove(left)
 x['mathml']=etree.tostring(el,encoding='unicode')
 r=xsl(el).getroot()
 # Word's MathML XSL occasionally drops inherited script style even on explicit mi.
 if x.get('picture_name')in('eq_pinn_loss','eq_loss'):
  for mr in r.iter(tag('r')):
   mt=mr.find(tag('t'))
   if mt is not None and mt.text=='L':
    rp=mr.find(tag('rPr'))
    if rp is None:rp=etree.Element(tag('rPr'));mr.insert(0,rp)
    scr=rp.find(tag('scr'))
    if scr is None:scr=etree.SubElement(rp,tag('scr'))
    scr.set(tag('val'),'script')
 for mt in r.iter(tag('t')):
  if mt.text and ('\u2003'in mt.text or'\u2009'in mt.text):mt.set('{http://www.w3.org/XML/1998/namespace}space','preserve')
 x['omml']=etree.tostring(r,encoding='unicode')
 for eq in list(r.xpath('.//m:eqArr',namespaces={'m':M})):
  ma=etree.Element(tag('m'));mp=etree.SubElement(ma,tag('mPr'));mcs=etree.SubElement(mp,tag('mcs'));mc=etree.SubElement(mcs,tag('mc'));mcp=etree.SubElement(mc,tag('mcPr'));etree.SubElement(mcp,tag('count')).set(tag('val'),'1');etree.SubElement(mcp,tag('mcJc')).set(tag('val'),'center')
  for e in eq.findall(tag('e')):etree.SubElement(ma,tag('mr')).append(e)
  eq.getparent().replace(eq,ma)
 x['omml_compatible']=etree.tostring(r,encoding='unicode')
(D/'converted_equations.json').write_text(json.dumps(xs,ensure_ascii=False,indent=2)+'\n')
print('Refined',len(xs),'equations')
