from pathlib import Path
from lxml import etree
import json,subprocess,os,re
D=Path(__file__).resolve().parent
latex=r'''\begin{gathered}
G_{j-1/2}=G_{j-1},\quad h_{j-1/2}=h_{j-1},\qquad G_{j+1/2}=G_j,\quad h_{j+1/2}=h_j,\\[4pt]
G_0=G_{\mathrm{in}},\quad h_0=h_{\mathrm{in}},\qquad G_N=G_{\mathrm{out}},\quad h_N=h_{\mathrm{out}}.
\end{gathered}'''
(D/'faces_native.tex').write_text(r'\documentclass{article}\usepackage{amsmath}\begin{document}\['+latex+r'\]\end{document}'+'\n')
env=os.environ.copy();env['PATH']='/Library/TeX/texbin:'+env['PATH']
r=subprocess.run(['/Library/TeX/texbin/make4ht','-f','html5','faces_native.tex','mathml'],cwd=D,env=env,capture_output=True,text=True)
if r.returncode:raise RuntimeError(r.stdout+r.stderr)
raw=re.search(r'<math\b.*?</math>',(D/'faces_native.html').read_text(),flags=re.S).group()
el=etree.fromstring(raw.encode(),etree.XMLParser(remove_comments=True))
for n in el.iter():
 if n.tag in ('mi','mo','mn')and n.text:n.text=n.text.strip()
 if n.tail and not n.tail.strip():n.tail=None
 if n.text and not n.text.strip():n.text=None
 n.tag='{http://www.w3.org/1998/Math/MathML}'+n.tag
xsl=etree.XSLT(etree.parse('/Applications/Microsoft Word.app/Contents/Resources/mathml2omml.xsl'))
r=xsl(el).getroot();omml=etree.tostring(r,encoding='unicode')
M='http://schemas.openxmlformats.org/officeDocument/2006/math';tag=lambda t:'{'+M+'}'+t
for eq in list(r.xpath('.//m:eqArr',namespaces={'m':M})):
 ma=etree.Element(tag('m'));mp=etree.SubElement(ma,tag('mPr'));mcs=etree.SubElement(mp,tag('mcs'));mc=etree.SubElement(mcs,tag('mc'));mcp=etree.SubElement(mc,tag('mcPr'));etree.SubElement(mcp,tag('count')).set(tag('val'),'1');etree.SubElement(mcp,tag('mcJc')).set(tag('val'),'center')
 for e in eq.findall(tag('e')):etree.SubElement(ma,tag('mr')).append(e)
 eq.getparent().replace(eq,ma)
item={'slide_number':10,'picture_name':'eq_faces_new','latex':latex,'mathml':etree.tostring(el,encoding='unicode'),'omml':omml,'omml_compatible':etree.tostring(r,encoding='unicode'),'classification':'new_native_equation'}
xs=json.loads((D/'converted_equations.json').read_text());xs=[x for x in xs if x.get('picture_name')!='eq_faces_new'];xs.append(item)
(D/'converted_equations.json').write_text(json.dumps(xs,ensure_ascii=False,indent=2)+'\n')
print('Added faces, total',len(xs))
