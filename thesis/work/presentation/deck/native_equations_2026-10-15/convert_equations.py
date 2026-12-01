from pathlib import Path
import json,re,subprocess,os
from lxml import etree
D=Path(__file__).resolve().parent
ns='http://www.w3.org/1998/Math/MathML'
items=json.loads((D/'equation_mapping.json').read_text())
pre=r'''\documentclass{article}
\usepackage[T2A]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[russian,english]{babel}
\usepackage{amsmath,amssymb}
\usepackage{xcolor}
\definecolor{accent}{HTML}{0055BB}
\definecolor{ink}{HTML}{1E1E1E}
\begin{document}
'''
tex=pre+'\n\n'.join('\\[\n'+x['latex']+'\n\\]' for x in items)+'\n\\end{document}\n'
(D/'all_native.tex').write_text(tex)
env=os.environ.copy();env['PATH']='/Library/TeX/texbin:'+env['PATH']
r=subprocess.run(['/Library/TeX/texbin/make4ht','-f','html5','all_native.tex','mathml'],cwd=D,env=env,capture_output=True,text=True)
(D/'convert.log').write_text(r.stdout+r.stderr)
if r.returncode:raise RuntimeError(r.stdout+r.stderr)
html=(D/'all_native.html').read_text()
raws=re.findall(r'<math\b.*?</math>',html,flags=re.S)
assert len(raws)==len(items),(len(raws),len(items))
xsl=etree.XSLT(etree.parse('/Applications/Microsoft Word.app/Contents/Resources/mathml2omml.xsl'))
out=[]
for item,raw in zip(items,raws):
 el=etree.fromstring(raw.encode(),parser=etree.XMLParser(remove_comments=True))
 for node in el.iter():
  if node.tag in ('mi','mo','mn') and node.text: node.text=node.text.strip()
  if node.tail and not node.tail.strip():node.tail=None
  if node.text and not node.text.strip():node.text=None
 for node in list(el.iter('mrow'))[::-1]:
  if len(node)>=3 and node[0].tag=='mo' and node[-1].tag=='mo' and node[0].attrib.get('fence')=='true' and node[-1].attrib.get('fence')=='true':
   start,end=node[0].text,node[-1].text
   node.remove(node[-1]);node.remove(node[0]);node.tag='mfenced';node.set('open',start or'');node.set('close',end or'');node.set('separators','')
 for node in el.iter():node.tag='{'+ns+'}'+node.tag
 mm=etree.tostring(el,encoding='unicode')
 om=xsl(el)
 out.append({**item,'mathml':mm,'omml':etree.tostring(om,encoding='unicode')})
(D/'converted_equations.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print('Converted',len(out),'equations to MathML and native OMML')
