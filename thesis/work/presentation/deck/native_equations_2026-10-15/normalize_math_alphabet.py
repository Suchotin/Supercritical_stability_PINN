from pathlib import Path
from lxml import etree
import json,unicodedata,copy
D=Path(__file__).resolve().parent
M='http://schemas.openxmlformats.org/officeDocument/2006/math';tag=lambda s:'{'+M+'}'+s

def norm(s):
 root=etree.fromstring(s.encode())
 for run in list(root.iter(tag('r'))):
  t=run.find(tag('t'))
  if t is None or not t.text:continue
  groups=[]
  for c in t.text:
   name=unicodedata.name(c,'');style=None;v=c
   if 'MATHEMATICAL' in name or (0x2100<=ord(c)<=0x214f and ('SCRIPT' in name or 'DOUBLE-STRUCK' in name or 'BLACK-LETTER' in name)):
    v=unicodedata.normalize('NFKC',c)
    scr='script' if 'SCRIPT' in name else 'double-struck' if 'DOUBLE-STRUCK' in name else 'fraktur' if ('FRAKTUR' in name or 'BLACK-LETTER' in name) else 'sans-serif' if 'SANS-SERIF' in name else 'monospace' if 'MONOSPACE' in name else 'roman'
    sty='bi' if 'BOLD' in name and 'ITALIC' in name else 'b' if 'BOLD' in name else 'i' if 'ITALIC' in name else 'p'
    style=(scr,sty)
   if groups and groups[-1][0]==style:groups[-1]=(style,groups[-1][1]+v)
   else:groups.append((style,v))
  if not any(style for style,v in groups):continue
  parent=run.getparent();idx=parent.index(run)
  for style,value in groups:
   nr=copy.deepcopy(run);nt=nr.find(tag('t'));nt.text=value
   if style:
    rp=nr.find(tag('rPr'))
    if rp is None:rp=etree.Element(tag('rPr'));nr.insert(0,rp)
    for tn,val in [('scr',style[0]),('sty',style[1])]:
     x=rp.find(tag(tn))
     if x is None:x=etree.SubElement(rp,tag(tn))
     x.set(tag('val'),val)
   parent.insert(idx,nr);idx+=1
  parent.remove(run)
 return etree.tostring(root,encoding='unicode')
xs=json.loads((D/'converted_equations.json').read_text())
for x in xs:
 for k in ['omml','omml_compatible']:x[k]=norm(x[k])
(D/'converted_equations.json').write_text(json.dumps(xs,ensure_ascii=False,indent=2)+'\n')
print('Normalized mathematical alphabets for',len(xs),'equations')
