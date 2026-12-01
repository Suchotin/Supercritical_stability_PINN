from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
import re,unicodedata
D=Path(__file__).resolve().parent
SOURCE=D.parent.parent.parent/'output/Prezentatsiya_VKR_editable_formulas_2026-10-15.pptx'
A='http://schemas.openxmlformats.org/drawingml/2006/main';M='http://schemas.openxmlformats.org/officeDocument/2006/math';A14='http://schemas.microsoft.com/office/drawing/2010/main';P='http://schemas.openxmlformats.org/presentationml/2006/main'
NS={'a':A,'m':M,'a14':A14,'p':P};q=lambda n,t:'{'+n+'}'+t

def fonts(rp,name):
 for local in ['latin','ea','cs']:
  x=rp.find(q(A,local))
  if x is None:x=E.SubElement(rp,q(A,local))
  x.set('typeface',name)

def patch(root):
 for sp in root.findall('.//p:sp',NS):
  math=sp.find('.//a14:m',NS)
  if math is None:continue
  for rp in sp.findall('.//a:defRPr',NS):fonts(rp,'Cambria Math')
  for run in list(math.findall('.//m:r',NS)):
   text=run.find(q(M,'t'))
   if text is None or not text.text:continue
   mp=run.find(q(M,'rPr'));scr=mp.find(q(M,'scr')) if mp is not None else None
   if scr is not None and scr.get(q(M,'val')) not in ('roman',None):continue
   if any(c in text.text for c in 'ℒ∑∫∏√∂∇∞∈∉∪∩≤≥≠≈±→⇒'):
    continue
   normal=mp is not None and mp.find(q(M,'nor')) is not None
   st=mp.find(q(M,'sty')) if mp is not None else None;style=st.get(q(M,'val')) if st is not None else None
   groups=[]
   for c in text.text:
    # Preserve known upright/italic styling; otherwise math letters italic, digits/punctuation upright.
    it=False if normal or style in ('p','b') else True if style in ('i','bi') else c.isalpha()
    bold=style in ('b','bi')
    if groups and groups[-1][1:]==(it,bold,normal or c.isalnum()):groups[-1]=(groups[-1][0]+c,it,bold,normal or c.isalnum())
    else:groups.append((c,it,bold,normal or c.isalnum()))
   parent=run.getparent();ix=parent.index(run)
   for string,it,bold,convert in groups:
    rr=deepcopy(run);rr.find(q(M,'t')).text=string
    if not convert:
     ap=rr.find(q(A,'rPr'))
     if ap is not None:fonts(ap,'Cambria Math')
     parent.insert(ix,rr);ix+=1
     continue
    prop=rr.find(q(M,'rPr'))
    if prop is None:prop=E.Element(q(M,'rPr'));rr.insert(0,prop)
    for ch in list(prop):
     if ch.tag in (q(M,'scr'),q(M,'sty'),q(M,'nor')):prop.remove(ch)
    E.SubElement(prop,q(M,'nor'))
    ap=rr.find(q(A,'rPr'))
    if ap is None:ap=E.Element(q(A,'rPr'));rr.insert(1,ap)
    ap.set('i','1' if it else '0');ap.set('b','1' if bold else '0');fonts(ap,'Times New Roman')
    parent.insert(ix,rr);ix+=1
   parent.remove(run)

with ZipFile(SOURCE) as z,ZipFile(D/'times-letters.pptx','w',ZIP_DEFLATED) as out:
 for name in z.namelist():
  data=z.read(name)
  if re.fullmatch(r'ppt/slides/slide\d+\.xml',name):
   root=E.fromstring(data);patch(root);data=E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
  out.writestr(name,data)
print(D/'times-letters.pptx')
