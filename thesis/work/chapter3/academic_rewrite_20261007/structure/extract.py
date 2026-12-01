from pathlib import Path
from zipfile import ZipFile
from lxml import etree
import json,difflib,re
out=Path('/Users/suchotin/pinn/thesis/work/chapter3/academic_rewrite_20261007/structure')
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
paths={'original':Path('/Users/suchotin/pinn/thesis/review/ВКР_для_правок_2026-10-06.docx'),'revised':Path('/Users/suchotin/Downloads/ВКР_доработанная_Word.docx')}
data={}
for key,path in paths.items():
 with ZipFile(path) as z:
  root=etree.fromstring(z.read('word/document.xml')); body=root.find('w:body',ns); rows=[]
  for i,e in enumerate(body):
   texts=e.xpath('.//w:t|.//m:t',namespaces=ns)
   txt=''.join(t.text or '' for t in texts)
   st=e.xpath('./w:pPr/w:pStyle/@w:val',namespaces=ns)
   rows.append({'i':i,'tag':etree.QName(e).localname,'style':st[0] if st else None,'text':txt,'formulas':[''.join(x.itertext()) for x in e.xpath('.//m:oMath',namespaces=ns)],'bookmarks':e.xpath('.//w:bookmarkStart/@w:name',namespaces=ns),'instr':e.xpath('.//w:instrText/text()',namespaces=ns)})
  (out/(key+'.xml')).write_bytes(etree.tostring(root,pretty_print=True,encoding='utf8'))
  (out/(key+'.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2))
  (out/(key+'.txt')).write_text('\n'.join(f"[{r['i']}] ({r['tag']},{r['style']}) {r['text']}" for r in rows))
  data[key]=rows
  print(key,len(rows),'paragraphs',len(root.xpath('//w:p',namespaces=ns)),'math',len(root.xpath('//m:oMath',namespaces=ns)),'images',len([n for n in z.namelist() if n.startswith('word/media/')]))
  for r in rows:
   if r['style'] and re.search(r'heading|title',r['style'],re.I): print(r['i'],r['style'],r['text'][:160])
a=[r['text'] for r in data['original']];b=[r['text'] for r in data['revised']]
(out/'text_diff.txt').write_text('\n'.join(difflib.unified_diff(a,b,fromfile='original',tofile='revised',lineterm='')))
