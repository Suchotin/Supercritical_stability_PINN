from pathlib import Path
from zipfile import ZipFile
from lxml import etree
import json,re,collections
out=Path(__file__).parent;p=Path('/Users/suchotin/pinn/thesis/review/ВКР_переработанная_верификация_2026-10-07.docx')
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','m':'http://schemas.openxmlformats.org/officeDocument/2006/math','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
with ZipFile(p) as z:
 r=etree.fromstring(z.read('word/document.xml'));b=r.find('w:body',ns);data=[]
 for i,e in enumerate(b):
  s=e.xpath('./w:pPr/w:pStyle/@w:val',namespaces=ns);t=''.join(e.xpath('.//w:t/text()|.//m:t/text()',namespaces=ns))
  data.append(dict(i=i,tag=etree.QName(e).localname,style=s[0] if s else '',text=t))
 (out/'new.json').write_text(json.dumps(data,ensure_ascii=False,indent=2));(out/'new.txt').write_text('\n'.join(f"[{x['i']}] ({x['style']}) {x['text']}" for x in data))
 print('headings')
 for x in data:
  if 'Heading' in x['style']:print(x['i'],x['style'],x['text'])
 print('APPENDIX MENTIONS')
 for x in data:
  if re.search('приложен|[БВГД]\\.\\d',x['text'],re.I):print(x['i'],x['text'][:700])
 print('duplicatepPr',len(r.xpath('//w:p[count(w:pPr)>1]',namespaces=ns)),'emptyomath',len(r.xpath('//m:oMath[not(.//m:t)]',namespaces=ns)))
 eqs=[];figs=[];tabs=[]
 for x in data:
  if x['style']=='Equation':eqs.extend(re.findall(r'\(([123АБВГД]\.\d+)\)',x['text']))
  if x['style'] in ['ImageCaption','TableCaption']:
   for label in re.findall(r'(?:Рисунок|Таблица)\s+([123АБВГД]\.\d+)',x['text']):
    (figs if x['style']=='ImageCaption' else tabs).append(label)
 print('EqLabels',eqs,'dups',[x for x,n in collections.Counter(eqs).items() if n>1]);print('Figures',figs);print('Tables',tabs)
 eqset=set(eqs)
 refs=[]
 for x in data:
  if x['style']=='Equation':continue
  for ref in re.findall(r'\(([123АБВГД]\.\d+)\)',x['text']):
   if ref not in eqset:refs.append((x['i'],ref,x['text'][:160]))
 print('MissingEqRefs',refs)
 print('Comments',len(etree.fromstring(z.read('word/comments.xml')).findall('w:comment',ns)))
 print('commentidsUsed',r.xpath('//w:commentRangeStart/@w:id',namespaces=ns))
 print('Bibliography')
 for x in data:
  if x['style']=='Bibliography': print(x['i'],x['text'][:200])
