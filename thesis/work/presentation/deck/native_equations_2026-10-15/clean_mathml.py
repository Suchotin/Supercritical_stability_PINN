from lxml import etree
from pathlib import Path
import re,json
root=Path(__file__).parent
html=(root/'mathml_proof.html').read_text()
clean=[]
for raw in re.findall(r'<math\b.*?</math>',html,flags=re.S):
 el=etree.fromstring(raw.encode(),parser=etree.XMLParser(remove_comments=True))
 for node in el.iter():
  if node.tag in ('mi','mo','mn','mtext') and node.text:
   node.text=node.text.strip()
  if node.tag=='mspace':
   node.tag='mtext'; node.text='\u2003' if node.attrib.get('width')=='1em' else '\u2009';node.attrib.clear()
  if node.tail and not node.tail.strip():node.tail=None
  if node.text and not node.text.strip():node.text=None
 for node in list(el.iter('mrow'))[::-1]:
  if len(node)>=3 and node[0].tag=='mo' and node[-1].tag=='mo' and node[0].attrib.get('fence')=='true' and node[-1].attrib.get('fence')=='true':
   start,end=node[0].text,node[-1].text
   node.remove(node[-1]);node.remove(node[0]);node.tag='mfenced';node.set('open',start or'');node.set('close',end or'');node.set('separators','')
 clean.append(etree.tostring(el,encoding='unicode'))
(root/'clean-mathml.json').write_text(json.dumps(clean,ensure_ascii=False))
