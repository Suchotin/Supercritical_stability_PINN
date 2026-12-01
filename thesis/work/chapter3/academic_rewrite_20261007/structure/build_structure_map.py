from pathlib import Path
from zipfile import ZipFile
from lxml import etree
from hashlib import sha256
import json,re,difflib
out=Path('/Users/suchotin/pinn/thesis/work/chapter3/academic_rewrite_20261007/structure')
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','m':'http://schemas.openxmlformats.org/officeDocument/2006/math','wp':'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing','a':'http://schemas.openxmlformats.org/drawingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
a=json.loads((out/'original.json').read_text());b=json.loads((out/'revised.json').read_text())
source=Path('/Users/suchotin/Downloads/ВКР_доработанная_Word.docx')
refs=[]
pat=re.compile(r'(?:приложени[а-яё]*\s*[АБВГД](?:\.\d+(?:\.\d+)*)?|(?:пп?\.|пункт[а-яё]*|раздел[а-яё]*)\s*[123АБВГД]\.\d+(?:\.\d+)*|(?:рисунк[а-яё]*|таблиц[а-яё]*|формул[а-яё]*)\s*\(?[123АБВГД]\.\d+(?:\.\d+)*\)?|\([123АБВГД]\.\d+(?:\.\d+)*\))',re.I)
for doc,rows in [('original',a),('revised',b)]:
 for x in rows:
  if x['style']=='Equation':continue
  for m in pat.finditer(x['text']):
   refs.append({'document':doc,'body_i':x['i'],'style':x['style'],'ref':m.group(),'start':m.start(),'context':x['text'][max(0,m.start()-60):min(len(x['text']),m.end()+100)]})
(out/'all_cross_references.json').write_text(json.dumps(refs,ensure_ascii=False,indent=2))
(out/'revised_appendix_references.txt').write_text('\n'.join(f"body[{r['body_i']}] {r['ref']}: {r['context']}" for r in refs if r['document']=='revised' and re.search(r'[АБВГД]',r['ref'])))
# Exact styles and package inventory
with ZipFile(source) as z:
 styles=etree.fromstring(z.read('word/styles.xml')); root=etree.fromstring(z.read('word/document.xml'))
 inventories=[]
 for name in z.namelist():
  buf=z.read(name)
  mutable=name in ['word/document.xml','word/_rels/document.xml.rels','[Content_Types].xml','docProps/core.xml','docProps/app.xml'] or name.startswith('word/media/')
  inventories.append({'part':name,'bytes':len(buf),'sha256':sha256(buf).hexdigest(),'policy':'edit only when required for new content' if mutable else 'preserve by default'})
 (out/'package_inventory.json').write_text(json.dumps(inventories,ensure_ascii=False,indent=2))
 style_evidence={}
 for sid in ['Normal','BodyText','Heading1','Heading2','Heading3','Title','Equation','Where','Figure','ImageCaption','TableCaption','Bibliography','AppendixTitle']:
  s=styles.xpath(f'//w:style[@w:styleId="{sid}"]',namespaces=ns)
  if s:style_evidence[sid]=etree.tostring(s[0],pretty_print=True,encoding='unicode')
 style_evidence['docDefaults']=etree.tostring(styles.find('w:docDefaults',ns),pretty_print=True,encoding='unicode')
 style_evidence['sections']=[etree.tostring(x,pretty_print=True,encoding='unicode') for x in root.xpath('//w:sectPr',namespaces=ns)]
 style_evidence['headers_footers']={name:z.read(name).decode('utf-8') for name in z.namelist() if re.match(r'word/(header|footer)\d+\.xml$',name)}
 (out/'template_xml_evidence.json').write_text(json.dumps(style_evidence,ensure_ascii=False,indent=2))
# Human-readable compact diff excluding giant tables
ops=[]
for tag,i,j,k,l in difflib.SequenceMatcher(a=[x['text'] for x in a],b=[x['text'] for x in b],autojunk=False).get_opcodes():
 if tag=='equal':continue
 ops.append({'tag':tag,'original_range':[i,j],'revised_range':[k,l],'old':[x['text'][:500] for x in a[i:j] if x['tag']!='tbl'],'new':[x['text'][:500] for x in b[k:l] if x['tag']!='tbl']})
(out/'diff_blocks.json').write_text(json.dumps(ops,ensure_ascii=False,indent=2))
report={
'index_convention':'0-based XML body child indices; ranges [start,end) end exclusive, before any edits',
'base_document':str(source),'base_sha256':sha256(source.read_bytes()).hexdigest(),'base_pages':115,
'original_ranges':{'chapter1':[27,264],'chapter2':[264,392],'chapter3':[392,520],'conclusion':[520,521],'bibliography':[521,555],'appendixA':[555,560],'appendixB':[560,861],'appendixV':[861,891],'appendixG':[891,896],'appendixD':[896,898]},
'revised_ranges':{'abstracts':[0,8],'terminology':[8,11],'introduction':[11,33],'chapter1':[33,256],'chapter2':[256,435],'methods2_4':[395,430],'chapter3':[435,576],'conclusion':[576,587],'bibliography':[587,621],'appendixA':[621,626],'appendixB':[626,699],'appendixV':[699,710],'appendixG':[710,715],'appendixD':[715,724],'sectPr':[724,725]},
'revised_appendix_subranges':{'B1_linear_general':[628,649],'B2_tempa':[649,663],'B3_extra':[663,665],'B3_1_moved_note':[665,668],'B3_2_eigen_DAE':[668,682],'B3_3_moved_note':[682,684],'B3_4_onset':[684,693],'B4_EOS_extension':[693,699],'V1_verification':[701,710]},
'preserve_from_revised':[
'Added abstracts and conclusion as editable envelopes: keep structure and rewrite conclusions to match new evidence.',
'Chapter1 tightened 1.7 and removed unsupported architecture hypotheses: preserve.',
'Chapter2 now explicitly writes discrete residuals, DAE and reduced ODE and stationary equations in place; preserve validated equations and update crossreferences only.',
'Added 2.4 moves Richardson, MMS and pulse/mode definitions into main flow: improve and extend rather than restore old appendix-heavy structure.',
'Explicit source-informed window schedule qualification (body390) and same settings/separate training eachcase (body391): preserve.',
'Numerical model vs TEMPA distinction (body466) and no experimental validation caveat: preserve.',
'Figure selection improves legibility; replace results plots with new complete eightcase panels, avoiding old AppendixD dependency.'
],
'figure_counts':{'original_media_parts':33,'revised_media_parts':46},
'important_style_fixes':[{'i':395,'text':b[395]['text'],'from':'Heading3','to':'Heading2'},{'i':536,'text':b[536]['text'],'from':'Heading3','to':'Heading2'}],
'cross_reference_file':'all_cross_references.json',
'appendix_reference_file':'revised_appendix_references.txt',
'notes':['Many references are static text, not field links. Replacing chapter3 requires explicit regeneration of references/captions.','Preserve bib entries and source materials, do not change source attribution.','Original and Downloads input files must remain unchanged.']
}
(out/'structure_map.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('crossrefs',len(refs),'revised',sum(x['document']=='revised' for x in refs),'baseSHA',report['base_sha256'])
