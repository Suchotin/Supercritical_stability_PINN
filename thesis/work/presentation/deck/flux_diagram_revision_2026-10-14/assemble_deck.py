"""Insert the Artifact Tool authored body while retaining the original PPTX package.

Unrelated slides, slide layouts, masters, embedded fonts and original artwork are
copied byte for byte. Native text subscripts are serialized here because the
authoring facade does not expose the baseline property.
"""
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
import posixpath, re, json, hashlib

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[1]/'Prezentatsiya_VKR.pptx'
REPLACEMENT=HERE/'replacement-slide.pptx'
OUT=HERE/'candidate.pptx'
P='http://schemas.openxmlformats.org/presentationml/2006/main'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
REL='http://schemas.openxmlformats.org/package/2006/relationships'
CT='http://schemas.openxmlformats.org/package/2006/content-types'
ns={'p':P,'a':A}

def xml(data): return E.fromstring(data)
def dump(root): return E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
def relpath(part):
    d,b=posixpath.split(part)
    return f'{d}/_rels/{b}.rels'
def resolve(part,target): return target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(part),target))

with ZipFile(SOURCE) as z: original={n:z.read(n) for n in z.namelist()}
with ZipFile(REPLACEMENT) as z: repl={n:z.read(n) for n in z.namelist()}
data=dict(original)
src=xml(original['ppt/slides/slide9.xml']); src_tree=src.find('p:cSld/p:spTree',ns)
new=xml(repl['ppt/slides/slide1.xml']); new_tree=new.find('p:cSld/p:spTree',ns)
# Retain the latest source title shape and group transform exactly.
for obj in list(src_tree):
    ids=obj.xpath('.//p:cNvPr/@name',namespaces=ns)
    if E.QName(obj).localname not in ('nvGrpSpPr','grpSpPr') and ids!=['deck:lsfvp']:
        src_tree.remove(obj)
new_objects=[deepcopy(obj) for obj in new_tree if E.QName(obj).localname not in ('nvGrpSpPr','grpSpPr')]

for obj in new_objects:
    for e in obj.xpath('.//p:cNvPr',namespaces=ns): e.set('id',str(int(e.get('id'))+1000))
    # Convert Unicode subscript glyphs and Φf into editable baseline-adjusted runs.
    for para in obj.xpath('.//a:p',namespaces=ns):
        for run in list(para.findall(f'{{{A}}}r')):
            t=run.find(f'{{{A}}}t')
            if t is None or not any(c in (t.text or '') for c in ['ᵢ','ⱼ']) and 'Φf' not in (t.text or ''): continue
            val=(t.text or '').replace('Φf','Φ\ue000').replace('Gf','G\ue000').replace('hf','h\ue000')
            default=para.find(f'{{{A}}}pPr/{{{A}}}defRPr')
            base=run.find(f'{{{A}}}rPr')
            base=deepcopy(base if base is not None else default)
            if base is None: base=E.Element(f'{{{A}}}rPr')
            base.tag=f'{{{A}}}rPr'
            size=int(base.get('sz','1200'))
            idx=para.index(run)
            for part in re.split('([ᵢⱼ\ue000])',val):
                if not part: continue
                nr=E.Element(f'{{{A}}}r'); props=deepcopy(base)
                if part in ['ᵢ','ⱼ','\ue000']:
                    props.set('baseline','-25000'); props.set('sz',str(round(size*.75)))
                    part={'ᵢ':'i','ⱼ':'j','\ue000':'f'}[part]
                nr.append(props); nt=E.SubElement(nr,f'{{{A}}}t');nt.text=part
                nt.set('{http://www.w3.org/XML/1998/namespace}space','preserve')
                para.insert(idx,nr);idx+=1
            para.remove(run)
    src_tree.append(obj)

rels=xml(original['ppt/slides/_rels/slide9.xml.rels'])
for rel in list(rels):
    if not rel.get('Type','').endswith('/slideLayout'): rels.remove(rel)
new_rels=xml(repl['ppt/slides/_rels/slide1.xml.rels'])
cts=xml(original['[Content_Types].xml']); new_cts=xml(repl['[Content_Types].xml'])
ct_lookup={e.get('PartName').lstrip('/'):e.get('ContentType') for e in new_cts if E.QName(e).localname=='Override'}
mapping={'ppt/slides/slide1.xml':'ppt/slides/slide9.xml'}

def copy_part(part):
    if part in mapping: return mapping[part]
    pp=PurePosixPath(part)
    target=str(pp.parent/f'rev9fig_{pp.name}')
    assert target not in data
    mapping[part]=target
    data[target]=repl[part]
    if part in ct_lookup:
        E.SubElement(cts,f'{{{CT}}}Override',PartName='/'+target,ContentType=ct_lookup[part])
    rp=relpath(part)
    if rp in repl:
        rr=xml(repl[rp])
        for r in rr:
            if r.get('TargetMode')=='External':continue
            dest=copy_part(resolve(part,r.get('Target')))
            r.set('Target',posixpath.relpath(dest,posixpath.dirname(target)))
        data[relpath(target)]=dump(rr)
    return target

for r in new_rels:
    if r.get('Type','').endswith('/slideLayout'):continue
    dest=copy_part(resolve('ppt/slides/slide1.xml',r.get('Target')))
    nr=deepcopy(r);nr.set('Target',posixpath.relpath(dest,'ppt/slides'));rels.append(nr)

# In the new notes body retain the final deck's displayed slide number.
for part in list(data):
    if part.startswith('ppt/notesSlides/rev9fig_') and part.endswith('.xml'):
        root=xml(data[part])
        for t in root.xpath('//p:sp[p:nvSpPr/p:nvPr/p:ph[@type="sldNum"]]//a:t',namespaces=ns):t.text='9'
        data[part]=dump(root)

data['ppt/slides/slide9.xml']=dump(src)
data['ppt/slides/_rels/slide9.xml.rels']=dump(rels)
data['[Content_Types].xml']=dump(cts)
with ZipFile(OUT,'w',ZIP_DEFLATED) as z:
    for k,v in data.items():z.writestr(k,v)

changed=[n for n in original if original[n]!=data[n]]
assert set(changed)=={'ppt/slides/slide9.xml','ppt/slides/_rels/slide9.xml.rels','[Content_Types].xml'},changed
proof={'source':str(SOURCE),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'changed_original_parts':changed,'all_other_original_parts_unchanged':True,'added_parts':[n for n in data if n not in original],'slide_count':16}
(HERE/'preservation-check.json').write_text(json.dumps(proof,indent=2,ensure_ascii=False))
print(json.dumps({'candidate':str(OUT),'unchanged_original_parts':len(original)-len(changed),'changed_original_parts':changed},ensure_ascii=False))
