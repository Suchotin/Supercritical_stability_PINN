from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
import posixpath,re,json,hashlib

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'source-original.pptx'
P='http://schemas.openxmlformats.org/presentationml/2006/main'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
REL='http://schemas.openxmlformats.org/package/2006/relationships'
CT='http://schemas.openxmlformats.org/package/2006/content-types'
NS={'p':P,'a':A,'r':R}
def xml(data):return E.fromstring(data)
def dump(root):return E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
def rp(part):d,b=posixpath.split(part);return f'{d}/_rels/{b}.rels'
def resolve(part,target):return target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(part),target))
with ZipFile(SOURCE) as z:original={n:z.read(n) for n in z.namelist()}
with ZipFile(ROOT/'replacement-slides.pptx') as z:repl={n:z.read(n) for n in z.namelist()}
data=dict(original);cts=xml(data['[Content_Types].xml']);newcts=xml(repl['[Content_Types].xml'])
ctmap={e.get('PartName').lstrip('/'):e.get('ContentType') for e in newcts if E.QName(e).localname=='Override'}
extensions={e.get('Extension') for e in cts if E.QName(e).localname=='Default'}
for e in newcts:
    if E.QName(e).localname=='Default' and e.get('Extension') not in extensions:cts.append(deepcopy(e))
mapping={f'ppt/slides/slide{k}.xml':f'ppt/slides/slide{v}.xml' for k,v in {1:10,2:19,3:20,4:9}.items()}
def copy_part(part):
    if part in mapping:return mapping[part]
    pp=PurePosixPath(part);dest=str(pp.parent/f'narrative_{pp.name}')
    assert dest not in data,dest
    mapping[part]=dest;data[dest]=repl[part]
    if part in ctmap:E.SubElement(cts,f'{{{CT}}}Override',PartName='/'+dest,ContentType=ctmap[part])
    if rp(part) in repl:
        rr=xml(repl[rp(part)])
        for e in rr:
            if e.get('TargetMode')=='External':continue
            e.set('Target',posixpath.relpath(copy_part(resolve(part,e.get('Target'))),posixpath.dirname(dest)))
        data[rp(dest)]=dump(rr)
    return dest

tokens={'Gf':('G','f'),'Φf':('Φ','f'),'hf':('h','f'),'Gin':('G','in'),'hin':('h','in'),'I_N':('I','N'),'Δpch':('Δp','ch'),'R_E,j':('R','E,j'),'Rₘ,ⱼ':('R','m,j'),'Rₚ':('R','p'),'G̃f':('G̃','f'),'rE,j':('r','E,j'),'Kout':('K','out'),'NSPC':('N','SPC')}
subs={'ᵢ':'i','ⱼ':'j','ₖ':'k','ᵥ':'v','ₑ':'e','ₛ':'s','₀':'0','₁':'1','₂':'2','ₘ':'m','ₚ':'p'}
pat=re.compile('('+'|'.join(map(re.escape,sorted(tokens,key=len,reverse=True)))+'|['+''.join(subs)+'])')
def native_math(root):
 for para in root.xpath('.//a:p',namespaces=NS):
  for run in list(para.findall(f'{{{A}}}r')):
   t=run.find(f'{{{A}}}t');value='' if t is None else t.text or ''
   if not pat.search(value):continue
   default=para.find(f'{{{A}}}pPr/{{{A}}}defRPr');base=run.find(f'{{{A}}}rPr')
   base=deepcopy(base if base is not None else default)
   if base is None:base=E.Element(f'{{{A}}}rPr')
   base.tag=f'{{{A}}}rPr';size=int(base.get('sz','1150'));at=para.index(run)
   for token in pat.split(value):
    if not token:continue
    segments=[(token,False,False)]
    if token in tokens:segments=[(tokens[token][0],False,True),(tokens[token][1],True,True)]
    elif token in subs:segments=[(subs[token],True,True)]
    for content,sub,math in segments:
     nr=E.Element(f'{{{A}}}r');pr=deepcopy(base)
     if sub:pr.set('baseline','-25000');pr.set('sz',str(round(size*.75)))
     if math:
      pr.set('i','1');lat=pr.find(f'{{{A}}}latin')
      if lat is None:lat=E.SubElement(pr,f'{{{A}}}latin')
      lat.set('typeface','Times New Roman')
     nr.append(pr);nt=E.SubElement(nr,f'{{{A}}}t');nt.text=content;nt.set('{http://www.w3.org/XML/1998/namespace}space','preserve')
     para.insert(at,nr);at+=1
   para.remove(run)

def set_text(shape,text):
    body=shape.find('p:txBody',NS);paras=body.findall('a:p',NS);first=paras[0]
    base=first.find('a:r/a:rPr',NS)
    if base is None:base=first.find('a:pPr/a:defRPr',NS)
    base=deepcopy(base) if base is not None else E.Element(f'{{{A}}}rPr');base.tag=f'{{{A}}}rPr'
    pp=first.find('a:pPr',NS);pp=deepcopy(pp) if pp is not None else None
    for p in paras:body.remove(p)
    for line in text.split('\n'):
        p=E.SubElement(body,f'{{{A}}}p')
        if pp is not None:p.append(deepcopy(pp))
        r=E.SubElement(p,f'{{{A}}}r');r.append(deepcopy(base));E.SubElement(r,f'{{{A}}}t').text=line

def patch_text(fileno,changes):
    part=f'ppt/slides/slide{fileno}.xml';root=xml(data[part])
    for name,val in changes.items():
        hits=root.xpath(f'.//p:sp[p:nvSpPr/p:cNvPr[@name="{name}"]]',namespaces=NS);assert len(hits)==1,(fileno,name)
        set_text(hits[0],val);native_math(hits[0])
    data[part]=dump(root)

titles={10:'Дискретная модель канала',19:'Численное решение общей модели',20:'PINN: невязки массы, энергии и импульса',9:'Общие потоки и глобальные балансы'}
for k,destnum in {1:10,2:19,3:20,4:9}.items():
    part=f'ppt/slides/slide{destnum}.xml';replpart=f'ppt/slides/slide{k}.xml'
    root=xml(original['ppt/slides/slide9.xml']);tree=root.find('p:cSld/p:spTree',NS)
    for obj in list(tree):
        if E.QName(obj).localname in ('nvGrpSpPr','grpSpPr'):continue
        if obj.xpath('.//p:cNvPr/@name',namespaces=NS)==['deck:lsfvp']:
            set_text(obj,titles[destnum]);obj.find('p:nvSpPr/p:cNvPr',NS).set('name',f'deck:narrative_{destnum}')
        else:tree.remove(obj)
    rels=xml(original['ppt/slides/_rels/slide9.xml.rels'])
    for e in list(rels):
        if not e.get('Type','').endswith('/slideLayout'):rels.remove(e)
    ridmap={}
    for i,rr in enumerate(xml(repl[rp(replpart)]),101):
        if rr.get('Type','').endswith('/slideLayout'):continue
        nr=deepcopy(rr);ridmap[rr.get('Id')]=f'rId{i}';nr.set('Id',f'rId{i}')
        if rr.get('TargetMode')!='External':nr.set('Target',posixpath.relpath(copy_part(resolve(replpart,rr.get('Target'))),'ppt/slides'))
        rels.append(nr)
    for obj in xml(repl[replpart]).find('p:cSld/p:spTree',NS):
        if E.QName(obj).localname in ('nvGrpSpPr','grpSpPr'):continue
        obj=deepcopy(obj)
        for e in obj.xpath('.//p:cNvPr',namespaces=NS):e.set('id',str(int(e.get('id'))+1000))
        for e in obj.iter():
            for attr,val in list(e.attrib.items()):
                if attr.startswith('{'+R+'}') and val in ridmap:e.set(attr,ridmap[val])
        native_math(obj);tree.append(obj)
    data[part]=dump(root);data[rp(part)]=dump(rels)
    if part not in original:E.SubElement(cts,f'{{{CT}}}Override',PartName='/'+part,ContentType='application/vnd.openxmlformats-officedocument.presentationml.slide+xml')

patch_text(5,{'deck:method':'Контрольная задача и расчётные режимы'})
patch_text(6,{'deck:model':'Исходные уравнения модели','TextBox 6':'Безразмерные числа — параметры устойчивости (рис. 1):'})
patch_text(18,{'deck:lsfvp_comparison':'LSFVP-PINN: балансы контрольных объёмов','work-heading':'Принцип для обогреваемого канала','energy-defs':'rE,j — энергетическая невязка, Вт/м³;\nR_E,j — невязка баланса объёма, Вт; Φf — поток энтальпии, Вт;\nqᵥ — объёмная плотность тепловыделения, Вт/м³;\nAΔz — объём ячейки.','work-flux':'МНК оценивает расход для выбора объёма со стороны притока. Итоговые потоки задаёт донорная схема.','source':'Для задачи выбраны балансы контрольных объёмов и последовательные временные окна. Zhang и др., 2026, разд. 2.3.'})
patch_text(17,{'donor-explanation':'Знак G̃f выбирает объём со стороны притока.\nИз него используются Gf и Φf = Gf hf.\nКвадратичная МНК здесь определяет только знак.','fixed-weights':'Матрица МНК фиксирована. Обучение изменяет G и h.\nЭнтальпия в потоке используется из донорного объёма.'})
patch_text(17,{'reconstruction-caption':'Рисунок 11 — Фрагмент расчёта PINN: Kout = 20, NSPC = 1,5'})
patch_text(11,{'TextBox 8':'Составной функционал обучения\n(схематическая запись):'})

# Reuse source picture frames, replacing only formula media intended for this copy.
def replace_picture(fileno,name,asset,geometry=None):
    part=f'ppt/slides/slide{fileno}.xml';root=xml(data[part]);rels=xml(data[rp(part)])
    attr='id' if name.startswith('#') else 'name';value=name[1:] if name.startswith('#') else name
    pic=root.xpath(f'.//p:pic[p:nvPicPr/p:cNvPr[@{attr}="{value}"]]',namespaces=NS)[0]
    rid=pic.find('.//a:blip',NS).get('{'+R+'}embed')
    target=f'ppt/media/narrative_{asset}.png';data[target]=(ROOT/'assets'/f'eq_{asset}.png').read_bytes()
    for r in rels:
        if r.get('Id')==rid:r.set('Target',posixpath.relpath(target,'ppt/slides'))
    if geometry:
        xf=pic.find('p:spPr/a:xfrm',NS)
        for k,v in zip(('x','y'),geometry[:2]):xf.find('a:off',NS).set(k,str(round(v*9525)))
        for k,v in zip(('cx','cy'),geometry[2:]):xf.find('a:ext',NS).set(k,str(round(v*9525)))
    else:
        dims=json.loads((ROOT/'assets/equation-sizes.json').read_text())[asset]
        xf=pic.find('p:spPr/a:xfrm',NS);ext=xf.find('a:ext',NS)
        oldw,oldh=int(ext.get('cx')),int(ext.get('cy'));scale=min(oldw/dims[0],oldh/dims[1])
        ext.set('cx',str(round(dims[0]*scale)));ext.set('cy',str(round(dims[1]*scale)))
    data[part]=dump(root);data[rp(part)]=dump(rels)
replace_picture(6,'eq_bc','bc')
replace_picture(18,'#1022','energy_residual')
replace_picture(18,'#1023','energy_map')

# Replace the illustrative curve with an actual PINN profile and Type-B fit.
part='ppt/slides/slide17.xml';root=xml(data[part]);rels=xml(data[rp(part)])
pic=root.xpath('.//p:pic[p:nvPicPr/p:cNvPr[@id="1018"]]',namespaces=NS)[0]
rid=pic.find('.//a:blip',NS).get('{'+R+'}embed')
target='ppt/media/narrative_actual_pinn_profile.png'
data[target]=(ROOT/'assets/actual_profile.png').read_bytes()
for rr in rels:
    if rr.get('Id')==rid:rr.set('Target',posixpath.relpath(target,'ppt/slides'))
from PIL import Image
im=Image.open(ROOT/'assets/actual_profile.png');newh=565*im.height/im.width
xf=pic.find('p:spPr/a:xfrm',NS);xf.find('a:off',NS).set('y',str(round((164+(354-newh)/2)*9525)))
xf.find('a:ext',NS).set('cx',str(round(565*9525)));xf.find('a:ext',NS).set('cy',str(round(newh*9525)))
pic.find('p:nvPicPr/p:cNvPr',NS).set('descr','Увеличенный фрагмент пространственного профиля PINN: Kout=20, NSPC=1,5, t=1156,008 с. Реальные значения в шести узлах, локальная квадратичная МНК-реконструкция. Все показанные узлы имеют смежные контрольные объёмы; синим выделена общая грань двух объёмов.')
data[part]=dump(root);data[rp(part)]=dump(rels)
profile=json.loads((ROOT/'assets/actual_profile.json').read_text())
for rr in rels:
    if rr.get('Type','').endswith('/notesSlide'):
        npart=resolve(part,rr.get('Target'));nr=xml(data[npart])
        body=nr.xpath('.//p:sp[p:nvSpPr/p:nvPr/p:ph[@type="body"]]/p:txBody',namespaces=NS)
        if body:
            pp=E.SubElement(body[0],f'{{{A}}}p');run=E.SubElement(pp,f'{{{A}}}r')
            E.SubElement(run,f'{{{A}}}t').text='Источник рисунка: '+profile['source']+'. Строка 68156, tau=1154.00770004625 с; ось презентации t=tau+2 с (manifest.json). G*=G/K_FLOW, K_FLOW=0.03773770952612329 кг/с; 128 объёмов. Грань z/L=50/128, z=1.66796875 м; узлы 47–52 при нумерации с нуля. В рисунке реальный увеличенный фрагмент, шкала G числовая. Полином построен по фактической Type-B схеме: re=3.1/128, rs=0.2/128, w=(1-|dz|/re)^2; a=(P^T W P+1e-12 I)^(-1) P^T W G. Оценка на грани Gtilde=0.05196783999853 кг/с. Координаты и контрольные объёмы заданы заранее; МНК оценивает значение на грани, а не формирует объёмы. Большая голубая область — окрестность грани для МНК. В стационарном режиме массовый расход постоянен по длине; в переходном процессе dG/dz=-A*d(rho)/dt, поэтому профиль может возрастать, убывать или быть немонотонным.'
            data[npart]=dump(nr)

# Qualify the feedback mechanism without disturbing the other text runs.
part='ppt/slides/slide5.xml';root=xml(data[part])
for t in root.xpath('.//a:t',namespaces=NS):
    if t.text and 'при заданном Δp оно нарастает' in t.text:t.text=t.text.replace('при заданном Δp оно нарастает','при заданном Δp колебания могут нарастать')
    if t.text and ' оно нарастает (рис. 2, б)' in t.text:t.text=t.text.replace(' оно нарастает (рис. 2, б)',' колебания могут нарастать (рис. 2, б)')
data[part]=dump(root)

part='ppt/slides/slide11.xml';root=xml(data[part])
for t in root.xpath('.//a:t',namespaces=NS):
    if t.text and 'второго порядка, учитывает кривизну функционала' in t.text:t.text=t.text.replace('второго порядка, учитывает кривизну функционала','использует якобиан невязок')
    if t.text and 'затем окно удлиняется' in t.text:t.text=t.text.replace('затем окно удлиняется','после приёмки выполняется переход к следующему окну')
data[part]=dump(root)

# Correct the transition wording on the retained time-window review slide.
part='ppt/slides/slide8.xml';root=xml(data[part])
for t in root.xpath('.//a:t',namespaces=NS):
    if t.text:t.text=t.text.replace('начальным условие следующего','начальным условием следующего')
data[part]=dump(root)

# Figure numbers follow the revised narrative; the diagrams themselves are preserved.
figure_changes={2:{'3':'1'},5:{'1':'3'},7:{'5':'4','6':'5'},8:{'7':'6','8':'7','9':'8'},17:{'11':'10'}}
for num,changes in figure_changes.items():
    part=f'ppt/slides/slide{num}.xml';root=xml(data[part])
    for t in root.xpath('.//a:t',namespaces=NS):
        if t.text:t.text=re.sub(r'Рисунок (\d+)',lambda m:'Рисунок '+changes.get(m.group(1),m.group(1)),t.text)
    data[part]=dump(root)

# Remove the duplicated setup slide from the copied presentation.
pres=xml(data['ppt/presentation.xml']);ids=pres.find('p:sldIdLst',NS);pr=xml(data['ppt/_rels/presentation.xml.rels'])
rel_by_id={e.get('Id'):e for e in pr};entries={}
for e in list(ids):
    num=int(re.search(r'slide(\d+)\.xml',rel_by_id[e.get('{'+R+'}id')].get('Target')).group(1));entries[num]=e;ids.remove(e)
for num in (19,20):
    rid='rId'+str(max(int(e.get('Id')[3:]) for e in pr if re.fullmatch(r'rId\d+',e.get('Id','')))+1)
    E.SubElement(pr,f'{{{REL}}}Relationship',Id=rid,Type=R+'/slide',Target=f'slides/slide{num}.xml')
    entry=E.Element(f'{{{P}}}sldId',id=str(max(int(e.get('id')) for e in entries.values())+1));entry.set('{'+R+'}id',rid);entries[num]=entry
removed={'ppt/slides/slide4.xml','ppt/slides/_rels/slide4.xml.rels'}
for e in xml(data['ppt/slides/_rels/slide4.xml.rels']):
    if e.get('Type','').endswith('/notesSlide'):
        np=resolve('ppt/slides/slide4.xml',e.get('Target'));removed|={np,rp(np)}
pr.remove(rel_by_id[entries[4].get('{'+R+'}id')])
for n in removed:data.pop(n,None)
for e in list(cts):
    if e.get('PartName','').lstrip('/') in removed:cts.remove(e)
order=[1,2,3,5,6,7,8,18,10,19,20,17,9,11,12,13,14,15,16]
for n in order:ids.append(entries[n])
data['ppt/presentation.xml']=dump(pres);data['ppt/_rels/presentation.xml.rels']=dump(pr)
for number,num in enumerate(order,1):
    part=f'ppt/slides/slide{num}.xml';root=xml(data[part])
    for t in root.xpath('//a:fld[@type="slidenum"]/a:t',namespaces=NS):t.text=str(number)
    data[part]=dump(root)
    for rr in xml(data[rp(part)]):
        if not rr.get('Type','').endswith('/notesSlide'):continue
        np=resolve(part,rr.get('Target'));nr=xml(data[np])
        for t in nr.xpath('//p:sp[p:nvSpPr/p:nvPr/p:ph[@type="sldNum"]]//a:t',namespaces=NS):t.text=str(number)
        data[np]=dump(nr)
if 'docProps/app.xml' in data:
    app=xml(data['docProps/app.xml'])
    for e in app.xpath('//*[local-name()="Slides"]'):e.text=str(len(order))
    data['docProps/app.xml']=dump(app)
data['[Content_Types].xml']=dump(cts)
with ZipFile(ROOT/'candidate.pptx','w',ZIP_DEFLATED) as z:
    for n,b in data.items():z.writestr(n,b)
snapshot_hash=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
assert snapshot_hash=='a85b158f5a740593ad40bcf2fca58498479559142dc3a8e47e13b4e32435db68'
current_main_hash=hashlib.sha256(Path('/Users/suchotin/pinn/thesis/work/presentation/Prezentatsiya_VKR.pptx').read_bytes()).hexdigest()
assert all(data[n]==original[n] for n in original if n.startswith(('ppt/slideMasters/','ppt/slideLayouts/','ppt/theme/','ppt/fonts/','ppt/media/')))
(ROOT/'preservation-check.json').write_text(json.dumps({'original_snapshot_sha256':snapshot_hash,'current_main_sha256':current_main_hash,'main_file_written_by_this_task':False,'main_changed_externally_during_task':current_main_hash!=snapshot_hash,'source_artwork_masters_layouts_themes_fonts_preserved':True,'slide_count':len(order),'slide_order':order,'changed_parts':[n for n in original if n in data and original[n]!=data[n]],'removed_parts':sorted(removed)},ensure_ascii=False,indent=2))
print('Assembled',len(order),'slides from preserved initial snapshot in a separate candidate.')
