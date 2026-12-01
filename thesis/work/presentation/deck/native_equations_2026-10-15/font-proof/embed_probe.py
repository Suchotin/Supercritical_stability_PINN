from pathlib import Path
from lxml import etree
import zipfile,struct
D=Path(__file__).resolve().parent;data=Path('/Users/suchotin/Library/Fonts/latinmodern-math.otf').read_bytes()
num=struct.unpack_from('>H',data,4)[0];tabs={}
for i in range(num):tag,cs,off,l=struct.unpack_from('>4sIII',data,12+16*i);tabs[tag.decode()]=data[off:off+l]
os=tabs['OS/2'];names=tabs['name'];fmt,cnt,sto=struct.unpack_from('>HHH',names,0)
def name(nid):
 out=[]
 for i in range(cnt):
  platform,enc,lang,n,le,off=struct.unpack_from('>HHHHHH',names,6+i*12)
  if n==nid:
   raw=names[sto+off:sto+off+le]
   try:v=raw.decode('utf-16-be'if platform in(0,3)else'macroman')
   except:continue
   out.append((platform==3 and lang==1033,v))
 return sorted(out,reverse=True)[0][1]
print('Names:',[name(x)for x in[1,2,4,5,6]],'fsType',struct.unpack_from('>H',os,8)[0])
fixed=struct.pack('<4I',0,len(data),0x10000,0)+os[32:42]+bytes([1,struct.unpack_from('>H',os,62)[0]&1])+struct.pack('<IHH',struct.unpack_from('>H',os,4)[0],struct.unpack_from('>H',os,8)[0],0x504c)
fixed+=struct.pack('<4I',*struct.unpack_from('>4I',os,42))+struct.pack('<2I',*struct.unpack_from('>2I',os,78))+struct.pack('<5I',struct.unpack_from('>I',tabs['head'],8)[0],0,0,0,0)
for nid in[1,2,5,4]:v=name(nid).encode('utf-16-le');fixed+=struct.pack('<HH',0,len(v))+v
eot=struct.pack('<I',len(fixed)+len(data))+fixed[4:]+data
A='http://schemas.openxmlformats.org/drawingml/2006/main';P='http://schemas.openxmlformats.org/presentationml/2006/main';R='http://schemas.openxmlformats.org/officeDocument/2006/relationships';REL='http://schemas.openxmlformats.org/package/2006/relationships';CT='http://schemas.openxmlformats.org/package/2006/content-types';q=lambda n,t:'{'+n+'}'+t
for mode,blob in [('raw',data),('eot',eot),('ps',None)]:
 with zipfile.ZipFile(D/'font-variants.pptx')as zi,zipfile.ZipFile(D/f'lm-{mode}.pptx','w',zipfile.ZIP_DEFLATED)as zo:
  for n in zi.namelist():
   b=zi.read(n)
   if n=='ppt/presentation.xml':
    r=etree.fromstring(b);li=r.find(q(P,'sldIdLst'))
    for ch in list(li)[:-1]:li.remove(ch)
    if blob:
     r.set('embedTrueTypeFonts','1');r.set('saveSubsetFonts','0');ef=etree.Element(q(P,'embeddedFontLst'));entry=etree.SubElement(ef,q(P,'embeddedFont'));etree.SubElement(entry,q(P,'font'),typeface='Latin Modern Math');etree.SubElement(entry,q(P,'regular')).set(q(R,'id'),'rIdLatinModernMath')
     pos=next((i for i,c in enumerate(r)if etree.QName(c).localname in['custShowLst','photoAlbum','custDataLst','kinsoku','defaultTextStyle','modifyVerifier','extLst']),len(r));r.insert(pos,ef)
    b=etree.tostring(r,encoding='UTF-8',xml_declaration=True)
   elif n=='ppt/_rels/presentation.xml.rels'and blob:
    r=etree.fromstring(b);etree.SubElement(r,q(REL,'Relationship'),Id='rIdLatinModernMath',Type=R+'/font',Target='fonts/latin-modern-math.fntdata');b=etree.tostring(r,encoding='UTF-8',xml_declaration=True)
   elif n=='[Content_Types].xml'and blob:
    r=etree.fromstring(b);etree.SubElement(r,q(CT,'Default'),Extension='fntdata',ContentType='application/x-fontdata');b=etree.tostring(r,encoding='UTF-8',xml_declaration=True)
   elif n=='ppt/slides/slide6.xml'and mode=='ps':b=b.replace(b'Latin Modern Math',b'LatinModernMath-Regular')
   zo.writestr(n,b)
  if blob:zo.writestr('ppt/fonts/latin-modern-math.fntdata',blob)
