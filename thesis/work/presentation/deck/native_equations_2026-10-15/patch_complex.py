from pathlib import Path
import json,zipfile
from lxml import etree
D=Path(__file__).resolve().parent
xs=json.loads((D/'converted_equations.json').read_text())
A='http://schemas.microsoft.com/office/drawing/2010/main';ns={'a14':A}
with zipfile.ZipFile(D/'complex-base.pptx')as zin,zipfile.ZipFile(D/'complex-native.pptx','w',compression=zipfile.ZIP_DEFLATED)as zout:
 for name in zin.namelist():
  data=zin.read(name)
  if name in [f'ppt/slides/slide{i}.xml' for i in range(1,5)]:
   i=int(name.removesuffix('.xml').split('slide')[-1])-1
   x=etree.fromstring(data);am=x.find('.//a14:m',ns)
   for ch in list(am):am.remove(ch)
   am.append(etree.fromstring(xs[[0,3,5,18][i]]['omml_compatible'].encode()))
   data=etree.tostring(x,encoding='UTF-8',xml_declaration=True)
  zout.writestr(name,data)
