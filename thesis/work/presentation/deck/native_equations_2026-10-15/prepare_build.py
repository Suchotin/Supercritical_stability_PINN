from pathlib import Path
from lxml import etree as E
from pypdf import PdfReader
import json, shutil, hashlib
D=Path(__file__).resolve().parent
src=D.parent.parent/'Prezentatsiya_VKR.pptx'
shutil.copy2(src,D/'source-original.pptx')
xs=json.loads((D/'converted_equations.json').read_text())
A='{http://schemas.openxmlformats.org/drawingml/2006/main}'
for i,x in enumerate(xs):
 if x['picture_name']=='eq_faces_new':
  x.update(slide_number=10,box=[66,335,622,68],font_px=19.8)
 else:
  t=E.fromstring(x['transform'].encode());box=[float(v)/9525 for node in [t.find(A+'off'),t.find(A+'ext')] for v in node.attrib.values()]
  pdf=Path(x['tex_path']).with_suffix('.pdf');font=12*box[2]/float(PdfReader(pdf).pages[0].mediabox.width)
  x.update(box=box,font_px=font)
  if x['slide_number']==10:
   if x['picture_name']=='eq_fv':x['box']=[76,444,610,94]
   if x['picture_name']=='eq_momentum':x['box']=[76,579,610,52]
 x['name']='native_math_'+str(i)
(D/'build_input.json').write_text(json.dumps(xs,ensure_ascii=False,indent=2)+'\n')
(D/'assembly.json').write_text(json.dumps({'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest()},indent=2)+'\n')
