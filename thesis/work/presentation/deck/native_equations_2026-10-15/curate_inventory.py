from pathlib import Path
import json,re
out=Path('/Users/suchotin/pinn/thesis/work/presentation/deck/native_equations_2026-10-15')
d=json.loads((out/'inventory_all.json').read_text())
eq=[];skips=[]
for e in d:
 matches=[Path(p) for p in e['matching_images']]
 iseq=any(p.name.startswith('eq_') for p in matches)
 if not iseq:
  skips.append({k:e[k] for k in ['slide_number','slide_part','picture_id','picture_name','media_path','matching_images']})
  continue
 img=matches[0]
 tex=img.with_suffix('.tex')
 if not tex.exists() and img.parent.name=='assets' and img.parent.parent.name=='deck':tex=img.parent.parent/'build_tex'/tex.name
 assert tex.exists(),img
 full=tex.read_text()
 body=full.split(r'\begin{document}',1)[1].split(r'\end{document}',1)[0].strip()
 body=re.sub(r'^\\color\{[^}]+\}', '',body).strip()
 if body.startswith('$') and body.endswith('$'):body=body[1:-1].strip()
 body=re.sub(r'^\\displaystyle\s*', '',body).strip()
 x={k:e[k] for k in ['slide_number','slide_part','picture_id','picture_name','media_path','sha256','transform']}
 x.update({'source_image':str(img),'tex_path':str(tex),'tex_content':full,'latex':body,'match_method':'exact_sha256','classification':'standalone_equation_image'})
 eq.append(x)
(out/'equation_mapping.json').write_text(json.dumps(eq,ensure_ascii=False,indent=2)+'\n')
(out/'skipped_figures.json').write_text(json.dumps(skips,ensure_ascii=False,indent=2)+'\n')
print('Equations',len(eq),'skipped graphics',len(skips),'unmapped standalone equations',0)
for x in eq:print(x['slide_number'],x['picture_name'],x['tex_path'])
