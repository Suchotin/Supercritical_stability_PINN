"""Render explicitly identified inline notation as native Word math."""
from copy import deepcopy
import re
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

def r(s):
 e=OxmlElement('m:r');t=OxmlElement('m:t');t.text=s;e.append(t);return e

def seq(*xs):
 out=[]
 for x in xs:
  if isinstance(x,str):out.append(r(x))
  elif isinstance(x,list):out.extend(x)
  else:out.append(x)
 return out

def sub(a,b):
 e=OxmlElement('m:sSub');x=OxmlElement('m:e');x.extend(seq(a));y=OxmlElement('m:sub');y.extend(seq(b));e.extend([x,y]);return e

def sup(a,b):
 e=OxmlElement('m:sSup');x=OxmlElement('m:e');x.extend(seq(a));y=OxmlElement('m:sup');y.extend(seq(b));e.extend([x,y]);return e

def frac(a,b):
 e=OxmlElement('m:f');x=OxmlElement('m:num');x.extend(seq(a));y=OxmlElement('m:den');y.extend(seq(b));e.extend([x,y]);return e

M={}
for label,base,index in [
 ('Kout','K','out'),('Kᵢₙ','K','in'),('NSPC','N','SPC'),('N_SPC','N','SPC'),('N_TPC','N','TPC'),
 ('N_TPC,on','N','TPC,on'),('N_TPC,th','N','TPC,th'),('t_on','t','on'),('tth','t','th'),('t_th','t','th'),
 ('u_s','u','s'),('J_u','J','u'),('M_s','M','s'),('J_s','J','s'),('σ_max','σ','max'),('Q_th','Q̇','th'),('Q̇th','Q̇','th'),
 ('v_k','v','k'),('λ_k','λ','k'),('λ_crit','λ','crit'),('P_th','P','th'),
 ('hpc','h','pc'),('hin','h','in'),('βpc','β','pc'),('cₚ,pc','c','p,pc'),
 ('ṁθ','ṁ','θ'),('ṁr','ṁ','r'),('ṁred','ṁ','red'),('ṁa','ṁ','a'),('ṁ_s','ṁ','s'),
 ('ṁmin,line','ṁ','min,line'),('ṁmax,j','ṁ','max,j'),('Rnl','R','nl'),('BH','B','H'),
 ('Rc','R','c'),('Rс','R','c'),('uθ','u','θ'),('ur','u','r'),('us','u','s'),('uN','u','N'),('uТЕМПА','u','ТЕМПА'),
 ('E∞','E','∞'),('G₀','G','0')]:
 M[label]=[sub(base,index)]
M['u=(h₁*,…,hN*,I*)']=seq('u = (',sup(sub('h','1'),'*'),', …, ',sup(sub('h','N'),'*'),', ',sup('I','*'),')')
M['u=(h₁,…,h_N,I)ᵀ']=seq('u = ',sup(seq('(',sub('h','1'),', …, ',sub('h','N'),', I)'),'T'))
M['du/dt=F(u;Q)']=seq(frac('du','dt'),' = F(u;Q)')
M['z*pc']=seq(sup(sub('z','pc'),'*'))
M['χ=dρ*/dh*']=seq('χ = ',frac(seq('d',sup('ρ','*')),seq('d',sup('h','*'))))
M['Δh=(cₚ,pc/βpc)Δh*']=seq('Δh = ',frac(sub('c','p,pc'),sub('β','pc')),'Δ',sup('h','*'))
M['h=hpc+(cₚ,pc/βpc)h*']=seq('h = ',sub('h','pc'),' + ',frac(sub('c','p,pc'),sub('β','pc')),sup('h','*'))
M['M*=ΣVᵢ*ρᵢ*']=seq(sup('M','*'),' = Σ',sup(sub('V','i'),'*'),sup(sub('ρ','i'),'*'))
M['E*=ΣVᵢ*ρᵢ*hᵢ*']=seq(sup('E','*'),' = Σ',sup(sub('V','i'),'*'),sup(sub('ρ','i'),'*'),sup(sub('h','i'),'*'))
M['wᴴv=1']=seq(sup('w','H'),'v = 1')
M['a=wᴴ(u−us)']=seq('a = ',sup('w','H'),'(u−',sub('u','s'),')')
M['da/dt=λa']=seq(frac('da','dt'),' = λa')
M['e=wᴴ(uθ−ur)']=seq('e = ',sup('w','H'),'(',sub('u','θ'),'−',sub('u','r'),')')
M['r=duθ/dt−F(uθ,t)']=seq('r = ',frac(seq('d',sub('u','θ')),'dt'),'−F(',sub('u','θ'),',t)')
M['ln(Aj+1/Aj)/Pj']=seq(frac(seq('ln(',frac(sub('A','j+1'),sub('A','j')),')'),sub('P','j')))
M['dσ/dt']=seq(frac('dσ','dt'))
M['ln|a|']=seq('ln |a|')
for val in ('2','5','10','20'):
 M['Kout='+val]=seq(sub('K','out'),' = '+val)
for val in ('0,5','1,0','1,5','2,0','2,5'):
 M['NSPC='+val]=seq(sub('N','SPC'),' = '+val)
# Longer exact expressions precede the component symbols.
PAT=re.compile(r'(?<![A-Za-zА-Яа-яЁё])(?:'+'|'.join(re.escape(k) for k in sorted(M,key=len,reverse=True))+r')(?![A-Za-zА-Яа-яЁё])')

def fix_inline_math(doc):
 for wr in list(doc._element.body.iter(qn('w:r'))):
  ts=wr.findall(qn('w:t'))
  if len(ts)!=1:continue
  text=ts[0].text or '';matches=list(PAT.finditer(text))
  if not matches:continue
  parent=wr.getparent();idx=parent.index(wr);nodes=[];prev=0
  def add_text(s):
   if not s:return
   cp=deepcopy(wr);t=cp.find(qn('w:t'));t.text=s;t.set(qn('xml:space'),'preserve');nodes.append(cp)
  for m in matches:
   add_text(text[prev:m.start()]);om=OxmlElement('m:oMath');om.extend(deepcopy(M[m.group()]));nodes.append(om);prev=m.end()
  add_text(text[prev:]);parent.remove(wr)
  for node in nodes:parent.insert(idx,node);idx+=1
