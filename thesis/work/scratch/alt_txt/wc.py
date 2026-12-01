import re,sys
def clean(t):
    t=re.sub(r"%.*","",t)
    t=re.sub(r"\\begin\{equation\}.*?\\end\{equation\}"," ",t,flags=re.S)
    t=re.sub(r"\$[^$]*\$"," X ",t)
    t=re.sub(r"\\(cite|ref|eqref|label|includegraphics)(\[[^\]]*\])?\{[^}]*\}"," ",t)
    t=re.sub(r"\\begin\{tabularx\}\{[^}]*\}\{[^\n]*\}"," ",t)
    t=re.sub(r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?"," ",t)
    t=re.sub(r"\\item\[([^\]]*)\]",r" \1 ",t)
    t=re.sub(r"\\[a-zA-Z]+\*?"," ",t)
    t=t.replace("~"," ").replace("{"," ").replace("}"," ")
    return t
def words(t):
    return [w for w in re.split(r"\s+",t) if re.search(r"[A-Za-zА-Яа-яЁё0-9]",w) and w!="X"]
tot=0
for f in sys.argv[1:]:
    raw=open(f).read()
    w=words(clean(raw))
    # where-lists and table
    wl=sum(len(words(clean(m))) for m in re.findall(r"\\begin\{where\}.*?\\end\{where\}",raw,flags=re.S))
    tb=sum(len(words(clean(m))) for m in re.findall(r"\\begin\{tabularx\}.*?\\end\{tabularx\}",raw,flags=re.S))
    cap=sum(len(words(clean(m))) for m in re.findall(r"\\caption\{.*?\\label",raw,flags=re.S))
    neq=len(re.findall(r"\\begin\{equation\}",raw))
    nfig=len(re.findall(r"\\begin\{figure\}",raw))
    print(f"{f}: all={len(w)} where={wl} table={tb} captions={cap} prose={len(w)-wl-tb-cap} eq={neq} fig={nfig}")
    tot+=len(w)
print("TOTAL",tot)
