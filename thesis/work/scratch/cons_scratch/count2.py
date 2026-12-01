import re, sys
tot=0
for f in sys.argv[1:]:
    s=open(f,encoding='utf-8').read()
    t=re.sub(r'\\begin\{(equation|where|figure|table)\}.*?\\end\{(equation|where|figure|table)\}',' ',s,flags=re.S)
    t=re.sub(r'\$[^$]*\$',' X ',t)
    t=re.sub(r'\\(cite|ref|eqref|label)(\[[^\]]*\])?\{[^}]*\}',' ',t)
    t=re.sub(r'\\[a-zA-Z]+',' ',t)
    w=re.findall(r'[А-Яа-яЁёA-Za-z0-9][А-Яа-яЁёA-Za-z0-9\-,\.]*',t)
    print(f.split('/')[-1], len(w)); tot+=len(w)
print('TOTAL prose (no eq/where/float)', tot)
