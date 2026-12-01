import re,sys,glob
def prose(t):
    t=re.sub(r'\\begin\{(equation|where|figure|table)\}.*?\\end\{\1\}',' ',t,flags=re.S)
    t=re.sub(r'\$[^$]*\$',' X ',t)
    t=re.sub(r'\\(cite|ref|eqref|label)(\[[^\]]*\])?\{[^}]*\}',' ',t)
    t=re.sub(r'\\[a-zA-Z]+',' ',t)
    t=re.sub(r'[{}~<>\-]',' ',t)
    return len([w for w in t.split() if re.search(r'[А-Яа-яA-Za-z0-9]',w)])
tot=0
for d in sys.argv[1:]:
    s=sum(prose(open(f).read()) for f in sorted(glob.glob(d+'/1.*.tex')))
    print(d,s)
