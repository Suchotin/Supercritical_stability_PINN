import re, sys
tot_raw = tot_txt = tot_eq = 0
for f in sys.argv[1:]:
    s = open(f, encoding='utf-8').read()
    raw = len(s.split())
    t = re.sub(r'\\begin\{equation\}.*?\\end\{equation\}', ' ', s, flags=re.S)
    t2 = re.sub(r'\\begin\{(figure|table)\}.*?\\end\{(figure|table)\}', ' ', t, flags=re.S)
    t3 = re.sub(r'\$[^$]*\$', ' X ', t2)
    t3 = re.sub(r'\\(cite|ref|eqref|label)(\[[^\]]*\])?\{[^}]*\}', ' ', t3)
    t3 = re.sub(r'\\[a-zA-Z]+', ' ', t3)
    words = [w for w in re.findall(r'[А-Яа-яЁёA-Za-z][А-Яа-яЁёA-Za-z\-]*', t3)]
    neq = len(re.findall(r'\\begin\{equation\}', s))
    nfig = len(re.findall(r'\\begin\{figure\}', s))
    print(f"{f.split('/')[-1]:14s} raw={raw:5d} words(no eq/fig, incl where)={len(words):5d} eq={neq} fig={nfig}")
    tot_raw += raw; tot_txt += len(words); tot_eq += neq
print('TOTAL raw', tot_raw, 'text', tot_txt, 'eq', tot_eq)
