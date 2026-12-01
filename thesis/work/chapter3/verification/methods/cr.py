import sys, json, subprocess, urllib.parse
def get(doi):
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
    try:
        out = subprocess.run(["curl", "-s", "-m", "25", url], capture_output=True, text=True).stdout
        d = json.loads(out)['message']
    except Exception as e:
        return f"{doi}\tERROR {e} :: {out[:120]!r}"
    au = "; ".join(f"{a.get('family','')}, {a.get('given','')}" for a in d.get('author', []))
    yr = (d.get('issued') or {}).get('date-parts', [[None]])[0][0]
    return f"{doi}\t{yr}\t{au}\t{(d.get('title') or [''])[0]}\t{(d.get('container-title') or [''])[0]}\tv{d.get('volume')}({d.get('issue')}) p{d.get('page')}"
for doi in sys.argv[1:]:
    print(get(doi)); print()
