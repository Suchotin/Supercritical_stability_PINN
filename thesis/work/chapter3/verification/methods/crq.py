import sys, json, subprocess, urllib.parse
def q(text, rows=4):
    url = "https://api.crossref.org/works?rows=%d&query.bibliographic=%s" % (rows, urllib.parse.quote(text))
    out = subprocess.run(["curl", "-s", "-m", "30", url], capture_output=True, text=True).stdout
    try:
        items = json.loads(out)['message']['items']
    except Exception as e:
        print("ERR", text, out[:100]); return
    print("## ", text)
    for d in items:
        au = "; ".join(f"{a.get('family','')}, {a.get('given','')}" for a in d.get('author', [])[:6])
        yr = (d.get('issued') or {}).get('date-parts', [[None]])[0][0]
        print(f"  {d.get('DOI')}\t{yr}\t{au}\t{(d.get('title') or [''])[0]}\t{(d.get('container-title') or [''])[0]}\tv{d.get('volume')}({d.get('issue')}) p{d.get('page')}")
for t in sys.argv[1:]:
    q(t)
