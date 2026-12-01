import sys, pymupdf
for fn in sys.argv[1:]:
    doc = pymupdf.open(fn)
    out = fn.rsplit('.',1)[0] + '.txt'
    with open(out,'w') as f:
        for i, p in enumerate(doc):
            f.write(f"\n\n=== PAGE {i+1} ===\n")
            f.write(p.get_text())
    print(fn, len(doc), 'pages ->', out)
