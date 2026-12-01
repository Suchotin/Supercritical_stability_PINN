import sys, pymupdf, numpy as np
def ticks(page, spine_x, y0, y1, off=2.0, dpi=1200):
    z=dpi/72
    clip=pymupdf.Rect(spine_x-6, y0, spine_x+1, y1)
    pix=page.get_pixmap(dpi=dpi, clip=clip)
    a=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,pix.n)
    g=a[:,:,:3].mean(axis=2)
    col=int((6-off)*z)
    rows=np.where(g[:,col]<128)[0]
    ys=sorted(set((r/z+y0) for r in rows))
    cl=[]
    for y in ys:
        if cl and y-cl[-1][-1]<0.3: cl[-1].append(y)
        else: cl.append([y])
    return [round(sum(c)/len(c),2) for c in cl]
def spines(page, rect):
    out=[]
    for d in page.get_drawings():
        for it in d['items']:
            if it[0]=='re':
                r=it[1]
                if r.intersects(rect) and r.width>30 and r.height>30: out.append(r)
    return out
if __name__=='__main__':
    pdf=sys.argv[1]; pno=int(sys.argv[2]); rect=pymupdf.Rect(*map(float,sys.argv[3:7]))
    doc=pymupdf.open(pdf); page=doc[pno-1]
    for r in spines(page, rect):
        print('axes', [round(v,2) for v in r], 'ticks', ticks(page, r.x0, r.y0-1, r.y1+1))
