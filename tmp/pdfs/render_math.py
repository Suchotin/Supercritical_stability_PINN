import os,json
os.environ['MPLCONFIGDIR']='/private/tmp/v5_pdf_mpl'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
p=Path(__file__).parent
for i,f in enumerate(json.loads((p/'equations.json').read_text())):
 fig=plt.figure(figsize=(10,1))
 fig.text(.01,.5,'$'+f+'$',fontsize=15,va='center')
 fig.savefig(p/f'eq_{i:03d}.png',dpi=220,bbox_inches='tight',pad_inches=.08,transparent=True)
 plt.close(fig)
