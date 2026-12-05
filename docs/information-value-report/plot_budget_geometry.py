"""Plot label-free coverage for every frozen long video; no correctness labels."""
import hashlib,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':12})
root=Path(__file__).resolve().parents[1]/'information-value-results'
files=[root/n for n in ('budget-control-geometry.json','coverage-first-geometry.json')]
control,new=[{x['video_id']:x for x in json.loads(p.read_text())['diagnostics'] if x['condition']=='V-hierarchical'} for p in files]
ids=sorted(new,key=int)
assert set(control)==set(new) and len(ids)==12
fig,ax=plt.subplots(figsize=(6.2,4.7))
for i,v in enumerate(ids):
 a,b=new[v]['old_bin_count'],new[v]['new_bin_count']
 ax.plot([a,b],[i,i],color='#93b8cf',linewidth=3,zorder=1)
ax.scatter([new[v]['old_bin_count'] for v in ids],range(12),s=42,marker='o',facecolors='white',edgecolors='#555555',label='Original export',zorder=3)
ax.scatter([control[v]['new_bin_count'] for v in ids],range(12),s=40,marker='x',color='#c26a10',label='Budget only',zorder=4)
ax.scatter([new[v]['new_bin_count'] for v in ids],range(12),s=26,marker='o',color='#0072b2',label='Coverage first',zorder=5)
ax.set_yticks(range(12),[f'{v}  (K={new[v]["fixed_k"]})' for v in ids]);ax.invert_yaxis()
ax.set_xlabel('Occupied 60-second bins');ax.set_ylabel('Video ID and fixed moment budget')
ax.set_xlim(0,55);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
ax.spines[['top','right']].set_visible(False)
ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,frameon=False,fontsize=10.5)
fig.tight_layout()
for suffix in ('pdf','png'):fig.savefig(root/('budget-coverage.'+suffix),dpi=180)
(root/'budget-coverage-provenance.json').write_text(json.dumps({'sources':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'videos':ids,'metric':'Occupied minute bins, label-free geometry; V and AV hierarchical have identical counts'},indent=2)+'\n')
