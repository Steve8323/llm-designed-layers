"""Plot completed matched-hardware diagnostics, keeping primary results separate."""
import json,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report_results import key
A=Path(__file__).parent/'artifacts'
d=json.load(open(A/'scale_diagnostics.json'));v=json.load(open(A/'recursive_scale_verification.json'))
assert d['complete'] and v['complete']
rows=d['hardware_matched_seed404'];groups=[[r]+[next(q for q in d['extra_seeds'][str(seed)] if key(q['proposal'])==key(r['proposal'])) for seed in [505,606]] for r in rows]
groups.append([v['hardware_matched_seed404']]+[v['extra_seeds'][str(seed)] for seed in [505,606]])
means=[statistics.mean(r['score'] for r in group) for group in groups];sd=[statistics.stdev(r['score'] for r in group) for group in groups]
low={key(r['proposal']):r['score'] for r in d['lower_lr_seed404']}
labels=['Astra zero\n(frozen winner)','Astra recursive\n(frozen winner)','RL 960','Random 960','Standard\nsoftmax 4h','Recursive\n(validated candidate)']
fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
ax.bar(range(6),means,yerr=sd,capsize=4,color=['#3573b1','#e7956e','#8055a5','#299270','#444444','#b8481c'],label='Original LR 0.001: mean ± SD, 3 seeds')
ax.scatter(range(5),[low[key(r['proposal'])] for r in rows],marker='D',facecolors='white',edgecolors='black',s=60,zorder=4,label='Lower LR 0.0003: seed 404 only')
ax.set_xticks(range(6),labels,fontsize=9);ax.set(ylabel='Test composite (lower is better)',title='10M parameter cap: matched NVIDIA A100 diagnostics',ylim=(0,max(max(means)+max(sd)+.08,max(low.values())+.08)))
ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.legend(fontsize=9,loc='upper left')
fig.savefig(A/'diagnostics.png',dpi=170);fig.savefig(A/'diagnostics.svg')
