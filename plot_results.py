"""Plot saved measurements only; no training or inference."""
import json,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report_results import key
R=Path(__file__).parent; A=R/'artifacts'
def load(n):return json.loads((A/n).read_text())
c=load('conditions.json');s=load('selected.json');v=load('validation.json');scale=load('scale.json');post=load('posthoc_controls.json')
colors={'astra_zero':'#3573b1','astra_recursive':'#d6602d','rl_960':'#8055a5','random_960':'#299270','hand':'#444444'}
labels={'astra_zero':'Astra zero','astra_recursive':'Astra recursive','rl_48':'RL 48','rl_960':'RL 960','random_48':'Random 48','random_960':'Random 960','hand':'Hand winner'}
fig,axs=plt.subplots(1,3,figsize=(16,4.5),layout='constrained')
for name in ['astra_zero','astra_recursive','rl_960','random_960']:
 best=10;ys=[]
 for r in c[name]:best=min(best,r['score']);ys.append(best)
 axs[0].plot(range(1,len(ys)+1),ys,label=labels[name],color=colors[name],linewidth=2)
axs[0].set(xscale='log',xlabel='Trained candidates',ylabel='Best validation composite',title='Search efficiency (one search trace)')
axs[0].set_xticks([1,12,48,192,960], ['1','12','48','192','960']);axs[0].set_ylim(bottom=0)
axs[0].axvline(48,color='#777777',lw=.8,ls=':');axs[0].legend(fontsize=8)
order=['astra_zero','astra_recursive','rl_48','rl_960','random_48','random_960','hand']
means=[];std=[];cs=[]
for name in order:
 vals=[r['score'] for r in v[key(s[name][0]['proposal'])]]
 means.append(statistics.mean(vals));std.append(statistics.stdev(vals));cs.append(colors.get(name,colors['rl_960'] if name=='rl_48' else colors['random_960']))
axs[1].bar(range(len(order)),means,yerr=std,capsize=3,color=cs)
axs[1].set_xticks(range(len(order)),[labels[n] for n in order],rotation=45,ha='right',fontsize=8)
axs[1].set(ylabel='Test composite',title='Frozen winner: mean ± SD, 3 seeds',ylim=(0,max(means)+max(std)+.06))
for name in ['astra_zero','astra_recursive','rl_960','random_960']:
 k=key(s[name][0]['proposal']);rows=v[k];xx=[statistics.mean(r['params'] for r in rows)];yy=[statistics.mean(r['score'] for r in rows)]
 for budget in ['1000000','10000000']:
  r=next(r for r in scale[budget] if key(r['proposal'])==k);xx.append(r['params']);yy.append(r['score'])
 axs[2].plot(xx,yy,'o-',label=labels[name],color=colors[name],lw=2)
rows=[r for rs in post['fresh'].values() for r in rs if r['proposal']['heads']==4]
xx=[statistics.mean(r['params'] for r in rows)];yy=[statistics.mean(r['score'] for r in rows)]
for budget in ['1000000','10000000']:
 r=next(r for r in post['scale'][budget] if r['proposal']['heads']==4);xx.append(r['params']);yy.append(r['score'])
axs[2].plot(xx,yy,'o--',color='#222222',label='Standard softmax 4h',lw=2)
axs[2].set_ylim(bottom=0)
axs[2].set(xscale='log',xlabel='Actual parameters',ylabel='Test composite',title='Scale transfer (one seed per larger size)');axs[2].legend(fontsize=8)
for ax in axs:
 ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Architecture-space programming — lower composite is better',fontsize=14)
fig.savefig(A/'results.png',dpi=170);fig.savefig(A/'results.svg')
