"""Posthoc conventional QKVO controls; primary search/selection stays frozen."""
import json,time
from pathlib import Path
import modal
from cloud import app
from run_experiment import remote_eval,evaluate_many,save,key,ART,STEPS,LEDGER
from engine import baselines

def main():
    assert (ART/'completion.json').exists(),'Primary run must complete first'
    props=[]
    for h in [1,4]:
        p=baselines()[f'softmax_{h}h']
        p['program']=list(p['program'])+[('lin',7,-1)]
        p.update(name=f'standard_softmax_{h}h',nearest_design='Vaswani et al. Transformer Q/K/V/output projections',rationale='Posthoc conventional softmax control; fixed parameter cap')
        props.append(p)
    data={'posthoc':True,'reason':'Primary hand softmax baselines omit W_O; add standard output projection control without changing primary selection','proxy':[],'fresh':{},'scale':{},'reused':[]}
    prior=json.load(open(ART/'conditions.json'))
    with modal.enable_output(),app.run():
        missing=[]
        for p in props:
            found=next((r for rows in prior.values() for r in rows if key(r['proposal'])==key(p)),None)
            if found:
                r=dict(found);r['proposal']=p;data['proxy'].append(r);data['reused'].append({'stage':'proxy','name':p['name']})
            else:missing.append(p)
        if missing:data['proxy']+=remote_eval(missing,{'steps':STEPS},'posthoc_qkvo_proxy')
        save(ART/'posthoc_controls.json',data)
        for seed in [101,202,303]:
            data['fresh'][str(seed)]=remote_eval(props,{'steps':STEPS,'seed':seed,'split':'test','eval_batches':8},f'posthoc_qkvo_seed{seed}')
            save(ART/'posthoc_controls.json',data)
        for budget,layers in [(1000000,4),(10000000,6)]:
            data['scale'][str(budget)]=remote_eval(props,{'budget':budget,'layers':layers,'steps':2400,'seed':404,'split':'test','eval_batches':8,'seq':128,'batch':16},f'posthoc_qkvo_scale{budget}')
            save(ART/'posthoc_controls.json',data)
    data['complete']=True;data['completed_at']=time.time();save(ART/'posthoc_controls.json',data)
    selected=json.load(open(ART/'selected.json'));primary=json.load(open(ART/'scale.json'))
    thirds={key(rows[2]['proposal']):rows[2]['proposal'] for rows in selected.values()}
    sup={'posthoc':True,'reason':'Scale every remaining frozen third candidate after fresh-seed instability, without selecting only favorable test results','candidates':list(thirds.values()),'scale':{}}
    with modal.enable_output(),app.run():
        for budget,layers in [(1000000,4),(10000000,6)]:
            existing={key(r['proposal']):r for r in primary[str(budget)]}
            needed=[p for k,p in thirds.items() if k not in existing]
            rows=evaluate_many(needed,{'budget':budget,'layers':layers,'steps':2400,'seed':404,'split':'test','eval_batches':8,'seq':128,'batch':16},f'supplemental_thirds_{budget}',chunk=2) if needed else []
            rows += [existing[k] for k in thirds if k in existing]
            sup['scale'][str(budget)]=rows;save(ART/'supplemental_scale.json',sup)
    sup['complete']=True;sup['completed_at']=time.time();save(ART/'supplemental_scale.json',sup)


if __name__=='__main__':main()
