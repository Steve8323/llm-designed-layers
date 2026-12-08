"""Bounded posthoc seed and common-LR diagnostic at 10M; primary results unchanged."""
import json,time,modal
from cloud_diag import app
from fallback_runtime import configure
configure()
from run_experiment import evaluate_many,save,key,ART

def main():
    post=json.load(open(ART/'posthoc_controls.json'));assert post['complete']
    assert json.load(open(ART/'supplemental_scale.json'))['complete'], 'Prior paid executor must finish before reloading ledger'
    s=json.load(open(ART/'selected.json'));primary=json.load(open(ART/'scale.json'))['10000000']
    props=[s[c][0]['proposal'] for c in ['astra_zero','astra_recursive','rl_960','random_960']]
    props.append(next(r['proposal'] for r in post['proxy'] if r['proposal']['heads']==4))
    source={key(r['proposal']):r for r in primary+post['scale']['10000000']}
    d={'posthoc':True,'reason':'Bounded representative-panel sensitivity to initialization/data seed and one common lower LR','candidates':props,'original_seed404':[source[key(p)] for p in props],'extra_seeds':{},'hardware_matched_seed404':[],'lower_lr_seed404':[]}
    config={'budget':10000000,'layers':6,'steps':2400,'split':'test','eval_batches':8,'seq':128,'batch':16}
    with modal.enable_output(),app.run():
        d['hardware_matched_seed404']=evaluate_many(props,{**config,'seed':404},'diagnostic_a100_seed404',chunk=1)
        save(ART/'scale_diagnostics.json',d)
        for seed in [505,606]:
            d['extra_seeds'][str(seed)]=evaluate_many(props,{**config,'seed':seed},f'diagnostic_a100_seed{seed}',chunk=1)
            save(ART/'scale_diagnostics.json',d)
        d['lower_lr_seed404']=evaluate_many(props,{**config,'seed':404,'lr':.0003},'diagnostic_a100_lr0003',chunk=1)
        save(ART/'scale_diagnostics.json',d)
    d['complete']=True;d['completed_at']=time.time();save(ART/'scale_diagnostics.json',d)
if __name__=='__main__':main()
