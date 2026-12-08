"""Two fresh 10M seeds for the fresh-proxy-validated recursive candidate."""
import json,time,concurrent.futures as cf,modal
from cloud_diag import app
from fallback_runtime import configure
configure()
from run_experiment import remote_eval,save,key,ART

def main():
    assert json.load(open(ART/'scale_diagnostics.json'))['complete']
    selected=json.load(open(ART/'selected.json'));validation=json.load(open(ART/'validation.json'))
    # Select by mean fresh-proxy score, not by the observed large-model score.
    best=min(selected['astra_recursive'],key=lambda r:sum(x['score'] for x in validation[key(r['proposal'])])/3)
    p=best['proposal'];assert p['name']=='Shifted attention with diagonal side memory'
    sup=json.load(open(ART/'supplemental_scale.json'))
    ref=next(r for r in sup['scale']['10000000'] if key(r['proposal'])==key(p))
    d={'posthoc':True,'selection':'Lowest mean over three fresh proxy seeds among frozen recursive top3; subsequent10M replication','proposal':p,'seed404':ref,'extra_seeds':{}}
    cfg={'budget':10000000,'layers':6,'steps':2400,'split':'test','eval_batches':8,'seq':128,'batch':16}
    with modal.enable_output(),app.run():
        with cf.ThreadPoolExecutor(max_workers=2) as pool:
            futures={seed:pool.submit(remote_eval,[p],{**cfg,'seed':seed},f'verified_recursive_seed{seed}') for seed in [404,505,606]}
            for seed,f in futures.items():
                row=f.result()[0]
                if seed==404:d['hardware_matched_seed404']=row
                else:d['extra_seeds'][str(seed)]=row
                save(ART/'recursive_scale_verification.json',d)
    d['complete']=True;d['completed_at']=time.time();save(ART/'recursive_scale_verification.json',d)
if __name__=='__main__':main()
