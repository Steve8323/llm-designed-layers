"""Why does loss rise from 1M to 10M? Same harness data/scoring, plus train-curve logging and recipe variants."""
import modal, json, sys
from pathlib import Path
ROOT=Path(__file__).parent.parent
image=modal.Image.debian_slim(python_version='3.11').pip_install('torch==2.6.0','numpy').add_local_dir(ROOT,remote_path='/root/experiment',ignore=['artifacts','proposals','*.log','__pycache__','scale_diag'])
app=modal.App('astra-scale-diag')

@app.function(image=image,gpu='L40S',cpu=(2,2),memory=(8192,8192),timeout=900,startup_timeout=60,retries=0,max_containers=6,scaledown_window=2)
def run(job):
    import sys,math,time,torch,numpy as np
    import torch.nn.functional as F
    sys.path.insert(0,'/root/experiment')
    from harness import make_batch,TASKS
    from engine import Model
    seed=404; torch.manual_seed(seed); np.random.seed(seed); dev='cuda'
    p=job['proposal']; steps=job.get('steps',2400); lr=job['lr']; seq=128; batch=16
    m=Model(p['program'],heads=p['heads'],budget=job['budget'],layers=job['layers'],vocab=256,max_seq=256).to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01)
    wu=job.get('warmup',0); cos=job.get('cosine',False)
    def lr_at(s):
        f=min(1,(s+1)/wu) if wu else 1
        if cos: f*=0.5*(1+math.cos(math.pi*s/steps))
        return lr*f
    curve=[]; acc={t:[] for t in TASKS}; gn=[]; t0=time.time()
    for s in range(steps):
        for g in opt.param_groups: g['lr']=lr_at(s)
        task=TASKS[s%4]; x,y=make_batch(task,'train',1000000+seed*100000+s,batch,seq,dev)
        loss=F.cross_entropy(m(x).flatten(0,1),y.flatten())
        opt.zero_grad(set_to_none=True); loss.backward()
        gn.append(torch.nn.utils.clip_grad_norm_(m.parameters(),1).item()); opt.step()
        acc[task].append(loss.item())
        if (s+1)%200==0:
            curve.append({'step':s+1,**{t:float(np.mean(acc[t][-50:])) for t in TASKS},'gradnorm_med':float(np.median(gn[-200:]))})
    m.eval(); met={}
    with torch.no_grad():
        for ti,task in enumerate(TASKS):
            ls=[]
            for j in range(8):
                x,y=make_batch(task,'test',90000000+ti*1000+j,batch,seq,dev); ls.append(F.cross_entropy(m(x).flatten(0,1),y.flatten()).item())
            met[task]=float(np.mean(ls))
    score=(met['lm']/math.log(256)+sum(met[t]/math.log(16) for t in TASKS[1:]))/4
    return {**{k:v for k,v in job.items() if k!='proposal'},'name':p['name'],'width':m.width,'params':m.nparams,'score':score,'test':met,'curve':curve,'seconds':time.time()-t0}

@app.local_entrypoint()
def main():
    sel=json.load(open(ROOT/'artifacts/selected.json'))
    progs=[sel['hand'][0]['proposal'],sel['astra_zero'][0]['proposal']]
    variants=[dict(budget=1000000,layers=4,lr=1e-3,tag='1M_L4_lr1e-3 (primary)'),
              dict(budget=10000000,layers=6,lr=1e-3,tag='10M_L6_lr1e-3 (primary)'),
              dict(budget=10000000,layers=4,lr=1e-3,tag='10M_L4_lr1e-3'),
              dict(budget=10000000,layers=6,lr=3e-4,tag='10M_L6_lr3e-4'),
              dict(budget=10000000,layers=6,lr=1e-4,tag='10M_L6_lr1e-4'),
              dict(budget=10000000,layers=6,lr=1e-3,warmup=200,cosine=True,tag='10M_L6_lr1e-3_wu_cos')]
    jobs=[{**v,'proposal':{'name':p.get('name'),'program':p['program'],'heads':p['heads']}} for p in progs for v in variants]
    out=[]
    for r in run.map(jobs,return_exceptions=True):
        out.append(r if isinstance(r,dict) else {'error':repr(r)}); print(json.dumps({k:r[k] for k in ('name','tag','score','test','width')} if isinstance(r,dict) else r),flush=True)
    json.dump(out,open(Path(__file__).parent/'diag1.json','w'),indent=1)
