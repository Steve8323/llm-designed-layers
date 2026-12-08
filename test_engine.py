import json
import torch
from engine import Model,Controller,baselines,validate,canonical,parameter_formula

def run():
    torch.set_num_threads(1); torch.manual_seed(123)
    rows=[]
    for name,p in baselines().items():
        validate(p['program'])
        model=Model(**p,budget=100000,layers=2,max_seq=128)
        x=torch.randint(0,256,(2,24)); changed=x.clone(); changed[:,12:]=torch.randint(0,256,(2,12))
        y=model(x); yz=model(changed)
        assert torch.equal(y[:,:12],yz[:,:12]),name
        loss=y.square().mean(); loss.backward()
        assert torch.isfinite(y).all(),name
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()),name
        assert 85000<=model.nparams<=100000
        rows.append({'name':name,'params':model.nparams,'width':model.width,'causal':True,'finite_backward':True})
    bad=[[('score',0,0)],[('apply',0,0)],[('lin',1,-1)],[('lin',0,0)]]
    for p in bad:
        try: validate(p)
        except ValueError: pass
        else: raise AssertionError(p)
    assert canonical([('lin',0,-1),('relu',0,-1)])==[('relu',0,-1)]
    ctl=Controller()
    for i in range(50):
        p,lp,ent=ctl.sample(uniform=i%2==0)
        validate(p['program']); validate(canonical(p['program']))
        assert torch.isfinite(lp) and torch.isfinite(ent)
    for budget in (100000,1000000,10000000):
        for name,p in baselines().items():
            m=Model(**p,budget=budget,layers=2,max_seq=128)
            assert m.nparams<=budget
    print(json.dumps({'status':'passed','baseline_checks':rows,'controller_samples':50,'invalid_programs_rejected':4},indent=2))
if __name__=='__main__': run()
