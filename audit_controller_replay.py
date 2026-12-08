"""Replay CPU controller decisions against saved GPU evaluation receipts."""
import json,torch,time
from engine import Controller
from pathlib import Path
A=Path(__file__).parent/'artifacts'
rlrows=json.load(open(A/'rl.json'));randomrows=json.load(open(A/'random.json'))
assert len(rlrows)==len(randomrows)==960
start=time.time();torch.set_num_threads(1);torch.manual_seed(20261115)
ctl=Controller();opt=torch.optim.Adam(ctl.parameters(),lr=.003);random_ctl=Controller();bad=[]
def same(a,b):return a['heads']==b['heads'] and json.dumps(a['program'])==json.dumps(b['program'])
for it in range(40):
 samples=[ctl.sample() for _ in range(24)]
 uniform=[random_ctl.sample(uniform=True)[0] for _ in range(24)]
 for j,((p,_,_),q) in enumerate(zip(samples,uniform)):
  i=it*24+j
  if not same(p,rlrows[i]['proposal']):bad.append(['rl',i])
  if not same(q,randomrows[i]['proposal']):bad.append(['random',i])
 rewards=torch.tensor([-min(r['score'],3.) for r in rlrows[it*24:(it+1)*24]])
 adv=rewards-(rewards.sum()-rewards)/23
 loss=-sum(a*lp for a,(_,lp,_) in zip(adv,samples))/24-.001*sum(e for _,_,e in samples)/24
 opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(ctl.parameters(),5);opt.step()
result={'status':'PASS' if not bad else 'FAIL','decisions_checked':1920,'policy_updates':40,'mismatches':bad,'seconds':time.time()-start,'scope':'Controller replay only; no candidate-model training or scoring'}
json.dump(result,open(A/'controller_replay_audit.json','w'),indent=2);print(json.dumps(result));assert not bad
