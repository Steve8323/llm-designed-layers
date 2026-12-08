"""Coordinator: fixed-budget proposals/search, retraining and scale transfer.
Each remote call is reserved against the $25 cap before launch. No automatic retry.
"""
import concurrent.futures as cf, json, math, os, subprocess, threading,time,traceback
from pathlib import Path
import numpy as np
import torch
import modal
from cloud import app,batch_eval
from engine import Controller,baselines,validate,canonical
ROOT=Path(__file__).parent
RATE=.000542+2*.0000131+8*.00000222
CALL_CAP=962*RATE
LOCK=threading.Lock()
LEDGER={'cap':25.,'rate_per_sec':RATE,'pilot_reserved':1.25,'calls':[]}
ART=ROOT/'artifacts'; ART.mkdir(exist_ok=True)
GPU_NAME='L40S'
REMOTE_TIMEOUT=900
STEPS=1200
STOP=threading.Event()
if (ART/'spend.json').exists(): LEDGER=json.loads((ART/'spend.json').read_text())

def save(p,obj):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)

def remote_eval(proposals,config,label):
    cached=ART/(label+'.json')
    if cached.exists(): return json.loads(cached.read_text())
    if STOP.is_set(): raise RuntimeError('Executor stopped after another failure')
    with LOCK:
        used=LEDGER['pilot_reserved']+sum(c.get('accounted_upper',c['cap']) for c in LEDGER['calls'])
        if used+CALL_CAP>25: raise RuntimeError(f'BUDGET STOP: {used:.3f}+{CALL_CAP:.3f}>25')
        entry={'rate_per_sec':RATE,'gpu_requested':GPU_NAME,'timeout':REMOTE_TIMEOUT,'label':label,'cap':CALL_CAP,'estimate':((len(proposals)*7+10)*RATE if config.get('budget',100000)<=100000 else (len(proposals)*60+10)*RATE),'count':len(proposals),'start':time.time(),'config':config,'status':'running'}
        LEDGER['calls'].append(entry);save(ART/'spend.json',LEDGER)
        print(json.dumps({'launch':label,'count':len(proposals),'cap':CALL_CAP,'estimated_cost':entry['estimate'],'cumulative_upper_before':used}),flush=True)
    try:
        result=batch_eval.remote(proposals,config)
        elapsed=time.time()-entry['start']
        with LOCK:
            entry.update(status='completed',wall_seconds=elapsed,measured_training_seconds=sum(r['seconds'] for r in result),accounted_upper=min(CALL_CAP,(elapsed+62)*RATE))
            save(ART/'spend.json',LEDGER)
            print(json.dumps({'done':label,'seconds':elapsed,'cumulative_upper':LEDGER['pilot_reserved']+sum(c.get('accounted_upper',c['cap']) for c in LEDGER['calls'])}),flush=True)
        save(ART/(label+'.json'),result)
        return result
    except BaseException as exc:
        STOP.set()
        with LOCK:
            entry.update(status='error',error=str(exc),accounted_upper=CALL_CAP);save(ART/'spend.json',LEDGER)
        raise

def evaluate_many(props,config,label,chunk=12):
    cached=ART/(label+'.json')
    if cached.exists(): return json.loads(cached.read_text())
    chunks=[props[i:i+chunk] for i in range(0,len(props),chunk)]
    with cf.ThreadPoolExecutor(max_workers=min(4,len(chunks))) as pool:
        futures=[pool.submit(remote_eval,c,config,f'{label}_{i:03}') for i,c in enumerate(chunks)]
        result=[r for f in futures for r in f.result()]
    save(ART/(label+'.json'),result)
    return result

def parsed_proposals(path,expected):
    data=json.loads(Path(path).read_text())['proposals']
    assert len(data)==expected,(path,len(data))
    for p in data:validate(p['program']); assert p['heads'] in [1,4]
    return data

def tool_audit(events):
    ev=[json.loads(l) for l in Path(events).read_text().splitlines() if l.strip()]
    tools=[]
    for e in ev:
        item=e.get('item',{})
        if item.get('type') in ['command_execution','mcp_tool_call','web_search','collab_tool_call']:tools.append(item)
    return {'events':len(ev),'tool_events':tools,'tool_event_count':len(tools),'usage':[e.get('usage') for e in ev if e.get('type')=='turn.completed']}

def astra_round(round_no,previous):
    spec=(ROOT/'proposals/spec.txt').read_text().replace('zero-shot','recursive').replace('exactly 48','exactly 12').replace('48 diverse','12 diverse').replace('48 programs','12 programs').replace('not 48','not 12')
    spec=spec.replace('No measured results are available.','Previous measured validation results are supplied below. You may use them to improve the next batch. Do not call tools. Lower composite score is better; score = mean of LM loss/log256 and three synthetic losses/log16.')
    # First recursive round receives no prior results; subsequent rounds see every prior candidate.
    prior=[{k:r[k] for k in ['proposal','score','metrics','status']} for r in previous]
    prompt=spec+'\nPrior recursive-condition results (empty in round0):\n'+json.dumps(prior)
    stem=ROOT/'proposals'/f'recursive_{round_no}'
    if stem.with_suffix('.json').exists(): return parsed_proposals(stem.with_suffix('.json'),12)
    stem.with_suffix('.prompt.txt').write_text(prompt)
    schema=json.loads((ROOT/'proposals/schema48.json').read_text());schema['properties']['proposals']['minItems']=12;schema['properties']['proposals']['maxItems']=12
    save(ROOT/'proposals/schema12.json',schema)
    cmd=['codex','exec','-m','gpt-6-astra','-s','read-only','-C','/tmp/primnas-astra-proposer','--skip-git-repo-check','--ephemeral','-c','web_search="disabled"','--json','--output-schema',str(ROOT/'proposals/schema12.json'),'-o',str(stem.with_suffix('.json'))]
    with open(stem.with_suffix('.events.jsonl'),'w') as out,open(stem.with_suffix('.stderr'),'w') as err:
        subprocess.run(cmd,input=prompt,text=True,stdout=out,stderr=err,check=True,timeout=1800)
    audit=tool_audit(stem.with_suffix('.events.jsonl'));save(stem.with_suffix('.audit.json'),audit)
    if audit['tool_event_count']:raise RuntimeError('Astra invoked tools; condition contaminated')
    return parsed_proposals(stem.with_suffix('.json'),12)

def run_astra():
    # Zero-shot call started independently before any measured results existed.
    deadline=time.time()+1800
    while not (ROOT/'proposals/zero.json').exists():
        if time.time()>deadline:raise RuntimeError('zero-shot output unavailable')
        time.sleep(5)
    audit=tool_audit(ROOT/'proposals/zero.events.jsonl');save(ROOT/'proposals/zero.audit.json',audit)
    if audit['tool_event_count']:raise RuntimeError('zero-shot tool contamination')
    zero=evaluate_many(parsed_proposals(ROOT/'proposals/zero.json',48),{'steps':STEPS},'astra_zero')
    recursive=[]
    for i in range(4):
        p=astra_round(i,recursive)
        recursive+=evaluate_many(p,{'steps':STEPS},f'astra_recursive_round{i}',chunk=12)
        save(ART/'astra_recursive.json',recursive)
    return {'astra_zero':zero,'astra_recursive':recursive}

def run_searches():
    torch.set_num_threads(1);torch.manual_seed(20261115)
    ctl=Controller();opt=torch.optim.Adam(ctl.parameters(),lr=.003)
    random_ctl=Controller(); logs={'rl':[],'random':[]}
    for it in range(40):
        rl=[ctl.sample() for _ in range(24)]
        random_samples=[random_ctl.sample(uniform=True)[0] for _ in range(24)]
        for j,(p,_,_) in enumerate(rl):p['name']=f'rl_{it*24+j:04}'
        for j,p in enumerate(random_samples):p['name']=f'random_{it*24+j:04}'
        with cf.ThreadPoolExecutor(max_workers=2) as pool:
            fa=pool.submit(evaluate_many,[p for p,_,_ in rl],{'steps':STEPS},f'rl_batch{it:03}',12)
            fb=pool.submit(evaluate_many,random_samples,{'steps':STEPS},f'random_batch{it:03}',12)
            rr,rs=fa.result(),fb.result()
        # Smooth capped reward limits pathological failed candidates' influence.
        rewards=torch.tensor([-min(r['score'],3.) for r in rr]);adv=rewards-(rewards.sum()-rewards)/23
        loss=-sum(a*lp for a,(_,lp,_) in zip(adv,rl))/24-.001*sum(ent for _,_,ent in rl)/24
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(ctl.parameters(),5);opt.step()
        logs['rl']+=rr;logs['random']+=rs
        for k in logs:save(ART/(k+'.json'),logs[k])
        torch.save(ctl.state_dict(),ART/'controller.pt')
    return {'rl_48':logs['rl'][:48],'rl_960':logs['rl'],'random_48':logs['random'][:48],'random_960':logs['random']}

def key(p):return json.dumps([canonical(p['program']),p['heads']])
def top_unique(rows,n):
    chosen=[];seen=set()
    for r in sorted(rows,key=lambda r:r['score']):
        k=key(r['proposal'])
        if r['status']=='ok' and k not in seen:chosen.append(r);seen.add(k)
        if len(chosen)==n:return chosen
    raise RuntimeError('not enough valid distinct candidates')

def main():
    save(ART/'protocol.json',{'E':48,'extended_E':960,'recursive_rounds':4,'per_round':12,'proxy_steps':STEPS,'proxy_budget':100000,'proxy_layers':2,'seed':0,'batch':16,'seq':64,'rate':RATE,'call_timeout':900,'startup_timeout':60,'total_cap':25,'scale_budgets':[1000000,10000000],'scale_layers':[4,6],'scale_steps':2400,'scale_batch':16,'scale_seq':128,'validation_seeds':[101,202,303],'ranking':'lower normalized loss better'})
    with modal.enable_output(),app.run():
        with cf.ThreadPoolExecutor(max_workers=2) as pool:
            fs=pool.submit(run_searches);fa=pool.submit(run_astra)
            conditions=fs.result();conditions.update(fa.result())
        hands=evaluate_many([dict(p,name=k,nearest_design=k) for k,p in baselines().items()],{'steps':STEPS},'baselines')
        conditions['hand']=hands;save(ART/'conditions.json',conditions)
        # Select solely on validation, then evaluate new seeds on untouched test.
        selected={c:top_unique(rows,3) for c,rows in conditions.items()}
        save(ART/'selected.json',selected)
        unique={key(r['proposal']):r['proposal'] for rows in selected.values() for r in rows}
        validation={}
        for seed in [101,202,303]:
            rows=evaluate_many(list(unique.values()),{'steps':STEPS,'seed':seed,'split':'test','eval_batches':8},f'validation_seed{seed}')
            for r in rows:validation.setdefault(key(r['proposal']),[]).append(r)
        save(ART/'validation.json',validation)
        # Top2 from each condition defined before reading test results, plus both softmax baselines.
        scale_props={key(r['proposal']):r['proposal'] for rows in selected.values() for r in rows[:2]}
        for name in ['softmax_1h','softmax_4h']:
            p=dict(baselines()[name],name=name);scale_props[key(p)]=p
        save(ART/'scale_candidates.json',list(scale_props.values()))
        scale={}
        for budget,layers in [(1000000,4),(10000000,6)]:
            # One candidate per call keeps each large run mechanically bounded.
            rows=evaluate_many(list(scale_props.values()),{'budget':budget,'layers':layers,'steps':2400,'seed':404,'split':'test','eval_batches':8,'seq':128,'batch':16},f'scale_{budget}',chunk=1)
            scale[str(budget)]=rows;save(ART/'scale.json',scale)
    save(ART/'completion.json',{'status':'complete','time':time.time(),'conditions':list(conditions)})

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        save(ART/'failure.json',{'error':str(exc),'traceback':traceback.format_exc(),'time':time.time()});raise
