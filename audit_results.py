"""Independent artifact audit; no training, model inference, or paid operations.

Checks recorded provenance/consistency, not provider billing or actual optimizer
updates. Run again after completion. Missing final artifacts produce INCOMPLETE;
--allow-incomplete permits that status without a failing process exit code.
"""
import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent
ART=ROOT/'artifacts'
TASKS=('lm','recall','copy','count')
EXPECTED={'astra_zero':48,'astra_recursive':48,'rl_48':48,'rl_960':960,'random_48':48,'random_960':960,'hand':6}
ERRORS=[]; MISSING=[]; WARNINGS=[]; CHECKS=Counter(); BLOCKER=None; OPTIONAL_MISSING={} 

def require(ok,message):
    CHECKS['assertions']+=1
    if not ok: ERRORS.append(message)

def read(path):
    if not path.exists(): MISSING.append(str(path.relative_to(ROOT))); return None
    try:return json.loads(path.read_text())
    except Exception as exc:ERRORS.append(f'{path.name}: invalid JSON: {exc}');return None

def canon(prog):
    needed={len(prog)}
    for i in range(len(prog),0,-1):
        if i in needed:
            _,a,b=prog[i-1];needed.add(a)
            if b>=0:needed.add(b)
    remap={0:0}; out=[]
    for i,(op,a,b) in enumerate(prog,1):
        if i in needed:out.append([op,remap[a],remap[b] if b>=0 else -1]);remap[i]=len(out)
    return out

def key(p):return json.dumps([canon(p['program']),p['heads']])

def selected_top(rows,n):
    out=[];seen=set()
    for r in sorted(rows,key=lambda r:r['score']):
        k=key(r['proposal'])
        if r['status']=='ok' and k not in seen:out.append(r);seen.add(k)
        if len(out)==n:break
    return out

def finite(x):return isinstance(x,(int,float)) and math.isfinite(x)

def check_row(r, label, *, budget, layers,steps,seed,split,batch,seq):
    from engine import validate
    CHECKS['records']+=1
    for name,value in dict(budget=budget,layers=layers,steps=steps,seed=seed,split=split,batch=batch,seq=seq).items():
        require(r.get(name)==value,f'{label}: {name} {r.get(name)!r} != {value!r}')
    p=r['proposal']
    try:validate(p['program'])
    except Exception as exc:ERRORS.append(f'{label}: invalid program {exc}');return
    require(p['heads'] in (1,4),f'{label}: invalid heads')
    nlin=sum(i[0]=='lin' for i in canon(p['program']))
    width=r['width']; count=layers*((4+nlin)*width**2+(7+nlin)*width)+(2*256+256+2)*width+256
    next_count=layers*((4+nlin)*(width+4)**2+(7+nlin)*(width+4))+(2*256+256+2)*(width+4)+256
    require(r['params']==count,f'{label}: parameter formula disagrees')
    require(0<count<=budget and next_count>budget and width%4==0,f'{label}: width is not largest admissible multiple of4')
    require(r.get('train_tokens')==steps*batch*seq,f'{label}: recorded token budget disagrees')
    require('NVIDIA' in r.get('device',''),f'{label}: no NVIDIA execution receipt')
    require(finite(r.get('seconds')) and r['seconds']>0,f'{label}: invalid timing')
    require(finite(r.get('score')),f'{label}: nonfinite score')
    require(r.get('status') in ('ok','failed'),f'{label}: invalid status')
    if r['status']=='ok':
        require(not r.get('error'),f'{label}: ok result carries error')
        m=r['metrics']
        for task in TASKS:
            require(finite(m.get(task+'_loss')) and m[task+'_loss']>=0,f'{label}: invalid {task} loss')
            require(finite(m.get(task+'_accuracy')) and 0<=m[task+'_accuracy']<=1,f'{label}: invalid {task} accuracy')
        if all(finite(m.get(t+'_loss')) for t in TASKS):
            expected=(m['lm_loss']/math.log(256)+sum(m[t+'_loss']/math.log(16) for t in TASKS[1:]))/4
            require(math.isclose(expected,r['score'],abs_tol=1e-10,rel_tol=1e-10),f'{label}: composite differs from per-task losses')
    else:
        CHECKS['failed_candidates']+=1
        require(r.get('error') and r['score']==10.,f'{label}: malformed failed-candidate result')

def audit_proposers():
    from engine import validate
    for stem,count in [('zero',48)]+[(f'recursive_{i}',12) for i in range(4)]:
        output=read(ROOT/'proposals'/f'{stem}.json')
        path=ROOT/'proposals'/f'{stem}.events.jsonl'
        if not path.exists():MISSING.append(str(path.relative_to(ROOT)));continue
        try:events=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        except Exception as exc:ERRORS.append(f'{stem}: malformed events {exc}');continue
        require(sum(e.get('type')=='turn.completed' for e in events)==1,f'{stem}: expected exactly one completed model turn')
        unexpected=[e for e in events if e.get('item',{}).get('type') not in (None,'agent_message','reasoning')]
        require(not unexpected,f'{stem}: tool or unrecognized item events: {[e.get("item",{}).get("type") for e in unexpected]}')
        require(not any(e.get('type') in ('error','turn.failed') for e in events),f'{stem}: failed proposer events')
        if output is None:continue
        props=output['proposals'];require(len(props)==count,f'{stem}: expected {count} proposals')
        for p in props:
            try:validate(p['program'])
            except Exception as exc:ERRORS.append(f'{stem}: invalid program {exc}')
            require(bool(p.get('nearest_design')),f'{stem}: missing nearest published design')
        CHECKS['proposer_calls']+=1
        # Verify all prior recursive results, not only winners, were supplied.
        if stem.startswith('recursive_'):
            r=int(stem.rsplit('_',1)[1]);prompt_path=ROOT/'proposals'/f'{stem}.prompt.txt'
            if not prompt_path.exists():MISSING.append(str(prompt_path.relative_to(ROOT)));continue
            prompt=prompt_path.read_text(); marker='Prior recursive-condition results (empty in round0):\n'
            require(marker in prompt,f'{stem}: prior-results marker missing')
            if marker in prompt:
                prior=json.loads(prompt.split(marker,1)[1]);require(len(prior)==r*12,f'{stem}: incomplete prior results')
                expected=[]
                for j in range(r):
                    rows=read(ART/f'astra_recursive_round{j}.json')
                    if rows is not None:expected.extend({k:x[k] for k in ('proposal','score','metrics','status')} for x in rows)
                require(prior==expected,f'{stem}: displayed history differs from recorded measured results')

def audit_posthoc(protocol, conditions, completion):
    path=ART/'posthoc_controls.json'
    if not path.exists():return
    data=read(path)
    if data is None:return
    require(data.get('posthoc') is True,'QKVO controls must be labeled posthoc')
    if completion:require(data.get('complete') is True,'primary complete but declared posthoc controls are unfinished')
    require(set(data.get('fresh',{}))=={'101','202','303'},'posthoc fresh-seed set incomplete')
    require(set(data.get('scale',{}))=={'1000000','10000000'},'posthoc scale-size set incomplete')
    qkvo=[['lin',0,-1],['lin',0,-1],['lin',0,-1],['score',1,2],['exp',4,-1],['norm',5,-1],['apply',6,3],['lin',7,-1]]
    expected={key({'program':qkvo,'heads':h}) for h in (1,4)}
    def group(rows,label,**config):
        require(len(rows)==2 and {key(r['proposal']) for r in rows}==expected,f'{label}: expected exactly QKVO1h and4h')
        for r in rows:
            require([list(x) for x in r['proposal']['program']]==qkvo,f'{label}: program is not exact standard QKVO')
            check_row(r,label,**config)
            CHECKS['posthoc_records']+=1
    group(data.get('proxy',[]),'posthoc proxy',budget=100000,layers=2,steps=protocol['proxy_steps'],seed=0,split='val',batch=16,seq=64)
    for seed in (101,202,303):
        group(data.get('fresh',{}).get(str(seed),[]),f'posthoc seed{seed}',budget=100000,layers=2,steps=protocol['proxy_steps'],seed=seed,split='test',batch=16,seq=64)
    for budget,layers in ((1000000,4),(10000000,6)):
        group(data.get('scale',{}).get(str(budget),[]),f'posthoc scale{budget}',budget=budget,layers=layers,steps=protocol['scale_steps'],seed=404,split='test',batch=16,seq=128)
    require({'stage':'proxy','name':'standard_softmax_4h'} in data.get('reused',[]),'posthoc4h proxy reuse receipt missing')
    if conditions:
        k4=key({'program':qkvo,'heads':4})
        original=next((r for r in conditions['astra_zero'] if key(r['proposal'])==k4),None)
        reused=next((r for r in data.get('proxy',[]) if key(r['proposal'])==k4),None)
        require(original is not None and reused is not None,'posthoc4h proxy cannot be traced to zero-shot result')
        if original is not None and reused is not None:
            require({k:v for k,v in original.items() if k!='proposal'}=={k:v for k,v in reused.items() if k!='proposal'},'posthoc4h proxy differs from its original measured receipt')
    WARNINGS.append('Optional posthoc QKVO controls checked separately; primary six-hand-baseline selection remains unchanged.')

def audit_supplemental(protocol, selected, primary_scale, completion):
    path=ART/'supplemental_scale.json'
    if not path.exists():return
    data=read(path)
    if data is None:return
    require(data.get('posthoc') is True,'supplemental scale must be labeled posthoc')
    require(bool(data.get('reason')),'supplemental scale rationale missing')
    if completion:require(data.get('complete') is True,'primary complete but declared supplemental scale is unfinished')
    if not selected:
        ERRORS.append('supplemental scale exists without frozen selected candidates');return
    expected={key(rows[2]['proposal']) for rows in selected.values()}
    candidates=data.get('candidates',[])
    require(len(candidates)==len(expected) and {key(p) for p in candidates}==expected,'supplemental candidates must be ALL distinct frozen third candidates')
    require(set(data.get('scale',{}))=={'1000000','10000000'},'supplemental scale-size set incomplete')
    for budget,layers in ((1000000,4),(10000000,6)):
        rows=data.get('scale',{}).get(str(budget),[])
        require(len(rows)==len(expected) and {key(r['proposal']) for r in rows}==expected,f'supplemental{budget}: missing, extra, or duplicate third candidate')
        existing={key(r['proposal']):r for r in (primary_scale or {}).get(str(budget),[])}
        for r in rows:
            check_row(r,f'supplemental{budget}',budget=budget,layers=layers,steps=protocol['scale_steps'],seed=404,split='test',batch=16,seq=128)
            CHECKS['supplemental_scale_records']+=1
            k=key(r['proposal'])
            if k in existing:require(r==existing[k],f'supplemental{budget}: reused primary result differs from original receipt')
    WARNINGS.append('Supplemental scales cover every frozen third candidate after observing fresh-seed instability; these are posthoc results, separate from primary top2 transfer.')

def audit_diagnostics(protocol, selected, primary_scale, completion):
    path=ART/'scale_diagnostics.json'
    if not path.exists():return
    data=read(path); dp=read(ART/'diagnostic_protocol.json'); post=read(ART/'posthoc_controls.json')
    if data is None or dp is None or post is None:return
    require(data.get('posthoc') is True,'10M sensitivity panel must be labeled posthoc')
    require(bool(data.get('reason')),'10M sensitivity panel rationale missing')
    blocked=bool(BLOCKER) and data.get('status')=='blocked' and data.get('complete') is False
    if completion:require(data.get('complete') is True or blocked,'primary complete but declared sensitivity panel is neither complete nor documented blocked')
    required_conditions=['astra_zero','astra_recursive','rl_960','random_960']
    if not selected or not primary_scale:
        ERRORS.append('10M sensitivity panel exists without frozen selection/primary scale');return
    expected=[selected[c][0]['proposal'] for c in required_conditions]
    controls=[r['proposal'] for r in post['proxy'] if r['proposal']['heads']==4]
    require(len(controls)==1,'10M diagnostics require exactly one standard4h control')
    if not controls:return
    expected+=controls
    ek=Counter(key(p) for p in expected)
    require(len(data.get('candidates',[]))==5 and Counter(key(p) for p in data['candidates'])==ek,'10M diagnostics are not exact five frozen representatives')
    require(dp.get('extra_seeds')==[505,606] and dp.get('lower_lr_seed')==404,'diagnostic protocol seeds changed')
    require(dp.get('lower_lr')==.0003 and dp.get('original_lr')==.001,'diagnostic protocol LR changed')
    require(dp.get('budget')==10000000 and dp.get('steps')==2400,'diagnostic protocol scale/steps changed')
    source={key(r['proposal']):r for r in primary_scale['10000000']+post['scale']['10000000']}
    original=data.get('original_seed404',[])
    require(len(original)==5 and Counter(key(r['proposal']) for r in original)==ek,'diagnostic original-seed panel incomplete')
    for r in original:require(r==source.get(key(r['proposal'])),'diagnostic original seed404 receipt differs from frozen primary/control result')
    def group(rows,label,seed,lr):
        actual=Counter(key(r['proposal']) for r in rows)
        require(not (actual-ek),f'{label}: contains unexpected or duplicate representative')
        wanted_count=3 if blocked and seed==606 else (0 if blocked and lr==.0003 else 5)
        require(len(rows)==wanted_count,f'{label}: expected {wanted_count} recorded results under declared completion/blocker state')
        if not blocked:require(actual==ek,f'{label}: not exact five representatives')
        OPTIONAL_MISSING[label]=list((ek-actual).elements())
        for r in rows:
            check_row(r,label,budget=10000000,layers=6,steps=2400,seed=seed,split='test',batch=16,seq=128)
            require(r.get('learning_rate')==lr,f'{label}: wrong recorded learning rate')
            require('A100' in r.get('device',''),f'{label}: expected matched A100 hardware')
            CHECKS['diagnostic_new_runs']+=1
    group(data.get('hardware_matched_seed404',[]),'diagnostic hardware-matched404',404,.001)
    require(set(data.get('extra_seeds',{}))=={'505','606'},'diagnostic extra seed set incomplete')
    for seed in (505,606):group(data.get('extra_seeds',{}).get(str(seed),[]),f'diagnostic seed{seed}',seed,.001)
    group(data.get('lower_lr_seed404',[]),'diagnostic lowerLR',404,.0003)
    primary_path=ART/'harness_primary.py'
    if not primary_path.exists():MISSING.append(str(primary_path.relative_to(ROOT)))
    else:
        old=primary_path.read_text(); new=(ROOT/'harness.py').read_text()
        require(hashlib.sha256(old.encode()).hexdigest()==dp.get('primary_harness_sha256'),'archived primary harness hash differs from diagnostic protocol')
        require(hashlib.sha256(new.encode()).hexdigest()==dp.get('extended_harness_sha256'),'extended harness hash differs from diagnostic protocol')
        normalized=new.replace("device='cuda',lr=None):", "device='cuda'):")
        normalized=normalized.replace("    actual_lr=lr if lr is not None else (.003 if budget<=100000 else .001)\n    assert actual_lr>0\n    opt=torch.optim.AdamW(model.parameters(),lr=actual_lr,weight_decay=.01)","    opt=torch.optim.AdamW(model.parameters(),lr=.003 if budget<=100000 else .001,weight_decay=.01)")
        normalized=normalized.replace("out={'learning_rate':actual_lr,'proposal':proposal", "out={'proposal':proposal")
        require(normalized==old,'harness changed beyond explicit optionalLR argument, positivity assertion, and recorded LR')
    for budget in ('1000000','10000000'):
        consolidated=read(ART/f'scale_{budget}.json')
        require(consolidated==primary_scale[budget],f'primary scale{budget} changed relative to original consolidated stage receipt')
    train_intervals=[(1000000+seed*100000,1000000+seed*100000+2400) for seed in (0,101,202,303,404,505,606)]
    require(all(a[1]<=b[0] or b[1]<=a[0] for i,a in enumerate(train_intervals) for b in train_intervals[i+1:]),'diagnostic and original training seed intervals overlap')
    require(max(b for a,b in train_intervals)<80000000,'diagnostic training seed overlaps scoring ranges')
    if blocked:
        require(CHECKS['diagnostic_new_runs']==BLOCKER.get('diagnostic_completed_a100_runs')==13,'blocked diagnostic completed-run count differs from receipt')
        require(BLOCKER.get('diagnostic_planned_a100_runs')==20,'blocked diagnostic planned-run count differs from receipt')
        WARNINGS.append('Optional A100 diagnostics blocked:13 of20 runs recorded; two seed606 results and all five lower-LR runs are absent. Only available subsets are validated; original L40S404 remains a separate reference.')
    else:WARNINGS.append('10M sensitivity panel uses five prespecified representatives on matched A100 hardware, seeds404/505/606 and one common lower LR. Original L40S404 is preserved as a reference, not pooled into A100 seed means; primary results remain unchanged.')

def audit_recursive_verification(selected, validations, completion):
    path=ART/'recursive_scale_verification.json'
    if not path.exists():return
    data=read(path);sup=read(ART/'supplemental_scale.json')
    if data is None or sup is None:return
    require(data.get('posthoc') is True,'recursive scale replication must be labeled posthoc')
    require(bool(data.get('selection')),'recursive scale replication selection explanation missing')
    blocked=bool(BLOCKER) and data.get('status')=='blocked' and data.get('complete') is False
    if completion:require(data.get('complete') is True or blocked,'primary complete but recursive replication is neither complete nor documented blocked')
    if not selected or not validations:
        ERRORS.append('recursive scale replication exists without frozen selection/fresh-proxy results');return
    candidates=selected['astra_recursive']
    best=min(candidates,key=lambda r:sum(x['score'] for x in validations[key(r['proposal'])])/3)
    expected=key(best['proposal'])
    require(key(data['proposal'])==expected,'replicated recursive architecture is not lowest fresh-proxy three-seed mean among frozen top3')
    require(len(validations[expected])==3 and all(x['status']=='ok' for x in validations[expected]),'recursive replication selection lacks three successful fresh-proxy seeds')
    original=next((r for r in sup['scale']['10000000'] if key(r['proposal'])==expected),None)
    require(original is not None and data.get('seed404')==original,'recursive replication original404 receipt differs from supplemental scale result')
    require(set(data.get('extra_seeds',{}))==(set() if blocked else {'505','606'}),'recursive replication extra seed set differs from completion/blocker state')
    for seed in (404,505,606):
        r=data.get('hardware_matched_seed404') if seed==404 else data.get('extra_seeds',{}).get(str(seed))
        require((r is None) if blocked else (r is not None),f'recursive replication seed{seed}: result presence differs from completion/blocker state')
        if r is None:
            OPTIONAL_MISSING[f'recursive replication seed{seed}']=[expected]
            continue
        require(key(r['proposal'])==expected,f'recursive replication seed{seed}: architecture changed')
        check_row(r,f'recursive replication seed{seed}',budget=10000000,layers=6,steps=2400,seed=seed,split='test',batch=16,seq=128)
        require(r.get('learning_rate')==.001,f'recursive replication seed{seed}: learning rate changed')
        require('A100' in r.get('device',''),f'recursive replication seed{seed}: expected matched A100 hardware')
        CHECKS['recursive_replication_new_runs']+=1
    if blocked:WARNINGS.append('Recursive winner A100 replication was not launched:all three optional runs are absent. Only selection and the original L40S404 reference are verified; no replication success is claimed.')
    else:WARNINGS.append('Recursive winner replication is posthoc: architecture selected using fresh-proxy test-seed means, then replicated at10M on matched A100404/505/606 on the existing fixed test set. L40S404 remains a separate reference, not part of the matched seed mean.')

def audit_blocker():
    global BLOCKER
    if not (ART/'final_blocker.json').exists():return
    BLOCKER=read(ART/'final_blocker.json')
    if not BLOCKER:return
    require(BLOCKER.get('primary_complete') is True,'blocker receipt does not preserve primary completion')
    require(BLOCKER.get('no_automatic_retry') is True and BLOCKER.get('no_local_paid_executor') is True,'blocker receipt leaves retry or executor active')
    require(BLOCKER.get('missing')==['2 seed606 diagnostic results','5 lower-learning-rate runs','3 recursive-candidate A100 replications'],'blocker missing-run declaration differs from bounded optional scope')
    require('workspace is disabled' in BLOCKER.get('error',''),'blocker error is not documented workspace disable')
    source=ROOT/BLOCKER.get('source_log','')
    require(source.is_file(),'blocker source log absent')
    if source.is_file():
        log=source.read_text()
        require('ConflictError' in log and ' is disabled' in log and 'Stopping app' in log,'executor log does not corroborate disabled-workspace shutdown')
    shutdown=read(ART/'shutdown_receipt.json');inventory=read(ART/'app_inventory_final.json')
    if shutdown is not None and inventory is not None:
        require(shutdown.get('all_task_owned_apps_stopped') is True and shutdown.get('no_automatic_retry') is True,'shutdown receipt is incomplete')
        owned=shutdown.get('owned_apps',[]);raw={r['app_id']:r for r in inventory}
        ids={r['app_id'] for r in owned}
        require(BLOCKER.get('stopped_app') in ids,'blocked app absent from shutdown evidence')
        logged=set()
        for p in ART.glob('*.log'):
            logged.update(re.findall(r'https://modal.com/apps/[^\s]+/(ap-[A-Za-z0-9]+)',p.read_text(errors='replace')))
        require(logged<=ids,'some logged task-owned apps missing from shutdown inventory')
        require(len(owned)==9 and len(ids)==9,'expected nine distinct task-owned apps in shutdown receipt')
        for r in owned:
            require(r==raw.get(r['app_id']),'shutdown receipt differs from provider inventory')
            require(r.get('state')=='stopped' and str(r.get('tasks'))=='0',f'{r["app_id"]}: task-owned app not stopped with zero tasks')
        CHECKS['stopped_owned_apps']=len(owned)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--allow-incomplete',action='store_true');args=ap.parse_args()
    audit_blocker()
    protocol=read(ART/'protocol.json');conditions=read(ART/'conditions.json');selected=read(ART/'selected.json')
    validations=read(ART/'validation.json');scale=read(ART/'scale.json');scale_props=read(ART/'scale_candidates.json')
    completion=read(ART/'completion.json');ledger=read(ART/'spend.json')
    if protocol:
        require(protocol['E']==48 and protocol['extended_E']==960,'evaluation budgets differ from preregistered48/960')
        require(protocol['validation_seeds']==[101,202,303],'fresh validation seeds changed')
        require(protocol['scale_budgets']==[1000000,10000000],'scale budgets changed')
        # This checks the declared deterministic seed protocol; no model is executed.
        train_ranges=[(1000000+s*100000,1000000+s*100000+max(protocol['proxy_steps'],protocol['scale_steps'])) for s in (0,101,202,303,404)]
        score_ranges=[(80000000,80003008),(90000000,90003008)]
        ranges=train_ranges+score_ranges
        require(all(a[1]<=b[0] or b[1]<=a[0] for i,a in enumerate(ranges) for b in ranges[i+1:]),'train/evaluation seed intervals overlap')
    if protocol and conditions:
        require(set(conditions)==set(EXPECTED),'unexpected/missing conditions')
        for name,n in EXPECTED.items():
            rows=conditions.get(name,[]);require(len(rows)==n,f'{name}: expected {n} evaluations, saw {len(rows)}')
            CHECKS[name+'_unique_architectures']=len({key(r['proposal']) for r in rows})
            for i,row in enumerate(rows):check_row(row,f'{name}[{i}]',budget=100000,layers=2,steps=protocol['proxy_steps'],seed=0,split='val',batch=16,seq=64)
        for family in ('rl','random'):
            require(conditions[family+'_48']==conditions[family+'_960'][:48],f'{family}:48 is not prefix of960')
            full=read(ART/f'{family}.json')
            require(full==conditions[family+'_960'],f'{family}: consolidated records differ')
        if selected:
            require(set(selected)==set(EXPECTED),'selection condition keys differ')
            for name,rows in conditions.items():require(selected.get(name)==selected_top(rows,3),f'{name}: top3 not selected solely by validation score')
    if protocol and selected and validations:
        expected={key(r['proposal']) for rows in selected.values() for r in rows}
        require(set(validations)==expected,'validation architecture set differs from all conditions top3')
        for k,rows in validations.items():
            require(len(rows)==3 and sorted(r['seed'] for r in rows)==[101,202,303],f'validation {k}: missing/duplicate fresh seeds')
            for r in rows:
                require(key(r['proposal'])==k,'validation record indexed by wrong architecture')
                check_row(r,'validation',budget=100000,layers=2,steps=protocol['proxy_steps'],seed=r['seed'],split='test',batch=16,seq=64)
    if protocol and selected and scale and scale_props:
        from engine import baselines
        expected={key(r['proposal']) for rows in selected.values() for r in rows[:2]}
        expected.update(key(baselines()[name]) for name in ('softmax_1h','softmax_4h'))
        require({key(p) for p in scale_props}==expected and len(scale_props)==len(expected),'scale candidate set differs from top2 plus softmax baselines')
        require(set(scale)=={'1000000','10000000'},'both scale sizes required')
        for budget,layers in ((1000000,4),(10000000,6)):
            rows=scale.get(str(budget),[])
            require({key(r['proposal']) for r in rows}==expected and len(rows)==len(expected),f'scale{budget}: missing/duplicate architecture')
            for r in rows:check_row(r,f'scale{budget}',budget=budget,layers=layers,steps=protocol['scale_steps'],seed=404,split='test',batch=16,seq=128)
    if protocol:
        audit_posthoc(protocol,conditions,completion)
        audit_supplemental(protocol,selected,scale,completion)
        audit_diagnostics(protocol,selected,scale,completion)
        audit_recursive_verification(selected,validations,completion)
    audit_proposers()
    if ledger:
        require(ledger['cap']==25,'ledger total cap changed')
        accounted=ledger['pilot_reserved']+sum(c.get('accounted_upper',c['cap']) for c in ledger['calls'])
        legacy=[c for c in ledger['calls'] if math.isclose(c['cap'],960*c.get('rate_per_sec',ledger['rate_per_sec']),abs_tol=1e-12,rel_tol=0)]
        legacy_scaledown_allowance=sum(2*c.get('rate_per_sec',ledger['rate_per_sec']) for c in legacy)
        CHECKS['legacy_960_second_caps']=len(legacy)
        require(accounted+legacy_scaledown_allowance<=25+1e-9,'accounted spend plus legacy scaledown allowance exceeds25 dollars')
        if legacy:
            WARNINGS.append(f'Included extra legacy scaledown allowance ${legacy_scaledown_allowance:.8f} for {len(legacy)} calls capped at960 rather than962 seconds; corrected total bound ${accounted+legacy_scaledown_allowance:.8f}.')
        for c in ledger['calls']:
            require(c['cap']>0 and c.get('accounted_upper',c['cap'])<=c['cap']+1e-9,f'{c["label"]}: invalid spending reservation')
            if 'rate_per_sec' in c and 'timeout' in c:
                require(math.isclose(c['cap'],(c['timeout']+62)*c['rate_per_sec'],abs_tol=1e-12,rel_tol=0),f'{c["label"]}: cap does not match per-call timeout and rate')
                if c.get('gpu_requested')=='A100':
                    require(c['timeout']==300 and c['rate_per_sec']==.00062696,f'{c["label"]}: A100 rate or timeout differs from fallback protocol')
        repaired=[c for c in ledger['calls'] if c.get('status')=='canceled_for_repair']
        for c in repaired:
            require('accounted_upper' in c and math.isclose(c['accounted_upper'],c['cap'],abs_tol=1e-12,rel_tol=0),f'{c["label"]}: repair cancellation must retain full-cap accounting')
        if repaired:
            WARNINGS.append(f'{len(repaired)} historical cloud calls were canceled for repair; each remains charged at its full reserved cap in the ledger.')
            receipt=read(ART/'repair_note.json')
            if receipt is not None:
                WARNINGS.append('Repair receipt exists at artifacts/repair_note.json; review it for interruption reason, source changes, and resume provenance.')
        canceled_capacity=[c for c in ledger['calls'] if c.get('status')=='canceled_for_capacity']
        for c in canceled_capacity:
            require('accounted_upper' in c and math.isclose(c['accounted_upper'],c['cap'],abs_tol=1e-12,rel_tol=0),f'{c["label"]}: capacity cancellation must retain full-cap accounting')
        if canceled_capacity:
            receipt=read(ART/'capacity_fallback.json')
            require(receipt is not None,'capacity cancellations require fallback receipt')
            if receipt is not None:
                require(receipt.get('new_gpu')=='A100' and receipt.get('paired_seed404_rerun') is True,'fallback receipt lacks A100 matched404 commitment')
                require(receipt.get('new_rate_per_sec')==.00062696 and receipt.get('timeout')==300,'fallback receipt rate/timeout inconsistent')
            WARNINGS.append(f'{len(canceled_capacity)} L40S calls were canceled after provider capacity blockage and retain full-cap accounting; A100 fallback receipt is artifacts/capacity_fallback.json.')
        blocked_calls=[c for c in ledger['calls'] if c.get('status')=='blocked_workspace_disabled']
        if blocked_calls:
            require(bool(BLOCKER),'blocked workspace calls lack final blocker receipt')
            require(len(blocked_calls)==2,'blocked workspace call count differs from final receipt')
            for c in blocked_calls:
                require('accounted_upper' in c and math.isclose(c['accounted_upper'],c['cap'],abs_tol=1e-12,rel_tol=0),f'{c["label"]}: disabled-workspace call must retain full-cap accounting')
                require('disabled' in c.get('error',''),f'{c["label"]}: disabled-workspace error receipt missing')
        if completion:
            require(all(c.get('status') in ('completed','canceled_for_repair','canceled_for_capacity','blocked_workspace_disabled') for c in ledger['calls']),'completion while a cloud call is running, unfinished, or has an unsettled error')
    if completion:require(completion.get('status')=='complete','completion status is not complete')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'engine.py',ROOT/'harness.py',ROOT/'cloud.py',ROOT/'run_experiment.py',ROOT/'data/input.txt'] if p.exists()}
    status='FAIL' if ERRORS else ('INCOMPLETE' if MISSING else ('PASS_PRIMARY_OPTIONAL_BLOCKED' if BLOCKER else 'PASS'))
    output={'status':status,'checks':dict(CHECKS),'errors':ERRORS,'missing':MISSING,'warnings':WARNINGS,'optional_missing_architecture_keys':{k:v for k,v in OPTIONAL_MISSING.items() if v},'current_source_sha256':hashes,'limitations':['Checks recorded fields and source logic, not actual optimizer update traces.','Ledger is a conservative reservation estimate, not provider billing.','JSON events establish no observed tools; they do not independently authenticate model routing.','Current source hashes are not a historical cloud image attestation.']}
    (ART/'independent_audit.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))
    return 1 if ERRORS or (MISSING and not args.allow_incomplete) else 0
if __name__=='__main__':raise SystemExit(main())
