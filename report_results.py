"""Render measured experiment artifacts into REPORT.md; no model execution.

Missing artifacts produce an explicitly partial report. Ranking is always lower
normalized cross entropy is better; final-test results never redefine selection.
"""
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
ART = ROOT / 'artifacts'
ORDER = ['astra_zero','astra_recursive','rl_48','rl_960','random_48','random_960','hand']
LABEL = {'astra_zero':'Astra zero-shot','astra_recursive':'Astra recursive',
         'rl_48':'RL 48','rl_960':'RL 960','random_48':'Random 48',
         'random_960':'Random 960','hand':'Hand baselines'}
TASKS = ['lm','recall','copy','count']


def read(path, default=None):
    p=Path(path)
    return json.loads(p.read_text()) if p.exists() else default


def canon(program):
    needed={len(program)}
    for i in range(len(program),0,-1):
        if i in needed:
            _,a,b=program[i-1];needed.add(a)
            if b>=0:needed.add(b)
    mapping={0:0};out=[]
    for i,(op,a,b) in enumerate(program,1):
        if i in needed:
            out.append([op,mapping[a],mapping[b] if b>=0 else -1]);mapping[i]=len(out)
    return out


def key(p):
    return json.dumps([canon(p['program']),p.get('heads',1)])


def esc(value):
    return str(value).replace('|','/').replace('\n',' ')


def fmt(x, digits=4):
    if x is None or not isinstance(x,(int,float)) or not math.isfinite(x):return '—'
    return f'{x:.{digits}f}'


def stats(rows, accessor):
    vals=[]
    for r in rows:
        if r.get('status')!='ok':continue
        value=accessor(r)
        if isinstance(value,(int,float)) and math.isfinite(value):vals.append(value)
    if not vals:return None,None,0
    return statistics.mean(vals),statistics.stdev(vals) if len(vals)>1 else None,len(vals)


def mean_sd(rows, accessor, digits=4, percent=False):
    mean,sd,n=stats(rows,accessor)
    if mean is None:return '—'
    factor=100 if percent else 1
    return f'{fmt(mean*factor,digits)} ± {fmt(sd*factor,digits)}'+('%' if percent else '')


def ranks(values):
    result=[0.]*len(values)
    order=sorted(range(len(values)),key=lambda i:values[i]);start=0
    while start<len(order):
        end=start+1
        while end<len(order) and values[order[end]]==values[order[start]]:end+=1
        rank=(start+1+end)/2
        for j in order[start:end]:result[j]=rank
        start=end
    return result


def spearman(xs,ys):
    if len(xs)<2:return None
    a,b=ranks(xs),ranks(ys);ma,mb=statistics.mean(a),statistics.mean(b)
    denom=math.sqrt(sum((v-ma)**2 for v in a)*sum((v-mb)**2 for v in b))
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/denom if denom else None


def conditions_available():
    full=read(ART/'conditions.json')
    if full is not None:return full
    out={}
    for name in ['astra_zero','astra_recursive','baselines']:
        rows=read(ART/f'{name}.json')
        if rows is not None:out['hand' if name=='baselines' else name]=rows
    for name in ['rl','random']:
        rows=read(ART/f'{name}.json')
        if rows:
            out[name+'_48']=rows[:48]
            out[name+'_960']=rows
    return out


def validations_available():
    full=read(ART/'validation.json')
    if full is not None:return full
    out={}
    for p in sorted(ART.glob('validation_seed*.json')):
        if p.stem.rsplit('_',1)[-1].isdigit():continue
        for r in read(p,[]):out.setdefault(key(r['proposal']),[]).append(r)
    return out


def metric_cells(rows):
    return [mean_sd(rows,lambda r:r.get('metrics',{}).get('lm_loss'))]+[
        mean_sd(rows,lambda r,t=t:r.get('metrics',{}).get(t+'_loss'))+' / '+
        mean_sd(rows,lambda r,t=t:r.get('metrics',{}).get(t+'_accuracy'),2,True)
        for t in TASKS[1:]]


def posthoc_section(controls, selected, scale):
    lines=['## Posthoc conventional softmax controls','',
      'The primary hand softmax baselines contain Q/K/V projections but omit a learned attention output projection. These additional controls add that output projection (Q/K/V/O) with one or four heads, using the same parameter cap, data, optimizer and training recipe. They were added after the primary search and are outside its E=48/960 budgets. Primary rankings and frozen selections are unchanged.','']
    if not controls:
        return lines+['Posthoc control artifacts are not yet available.','']
    lines += [f"Control status: {'complete' if controls.get('complete') else 'PARTIAL'}. [Raw controls and reuse receipts](artifacts/posthoc_controls.json); [control runner](add_controls.py).",'']
    reused=controls.get('reused',[])
    if reused:
        lines += ['Reused exactly matching primary results: '+', '.join(esc(r.get('name','unnamed'))+' ('+esc(r.get('stage','unknown'))+')' for r in reused)+'. Reuse does not count as another training run.','']
    lines += ['| Stage | Control | Successful seeds | Composite | LM loss | Recall loss | Copy loss | Count loss | Parameters / width |',
      '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in controls.get('proxy',[]):
        m=r.get('metrics',{})
        cells=['Proxy validation, seed 0',esc(r['proposal'].get('name','unnamed')),'1' if r.get('status')=='ok' else '0',fmt(r.get('score'))]
        cells += [fmt(m.get(t+'_loss')) for t in TASKS]
        cells += [f"{r['params']:,} / {r['width']}"]
        lines.append('| '+' | '.join(cells)+' |')
    grouped={}
    for rs in controls.get('fresh',{}).values():
        for r in rs:grouped.setdefault(key(r['proposal']),[]).append(r)
    for rs in grouped.values():
        r=rs[0];n=stats(rs,lambda r:r['score'])[2]
        cells=['Fresh test, mean ± sample SD',esc(r['proposal'].get('name','unnamed')),str(n),mean_sd(rs,lambda r:r['score'])]
        cells += [mean_sd(rs,lambda r,t=t:r.get('metrics',{}).get(t+'_loss')) for t in TASKS]
        cells += [f"{r['params']:,} / {r['width']}"]
        lines.append('| '+' | '.join(cells)+' |')
    lines += ['', 'Proxy control measurements use seed 0; fresh-control summaries use the same three weight seeds as primary retraining. Single-seed rows have no seed standard deviation. All component losses are in nats.','']
    for budget,rs in sorted(controls.get('scale',{}).items(),key=lambda x:int(x[0])):
        prim={key(r['proposal']):r for r in scale.get(budget,[]) if r.get('status')=='ok'}
        winners=[]
        for c in ['astra_zero','astra_recursive']:
            frozen=selected.get(c,[])
            if frozen and key(frozen[0]['proposal']) in prim:
                winners.append((c,prim[key(frozen[0]['proposal'])]))
        lines += [f"### Q/K/V/O controls at {int(budget):,} parameter cap",'',
          '| Model | Composite | LM loss | Recall loss | Copy loss | Count loss | Actual params / width | Input tokens | Seconds |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for label,r in [(r['proposal'].get('name','unnamed'),r) for r in rs]+[(LABEL[c]+' frozen #1',r) for c,r in winners]:
            m=r.get('metrics',{});cells=[esc(label),fmt(r.get('score'))]+[fmt(m.get(t+'_loss')) for t in TASKS]
            cells += [f"{r['params']:,} / {r['width']}",f"{r.get('train_tokens',0):,}",fmt(r.get('seconds'),2)]
            lines.append('| '+' | '.join(cells)+' |')
        lines += ['', '| Frozen Astra winner | Q/K/V/O comparator | Composite difference | LM loss difference | Recall loss difference | Copy loss difference | Count loss difference |',
          '|---|---|---|---|---|---|---|']
        def difference(a,b):
            if a is None or b is None:return '—'
            delta=a-b
            return f"{abs(delta):.4f} {'Astra lower' if delta<0 else 'Astra higher' if delta>0 else 'equal'}"
        for c,w in winners:
            for control in rs:
                if control.get('status')!='ok':continue
                cells=[LABEL[c]+' #1',esc(control['proposal'].get('name','unnamed')),difference(w.get('score'),control.get('score'))]
                cells += [difference(w.get('metrics',{}).get(t+'_loss'),control.get('metrics',{}).get(t+'_loss')) for t in TASKS]
                lines.append('| '+' | '.join(cells)+' |')
        lines += ['', 'Each Astra comparator is its original proxy-selected #1, not whichever of its top two performed better at scale. These single-seed scale controls are posthoc diagnostics, not independent search conditions or a new selection step.','']
    return lines


def supplemental_section(supplemental, selected, validation, scale):
    thirds=[(c,rows[2]) for c,rows in selected.items() if len(rows)>=3]
    lines=['## Posthoc scale checks of frozen third candidates','',
      'Fresh-seed instability motivated an additional scale check of every condition’s original third-ranked candidate. This includes all seven condition positions, rather than choosing only candidates with favorable new test scores. The original primary scale pool, correlations and plots remain unchanged. Supplemental runs use the same 1M/10M caps, training recipes and seed 404 as primary scale runs.','']
    if not supplemental:
        return lines+['The supplemental artifact is not yet available. These runs are not counted as completed.','']
    lines += [f"Supplemental status: {'complete' if supplemental.get('complete') else 'PARTIAL'}. There are {len(supplemental.get('candidates',[]))} syntax-canonical candidate programs in the supplemental request. Exact matches already present in primary scale results are reused. [Supplemental scale results](artifacts/supplemental_scale.json).",'',
      '| Parameter cap | Condition, frozen rank #3 | Program | Status | Composite | LM loss | Recall loss | Copy loss | Count loss | Actual params / width |',
      '|---:|---|---|---|---:|---:|---:|---:|---:|---:|']
    for budget in ['1000000','10000000']:
        lookup={key(r['proposal']):r for r in supplemental.get('scale',{}).get(budget,[])}
        for c,s in thirds:
            p=s['proposal'];r=lookup.get(key(p));m=r.get('metrics',{}) if r else {}
            cells=[f'{int(budget):,}',LABEL.get(c,c)+' #3',esc(p.get('name','unnamed')),esc(r.get('status','unknown') if r else 'pending'),fmt(r.get('score') if r else None)]
            cells += [fmt(m.get(t+'_loss')) for t in TASKS]
            cells += [f"{r['params']:,} / {r['width']}" if r else '—']
            lines.append('| '+' | '.join(cells)+' |')
    lines += ['', 'All four component losses are in nats. Duplicate condition membership can reference the same measured run; the artifact preserves which candidate was executed or reused.','',
      '### Exploratory reranking by fresh-seed means','',
      'The following descriptive top two per condition are chosen from its original frozen three using the mean of three successful fresh-seed runs. Those runs were scored on final-test data. Consequently this reranking uses final-test information and is exploratory; the scale results below are not a new independent confirmation. They combine existing primary and supplemental scale measurements without retraining or changing either record.','',
      '| Condition | Exploratory rank | Original frozen rank | Program | Fresh-test composite, mean ± sample SD | 1M scale composite | 10M scale composite |',
      '|---|---:|---:|---|---:|---:|---:|']
    lookups={}
    for budget in ['1000000','10000000']:
        combined=scale.get(budget,[])+supplemental.get('scale',{}).get(budget,[])
        lookups[budget]={key(r['proposal']):r for r in combined if r.get('status')=='ok'}
    for c in ORDER:
        eligible=[]
        for original,s in enumerate(selected.get(c,[]),1):
            rs=validation.get(key(s['proposal']),[]);mean,sd,n=stats(rs,lambda r:r['score'])
            if n==3:eligible.append((mean,original,s,rs))
        for rank,(_,original,s,rs) in enumerate(sorted(eligible,key=lambda x:(x[0],x[1]))[:2],1):
            k=key(s['proposal'])
            cells=[LABEL[c],str(rank),str(original),esc(s['proposal'].get('name','unnamed')),mean_sd(rs,lambda r:r['score'])]
            cells += [fmt(lookups[b].get(k,{}).get('score')) for b in ['1000000','10000000']]
            lines.append('| '+' | '.join(cells)+' |')
    lines += ['', 'Neither the supplemental selection nor this reranking changes the headline comparison of original proxy-selected winners. A better score for a former third-ranked candidate exposes selection instability; it does not justify silently replacing the primary winner.','']
    return lines


def diagnostic_section(diagnostics, diagnostic_protocol):
    lines=['## Bounded posthoc 10M sensitivity panel','',
      'The large regressions of several attention candidates at 10M motivated this bounded diagnostic panel. Five predefined representatives were chosen: the original frozen #1 from Astra zero-shot, Astra recursive, RL 960 and Random 960, plus conventional four-head Q/K/V/O softmax. After L40S capacity admission failed, only the final diagnostics and replication moved to A100 GPUs, retaining FP32 and the model/data recipe. The protocol planned seeds 404, 505 and 606 at LR 0.001, plus seed 404 at LR 0.0003 for each representative: 20 A100 diagnostic runs, with no candidate-specific tuning. Actual completion is reported below.','',
      'The original L40S seed-404 results are retained as hardware references but are not pooled with A100 seeds. Available-seed summaries and any paired learning-rate comparison below use hardware-matched A100 seed-404 reruns. Primary L40S results remain unchanged. [Capacity fallback receipt](artifacts/capacity_fallback.json).','',
      'These diagnostics are posthoc and leave all primary selection, scale results and correlations unchanged. Seed changes affect both initialization and synthetic/training sampling. Three representative-panel seeds do not turn the original single-seed scale ranking into a fully replicated architecture search.','']
    if not diagnostics:
        return lines+['Diagnostic measurements are not yet available; the panel is not counted as completed. [Predeclared diagnostic protocol](artifacts/diagnostic_protocol.json).','']
    lines += [f"Diagnostic status: {'complete' if diagnostics.get('complete') else diagnostics.get('status','PARTIAL').upper()}. [Measured panel](artifacts/scale_diagnostics.json), [protocol and source-hash receipt](artifacts/diagnostic_protocol.json), [runner](diagnose_scale.py).",'',
      '### Original learning rate, available-seed summary','',
      '| Representative | Program | Successful seeds / 3 | Composite, mean ± sample SD | LM loss | Recall loss | Copy loss | Count loss |',
      '|---|---|---:|---:|---:|---:|---:|---:|']
    candidates=diagnostics.get('candidates',[])
    labels=diagnostic_protocol.get('representatives',[])
    original=diagnostics.get('hardware_matched_seed404',[])
    l40s_reference=diagnostics.get('original_seed404',[])
    groups=[]
    for index,p in enumerate(candidates):
        k=key(p);label=labels[index] if index<len(labels) else p.get('name','unnamed')
        # At most one result per seed even if two representatives share syntax.
        rs=[]
        for pool in [original]+[diagnostics.get('extra_seeds',{}).get(str(s),[]) for s in [505,606]]:
            row=next((r for r in pool if key(r['proposal'])==k),None)
            if row is not None:rs.append(row)
        groups.append((label,p,rs))
        n=stats(rs,lambda r:r['score'])[2]
        cells=[esc(label),esc(p.get('name','unnamed')),str(n),mean_sd(rs,lambda r:r['score'])]
        cells += [mean_sd(rs,lambda r,t=t:r.get('metrics',{}).get(t+'_loss')) for t in TASKS]
        lines.append('| '+' | '.join(cells)+' |')
    lines += ['', 'Every loss column reports mean ± sample standard deviation across successful A100 seeds at LR 0.001. A failed run is not silently treated as a successful seed; inspect the raw status and successful-seed count.','',
      '| Representative | Original L40S seed-404 composite | Matched A100 seed-404 composite |',
      '|---|---:|---:|']
    for label,p,rs in groups:
        k=key(p);old=next((r for r in l40s_reference if key(r['proposal'])==k),None)
        matched=next((r for r in original if key(r['proposal'])==k),None)
        lines.append('| '+' | '.join([esc(label),fmt(old.get('score') if old else None),fmt(matched.get('score') if matched else None)])+' |')
    lines += ['',
      '### Paired seed-404 learning-rate sensitivity','',
      '| Representative | Learning rate | Status | Composite | LM loss | Recall loss | Copy loss | Count loss | Composite change from original LR |',
      '|---|---:|---|---:|---:|---:|---:|---:|---|']
    for label,p,rs in groups:
        k=key(p);old=next((r for r in original if key(r['proposal'])==k),None)
        low=next((r for r in diagnostics.get('lower_lr_seed404',[]) if key(r['proposal'])==k),None)
        for lr,r in [(diagnostic_protocol.get('original_lr',.001),old),(diagnostic_protocol.get('lower_lr',.0003),low)]:
            m=r.get('metrics',{}) if r else {}
            missing_status='not run (blocked)' if diagnostics.get('status')=='blocked' else 'pending'
            cells=[esc(label),str(lr),esc(r.get('status','unknown') if r else missing_status),fmt(r.get('score') if r else None)]
            cells += [fmt(m.get(t+'_loss')) for t in TASKS]
            change='—'
            if r is old and old is not None:change='reference'
            elif r and old and r.get('status')=='ok' and old.get('status')=='ok':
                delta=r['score']-old['score']
                change=f"{abs(delta):.4f} {'lower (better)' if delta<0 else 'higher (worse)' if delta>0 else 'equal'}"
            cells += [change]
            lines.append('| '+' | '.join(cells)+' |')
    if not diagnostics.get('lower_lr_seed404'):
        lines += ['', '**No lower-learning-rate run completed. No learning-rate effect or optimized-recipe conclusion is available.**','']
    lines += ['', 'The planned paired A100 comparison fixes GPU class, seed, architecture, parameter cap and training duration while changing one common learning rate. Any measured diagnostic would not replace the primary L40S LR-0.001 result or establish a generally optimized learning rate.','',
      'The harness gained an optional learning-rate argument for this diagnostic only. Its default preserves the primary recipe. [Primary harness copy](artifacts/harness_primary.py) and [extended harness](harness.py) remain available; the receipt records:', '',
      '| Source | SHA-256 |','|---|---|',
      f"| Primary harness | `{diagnostic_protocol.get('primary_harness_sha256','not recorded')}` |",
      f"| Extended harness | `{diagnostic_protocol.get('extended_harness_sha256','not recorded')}` |",'']
    return lines


def recursive_verification_section(verification, diagnostics, diagnostic_protocol):
    lines=['## Posthoc replication of the fresh-proxy-selected recursive candidate','',
      'This separate analysis chooses the lowest three-seed fresh-proxy mean among the original frozen recursive top three. It does not replace the original proxy-selected #1 in the primary conclusions. Selection uses final-test-scored fresh-proxy results, so it is posthoc and test-informed. After the hardware fallback, the protocol planned three A100 replications at LR 0.001 using seeds 404, 505 and 606. The earlier L40S seed-404 result is preserved as a reference and excluded from any A100 mean.','']
    if not verification:
        return lines+['No replication artifact is available.','']
    p=verification.get('proposal',{})
    candidate_rows=([verification['hardware_matched_seed404']] if verification.get('hardware_matched_seed404') else [])+[
        verification['extra_seeds'][str(seed)] for seed in [505,606] if str(seed) in verification.get('extra_seeds',{})]
    n=stats(candidate_rows,lambda r:r['score'])[2]
    if n==0:
        lines += [f"Candidate: **{esc(p.get('name','unnamed'))}**. Status: **{verification.get('status','not completed').upper()}**, 0/3 A100 seeds completed. {esc(verification.get('blocker','No completed replication results'))}. [Replication receipt](artifacts/recursive_scale_verification.json).",'']
        reference=verification.get('seed404')
        if reference:
            m=reference.get('metrics',{})
            lines += ['| Preserved exploratory measurement | Composite | LM loss / accuracy | Recall loss / accuracy | Copy loss / accuracy | Count loss / accuracy |',
              '|---|---:|---|---|---|---|']
            cells=['L40S, seed 404, 10M cap',fmt(reference.get('score'))]
            cells += [fmt(m.get(t+'_loss'))+' / '+fmt(100*m[t+'_accuracy'],2)+'%' if t+'_accuracy' in m else '—' for t in TASKS]
            lines.append('| '+' | '.join(cells)+' |')
        return lines+['', 'The single L40S result is measured and remains exploratory. No A100 replication or robust three-seed 10M result for this candidate is claimed; comparison of its three-seed scale mean against the diagnostic representatives is unavailable.','']
    lines += [f"Candidate: **{esc(p.get('name','unnamed'))}**. Replication status: {'complete' if verification.get('complete') else 'PARTIAL'}; {n}/3 successful seeds. [Replication artifact](artifacts/recursive_scale_verification.json), [selection and execution code](verify_recursive_scale.py).",'',
      'All rows below use A100 GPUs, FP32, 10M cap, six layers, 2,400 steps, batch 16, sequence 128, LR 0.001 and seeds 404/505/606. Each task cell reports loss in nats / accuracy, both as mean ± sample standard deviation. This is training-seed confirmation under the fixed benchmark, not an independent held-out dataset: the same final-test examples are reused, and L40S seed 404 was already observed before these replications.','',
      '| Representative | Successful seeds / 3 | Composite | LM loss / accuracy | Recall loss / accuracy | Copy loss / accuracy | Count loss / accuracy | Candidate mean composite compared with row |',
      '|---|---:|---:|---|---|---|---|---|']
    comparisons=[('Fresh-proxy-selected recursive candidate',candidate_rows)]
    labels=diagnostic_protocol.get('representatives',[])
    for index,proposal in enumerate(diagnostics.get('candidates',[])):
        k=key(proposal);rs=[]
        for pool in [diagnostics.get('hardware_matched_seed404',[])]+[diagnostics.get('extra_seeds',{}).get(str(seed),[]) for seed in [505,606]]:
            row=next((r for r in pool if key(r['proposal'])==k),None)
            if row is not None:rs.append(row)
        comparisons.append((labels[index] if index<len(labels) else proposal.get('name','unnamed'),rs))
    candidate_mean=stats(candidate_rows,lambda r:r['score'])[0]
    for index,(label,rs) in enumerate(comparisons):
        mean,_,count=stats(rs,lambda r:r['score'])
        cells=[esc(label),str(count),mean_sd(rs,lambda r:r['score'])]
        for task in TASKS:
            cells.append(mean_sd(rs,lambda r,t=task:r.get('metrics',{}).get(t+'_loss'))+' / '+
                         mean_sd(rs,lambda r,t=task:r.get('metrics',{}).get(t+'_accuracy'),2,True))
        difference='reference' if index==0 else '—'
        if index and candidate_mean is not None and mean is not None:
            delta=candidate_mean-mean
            difference=f"{abs(delta):.4f} {'candidate lower (better)' if delta<0 else 'candidate higher (worse)' if delta>0 else 'equal'}"
        cells += [difference]
        lines.append('| '+' | '.join(cells)+' |')
    lines += ['', 'The comparison covers the predefined five diagnostic representatives at the original learning rate, not every searched architecture and not each representative’s most favorable learning-rate run. A successful replication supports stability of this selected candidate under these three training seeds; it does not retroactively establish a reliable recursion benefit for the original frozen #1 comparison or an unbiased new architecture-selection result.','']
    if verification.get('seed404'):
        lines += [f"Preserved L40S seed-404 reference composite: {fmt(verification['seed404'].get('score'))}. Hardware-matched A100 seed-404 composite: {fmt(verification.get('hardware_matched_seed404',{}).get('score'))}. These are separate measurements, not interchangeable seed replicates.",'']
    return lines


def write_report():
    conditions=conditions_available();selected=read(ART/'selected.json',{})
    validation=validations_available();scale=read(ART/'scale.json',{})
    spend=read(ART/'spend.json',{});protocol=read(ART/'protocol.json',{})
    completion=read(ART/'completion.json');failure=read(ART/'failure.json')
    repair=read(ART/'repair_note.json');interruption=read(ART/'repair_interruption.json')
    provenance=read(ART/'provenance.json',{})
    controls=read(ART/'posthoc_controls.json',{})
    supplemental=read(ART/'supplemental_scale.json',{})
    diagnostics=read(ART/'scale_diagnostics.json',{})
    diagnostic_protocol=read(ART/'diagnostic_protocol.json',{})
    recursive_verification=read(ART/'recursive_scale_verification.json',{})
    capacity_fallback=read(ART/'capacity_fallback.json',{})
    final_blocker=read(ART/'final_blocker.json',{})
    shutdown=read(ART/'shutdown_receipt.json',{})
    attribution=read(ART/'attribution_audit.json',{})
    completed=bool(completion and completion.get('status')=='complete')
    proxy={}
    for rows in conditions.values():
        for r in rows:
            if r.get('status')=='ok':proxy.setdefault(key(r['proposal']),r)
    fresh={}
    for c,rows in selected.items():
        if rows:
            m,sd,n=stats(validation.get(key(rows[0]['proposal']),[]),lambda r:r['score'])
            if m is not None:fresh[c]=(m,n,sd)
    correlations={}
    for budget,rows in scale.items():
        matched=[(proxy[key(r['proposal'])]['score'],r['score']) for r in rows
                 if r.get('status')=='ok' and key(r['proposal']) in proxy]
        correlations[budget]=(spearman([a for a,b in matched],[b for a,b in matched]),len(matched))
    conclusions=[]
    if all(c in fresh and fresh[c][1]==3 for c in ['astra_zero','astra_recursive','rl_48','random_48']):
        for c in ['astra_zero','astra_recursive']:
            beat=[LABEL[b] for b in ['rl_48','random_48'] if fresh[c][0]<fresh[b][0]]
            text='both matched-budget RL and random' if len(beat)==2 else ' and '.join(beat) if beat else 'neither matched-budget RL nor random'
            conclusions.append(f"{LABEL[c]} beat {text} on the frozen winner's mean fresh-seed test composite.")
        if all(c in fresh and fresh[c][1]==3 for c in ['rl_960','random_960']) and all(fresh[a][0]<fresh[b][0] for a in ['astra_zero','astra_recursive'] for b in ['rl_960','random_960']):
            conclusions.append('Both 48-evaluation Astra conditions also beat the 960-evaluation RL/random winners on this mean proxy test score.')
        delta=fresh['astra_recursive'][0]-fresh['astra_zero'][0]
        conclusions.append(f"Recursion's selected winner had {abs(delta):.4f} {'lower (better)' if delta<0 else 'higher (worse)' if delta>0 else 'equal'} test composite than zero-shot.")
        spreads=[fresh[c][2] for c in ['astra_zero','astra_recursive']]
        if all(sd is not None for sd in spreads) and abs(delta)<min(spreads):
            conclusions.append('This mean difference is smaller than either seed standard deviation; a reliable recursion benefit is not established.')
    else:conclusions.append('Whether Astra beat RL/random per evaluation and whether recursion helped remain unresolved: the required fresh-seed comparison is incomplete.')
    if correlations:
        known=all(rho is not None for rho,n in correlations.values())
        exact=known and all(abs(rho-1)<1e-10 for rho,n in correlations.values())
        rank_statement=('The exact pooled rank order survived at every measured scale.' if exact else 'The exact pooled rank order did not survive every measured scale.') if known else 'Rank-transfer evidence is incomplete or contains degenerate rankings.'
        conclusions.append(rank_statement+' Proxy-to-scale Spearman correlations were '+', '.join(f"{fmt(rho,3)} at {int(b):,} parameter cap (n={n})" for b,(rho,n) in sorted(correlations.items(),key=lambda x:int(x[0])))+'.')
    else:conclusions.append('Scale-transfer rankings have not been measured in the available final artifacts.')
    rec_portfolio=[]
    for rank,row in enumerate(selected.get('astra_recursive',[]),1):
        mean,sd,n=stats(validation.get(key(row['proposal']),[]),lambda r:r['score'])
        if n==3:rec_portfolio.append((mean,sd,rank,row))
    if rec_portfolio:
        mean,sd,rank,row=min(rec_portfolio,key=lambda item:item[0])
        reference=next((r for r in scale.get('10000000',[])+supplemental.get('scale',{}).get('10000000',[]) if key(r['proposal'])==key(row['proposal']) and r.get('status')=='ok'),None)
        if rank!=1:
            note=f"Exploratory reranking found a useful recursive portfolio candidate: original #{rank}, {row['proposal'].get('name','unnamed')}, scored {mean:.4f} ± {sd:.4f} across fresh proxy seeds"
            if reference:note+=f" and {reference['score']:.4f} in one L40S 10M run"
            conclusions.append(note+'. This test-informed selection is not a robust replicated 10M result.')
    status=('Requested primary experiment complete; optional final diagnostics blocked by Modal workspace disabled' if completed and final_blocker else 'completed experiment' if completed else 'PARTIAL / NOT COMPLETE')
    lines=[' '.join(conclusions),'',f"**Status: {status}.** Report generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}. "
           'All performance numbers below come from saved runs; cost figures are explicitly estimates or accounting bounds, not invoices.','']
    if final_blocker:
        lines += [f"All BRIEF-required primary stages, conventional Q/K/V/O controls and all-third supplemental scale checks completed. The optional final A100 panel returned {final_blocker.get('diagnostic_completed_a100_runs',0)}/{final_blocker.get('diagnostic_planned_a100_runs',20)} planned results before `Modal ConflictError: workspace is disabled`. The cause of the workspace disable is not established.",'',
          'Unfinished optional work: '+ '; '.join(final_blocker.get('missing',[]))+'. No lower-LR conclusion or replicated 10M claim for the extra recursive candidate is available.','',
          'No task-owned paid executor remains active and no automatic retry is scheduled. [Final blocker receipt](artifacts/final_blocker.json).','']
    if shutdown.get('all_task_owned_apps_stopped'):
        lines += [f"Shutdown verification: all {len(shutdown.get('owned_apps',[]))} task-owned Modal apps are stopped with zero tasks. [Shutdown receipt](artifacts/shutdown_receipt.json), [provider app inventory](artifacts/app_inventory_final.json).",'']
    if (ART/'results.png').exists():
        lines += ['![Measured search, fresh-seed validation, and scale transfer](artifacts/results.png)', '', 'Figure: the proxy test point averages three seeds; each larger-size point uses one seed. Training length, context and layer count increase at scale. All curves use the frozen primary winners; the standard softmax control is posthoc.', '']
    if failure:lines += ['Recorded execution failure: `'+esc(failure.get('error','unknown'))+'`. See [failure receipt](artifacts/failure.json).','']
    if not completed:lines += ['No successful completion receipt is available. Missing stages are not counted as completed.','']
    if controls and not controls.get('complete'):lines += ['The primary completion receipt does not complete the additional posthoc controls; that control stage remains partial.','']
    if supplemental and not supplemental.get('complete'):lines += ['The supplemental third-candidate scale stage remains partial despite the primary completion receipt.','']
    if diagnostics and not diagnostics.get('complete'):lines += ['The posthoc 10M sensitivity panel remains partial despite the primary completion receipt.','']
    if recursive_verification and not recursive_verification.get('complete'):lines += ['The posthoc recursive-candidate scale replication remains partial despite the primary completion receipt.','']
    lines += ['## Fixed protocol','',
      f"Requested search budget: E={protocol.get('E',48)} candidate-training slots per matched condition; extended RL/random={protocol.get('extended_E',960)} slots each. Recursive Astra uses {protocol.get('recursive_rounds',4)} rounds of {protocol.get('per_round',12)} proposals. RL/random low-budget results are the first 48 slots of their longer runs, not independent search repeats.",'',
      'Lower composite is better: `(LM cross-entropy / ln(256) + recall cross-entropy / ln(16) + copy cross-entropy / ln(16) + count cross-entropy / ln(16)) / 4`. Losses are in nats. Synthetic normalization uses the 16 valid answer classes although the common output layer predicts 256 tokens. All four raw task losses remain available in JSON; accuracies are computed on labeled positions only.','',
      'TinyShakespeare bytes are split contiguously 80% training, 10% architecture-selection validation, 10% final test; windows never cross split boundaries. Synthetic tasks are 24 distinct key/value pairs with eight queries, eight marked items selectively copied from 32 items, and prefix binary counting modulo 16. Training, selection, and final scoring use different RNG streams. During primary search, validation data choose architectures and feed recursive prompts; final-test data do neither. The explicitly marked posthoc analyses later use fresh-seed final-test scores. Fixed evaluation examples are shared across candidates and fresh weight seeds.','',
      f"Proxy recipe: {protocol.get('proxy_budget',100000):,} parameter cap, {protocol.get('proxy_layers',2)} untied residual layers, {protocol.get('proxy_steps',120)} AdamW steps, batch {protocol.get('batch',16)}, sequence {protocol.get('seq',64)}, seed {protocol.get('seed',0)}. Tasks alternate round-robin. Each candidate uses the same recipe; no candidate-specific hyperparameter search. Fresh seeds: {protocol.get('validation_seeds',[101,202,303])}, unchanged proxy training budget, final-test scoring. Scale recipe: {protocol.get('scale_steps',600)} steps, batch {protocol.get('scale_batch',16)}, sequence {protocol.get('scale_seq',128)}, one seed (404), final-test scoring; requested caps {protocol.get('scale_budgets',[1000000,10000000])} with layers {protocol.get('scale_layers',[4,6])}.",'',
      'Model optimization uses AdamW, learning rate 0.003 at the proxy and 0.001 at scale, weight decay 0.01 and gradient-norm clipping at 1.0. The GRU controller has hidden size 64, batches of 24 candidates, Adam learning rate 0.003, leave-one-out advantages, entropy weight 0.001 and gradient clipping at 5.0; its reward is negative composite loss capped at 3. Thus the 48-evaluation RL prefix has two policy updates and the 960-evaluation run has 40. No controller hyperparameter sweep or search-run replication was performed.','',
      'The DSL has up to 12 typed elementary instructions, one or four heads, causal pairwise masks after every pairwise operation, and a shared embedding/position, pre-normalized residual block and 2× ReLU feed-forward scaffold. Dead instructions are removed before counting parameters. Width is the largest multiple of four under the cap, so actual counts vary. The fixed 0.9 decay is an elementary scalar scan; it is not a hidden Mamba block. The pairwise implementation materializes score matrices and makes no linear-runtime claim.','',
      'Selection takes each condition’s three distinct canonical programs with lowest validation composite. Fresh tests preserve that order. Scale takes the frozen first two plus both softmax baselines. Identical canonical programs can share retraining across conditions; search slots are actually retrained, including duplicates. Numerical failures receive a score penalty and are ineligible for selection; fatal infrastructure errors stop execution.','']
    data=ROOT/'data/input.txt'
    if data.exists():
        raw=data.read_bytes();lines += [f"Corpus bytes: {len(raw):,}; SHA-256 `{hashlib.sha256(raw).hexdigest()}`. [Corpus source](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt).",'']
    lines += ['## Search results','',
      '| Condition | Slots returned / planned | Successful | Syntax-canonical unique | Duplicate slots | Best validation composite | Best program |',
      '|---|---:|---:|---:|---:|---:|---|']
    for c in ORDER:
        rows=conditions.get(c,[])
        if not rows:continue
        planned=6 if c=='hand' else 960 if c.endswith('960') else 48
        unique=len({key(r['proposal']) for r in rows});ok=[r for r in rows if r.get('status')=='ok']
        best=min(ok,key=lambda r:r['score']) if ok else None
        lines.append(f"| {LABEL[c]} | {len(rows)} / {planned} | {len(ok)} | {unique} | {len(rows)-unique} | {fmt(best['score']) if best else '—'} | {esc(best['proposal'].get('name','unnamed')) if best else '—'} |")
    lines += ['', 'Syntax-canonical equality removes dead code and renumbers registers; it does not prove algebraic or functional equivalence. Head count remains part of the key even for programs without pairwise operations, so equivalent token-only computations with different head metadata can be counted as distinct.','',
      '| Condition | Actual parameter range | Width range | Successful training input tokens | Candidate execution seconds |',
      '|---|---:|---:|---:|---:|']
    for c in ORDER:
        rows=conditions.get(c,[])
        if not rows:continue
        counts=[r['params'] for r in rows if 'params' in r];widths=[r['width'] for r in rows if 'width' in r]
        tokens=sum(r.get('train_tokens',0) for r in rows if r.get('status')=='ok')
        seconds=sum(r.get('seconds',0) for r in rows)
        lines.append('| '+' | '.join([LABEL[c],f'{min(counts):,}–{max(counts):,}' if counts else '—',f'{min(widths)}–{max(widths)}' if widths else '—',f'{tokens:,}',fmt(seconds,2)])+' |')
    lines += ['', 'Input-token counts include padding and unlabeled synthetic positions. Failed candidates are excluded from completed-token totals, but their recorded execution time is included. Low-budget RL/random rows overlap their extended prefixes and must not be added to them as independent work.','',
      '| Condition | Best after 12 | 24 | 48 | 96 | 192 | 480 | 960 |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in ORDER:
        if c=='hand' or c not in conditions:continue
        rows=conditions[c];cells=[]
        for n in [12,24,48,96,192,480,960]:
            vals=[r['score'] for r in rows[:n] if r.get('status')=='ok']
            cells.append(fmt(min(vals)) if len(rows)>=n and vals else '—')
        lines.append('| '+LABEL[c]+' | '+' | '.join(cells)+' |')
    rec=conditions.get('astra_recursive',[])
    if rec:
        lines += ['', '| Recursive round | Best in this round | Best so far |', '|---:|---:|---:|']
        for i in range(4):
            batch=rec[i*12:(i+1)*12]
            if batch:
                vals=[r['score'] for r in batch if r['status']=='ok']
                sofar=[r['score'] for r in rec[:(i+1)*12] if r['status']=='ok']
                lines.append(f'| {i+1} | {fmt(min(vals)) if vals else "—"} | {fmt(min(sofar)) if sofar else "—"} |')
    lines += ['', 'These are best-so-far validation curves, which cannot worsen by construction. A recursive best-so-far improvement alone does not establish that feedback caused the improvement.','',
      '## Fresh-seed validation of every selected top three','',
      'Mean ± sample standard deviation across successful fresh seeds; `n` is shown so incomplete retraining cannot look like a three-seed result. Selection rank is fixed before test scoring. Synthetic cells show cross-entropy / accuracy.','',
      '| Condition / selection rank | Program | n | Composite | LM loss | Recall CE / accuracy | Copy CE / accuracy | Count CE / accuracy | Parameters / width |',
      '|---|---|---:|---:|---:|---|---|---|---:|']
    for c in ORDER:
        for idx,s in enumerate(selected.get(c,[]),1):
            rs=validation.get(key(s['proposal']),[]);n=stats(rs,lambda r:r['score'])[2]
            cells=[f'{LABEL[c]} #{idx}',esc(s['proposal'].get('name','unnamed')),str(n),mean_sd(rs,lambda r:r['score'])]+metric_cells(rs)+[f"{s['params']:,} / {s['width']}"]
            lines.append('| '+' | '.join(cells)+' |')
    lines += ['', 'Three seeds measure training variability for these frozen architectures. There is only one search trace per method, so they do not estimate search-run uncertainty or prove statistical superiority.','',
      '## Hand baselines at the proxy recipe','',
      'The primary one-head and four-head softmax hand baselines are Q/K/V-only attention: they have no learned attention output projection. Conventional Q/K/V/O controls are reported separately below and do not alter the primary search.','',
      '| Baseline | Composite | LM loss | Recall loss / accuracy | Copy loss / accuracy | Count loss / accuracy | Parameters / width | Seconds |',
      '|---|---:|---:|---|---|---|---:|---:|']
    for r in conditions.get('hand',[]):
        m=r.get('metrics',{});cells=[esc(r['proposal'].get('name','unnamed')),fmt(r['score']),fmt(m.get('lm_loss'))]
        cells += [fmt(m.get(t+'_loss'))+' / '+fmt(100*m[t+'_accuracy'],2)+'%' if t+'_accuracy' in m else '—' for t in TASKS[1:]]
        cells += [f"{r['params']:,} / {r['width']}",fmt(r.get('seconds'),2)]
        lines.append('| '+' | '.join(cells)+' |')
    lines += ['', '## Scale transfer','',
      'These are longer runs of larger networks under the stated budget, not fully trained production language models. Sequence length and layer count also increase, so this checks transfer of the complete recipe. A single scale seed does not measure scale-training variance.','']
    for budget,rows in sorted(scale.items(),key=lambda x:int(x[0])):
        ok=sorted([r for r in rows if r.get('status')=='ok'],key=lambda r:r['score']);lookup={key(r['proposal']):r for r in rows}
        rho,n=correlations[budget]
        lines += [f"### Parameter cap {int(budget):,}",'',f"Pooled syntax-canonical candidate Spearman correlation between proxy validation and scale test composite: {fmt(rho,4)}, n={n}. This correlation covers the selected pool, not all searched programs.",'',
          '| Scale rank | Program | Frozen condition membership | Composite | Proxy composite | LM loss | Recall / copy / count accuracy | Actual params / width | Training tokens | Seconds |',
          '|---:|---|---|---:|---:|---:|---|---:|---:|---:|']
        for idx,r in enumerate(ok,1):
            k=key(r['proposal']);members=[LABEL[c]+f' #{j}' for c,ss in selected.items() for j,s in enumerate(ss[:2],1) if key(s['proposal'])==k]
            p=proxy.get(k,{});m=r.get('metrics',{})
            acc=' / '.join(fmt(100*m[t+'_accuracy'],2)+'%' if t+'_accuracy' in m else '—' for t in TASKS[1:])
            lines.append('| '+' | '.join([str(idx),esc(r['proposal'].get('name','unnamed')),esc(', '.join(members) or 'additional softmax baseline'),fmt(r['score']),fmt(p.get('score')),fmt(m.get('lm_loss')),acc,f"{r['params']:,} / {r['width']}",f"{r.get('train_tokens',0):,}",fmt(r.get('seconds'),2)])+' |')
        soft={r['proposal'].get('name'):r for r in rows if r['proposal'].get('name') in ['softmax_1h','softmax_4h'] and r.get('status')=='ok'}
        lines += ['', '| Condition | Best of frozen top two | Composite | Difference from softmax 1h | Difference from softmax 4h |','|---|---|---:|---:|---:|']
        for c in ORDER:
            eligible=[lookup[key(s['proposal'])] for s in selected.get(c,[])[:2] if key(s['proposal']) in lookup and lookup[key(s['proposal'])].get('status')=='ok']
            if not eligible:continue
            best=min(eligible,key=lambda r:r['score'])
            differences=[]
            for b in ['softmax_1h','softmax_4h']:
                d=best['score']-soft[b]['score'] if b in soft else None
                differences.append('—' if d is None else f"{abs(d):.4f} {'lower (better)' if d<0 else 'higher (worse)' if d>0 else 'equal'}")
            lines.append('| '+' | '.join([LABEL[c],esc(best['proposal'].get('name','unnamed')),fmt(best['score'])]+differences)+' |')
        lines += ['', 'The best-of-two scale summary uses scale test results descriptively; it is not an additional independently validated selection. Individual frozen candidates are reported above.','']
    if not scale:lines += ['No scale result file is available.','']
    lines += posthoc_section(controls,selected,scale)
    lines += supplemental_section(supplemental,selected,validation,scale)
    if diagnostic_protocol or diagnostics:lines += diagnostic_section(diagnostics,diagnostic_protocol)
    if recursive_verification:lines += recursive_verification_section(recursive_verification,diagnostics,diagnostic_protocol)
    lines += ['## Proposer audit and design attribution','',
      '| Call | Event count | Recorded tool executions | Input tokens | Output tokens |','|---|---:|---:|---:|---:|']
    audits=list(sorted((ROOT/'proposals').glob('*.audit.json')))
    for path in audits:
        a=read(path,{});usage=[u for u in a.get('usage',[]) if isinstance(u,dict)]
        lines.append(f"| {path.stem.replace('.audit','')} | {a.get('events','—')} | {a.get('tool_event_count','—')} | {sum(u.get('input_tokens',0) for u in usage):,} | {sum(u.get('output_tokens',0) for u in usage):,} |")
    if not audits:lines += ['| No audit artifacts | — | — | — | — |']
    lines += ['', 'The requested model is `gpt-6-astra`, invoked through `codex exec -m gpt-6-astra -s read-only --json` with an isolated working directory and no-tools instructions. Read-only mode itself does not prohibit execution; the event audit is the evidence. A tool-event count of zero means no recorded tool invocation in those saved streams. Proposer token counts are reported separately from Modal GPU costs.','',
      '| Selected Astra program | Proposer’s nearest published design | Interpretation |','|---|---|---|']
    seen=set()
    for c in ['astra_zero','astra_recursive']:
        for s in selected.get(c,[]):
            p=s['proposal'];k=key(p)
            if k in seen:continue
            seen.add(k);nearest=p.get('nearest_design','Not supplied')
            unknown=any(word in nearest.lower() for word in ['unknown','none','novel','no exact'])
            interp='Attribution unresolved; absence of a named match is not evidence of novelty.' if unknown else 'Proposer-identified known design or variant; not a discovery claim.'
            lines.append('| '+esc(p.get('name','unnamed'))+' | '+esc(nearest)+' | '+interp+' |')
    lines += ['', 'All Astra proposals retain nearest-design text and rationale in [proposals](proposals/). These are model-supplied attributions, not an exhaustive novelty search. Softmax/multi-head attention is Transformer-family; positive-feature linear attention is known; squared scores are polynomial attention related to BASED’s feature-map mechanism but omit its complete architecture and Taylor terms. Fixed-decay input/output gating is a simple gated recurrence, not an implementation of Mamba or GLA. See [sources and interpretation boundaries](SOURCES.md).','',
      '[Independent attribution audit](artifacts/attribution_audit.json) inspects the six selected Astra programs against primary literature. The shifted-key winner instantiates the known induction-head mechanism. Contextual-key variants use a full-matrix two-tap temporal key encoder, related to generalized smeared keys and convolutional attention; they are not full Primer reproductions. Known mechanisms and local recombinations do not establish architectural discovery.','']
    decomposition=next((c for c in attribution.get('component_comparisons',[]) if c.get('comparison')=='recursive winner versus zero-shot winner'),None)
    if decomposition:
        parts=decomposition['parts'];net=decomposition['net_composite_reduction']
        lines += ['### What improved in the proxy composite','',
          f"For seed 0 proxy validation only, the recursive winner reduced composite loss by {net:.6f} relative to the zero-shot winner. Selective copying contributes {parts['copy']['percent_of_net_composite_reduction']:.2f}% of the net reduction; counting contributes {parts['count']['percent_of_net_composite_reduction']:.2f}%. LM loss changes from {parts['lm']['old_loss']:.5f} to {parts['lm']['new_loss']:.5f} nats, slightly worse, and recall loss also slightly worsens. Both winners reach 100% proxy recall accuracy. The composite is unsaturated, but that recall component saturates.",'',
          '| Component | Old loss | New loss | Contribution to composite reduction | Share of net reduction |',
          '|---|---:|---:|---:|---:|']
        for task in TASKS:
            p=parts[task]
            lines.append(f"| {task} | {p['old_loss']:.6f} | {p['new_loss']:.6f} | {p['composite_reduction_contribution']:.6f} | {p['percent_of_net_composite_reduction']:.2f}% |")
        lines += ['', 'Positive contributions reduce the composite; negative contributions offset the gains. This is arithmetic decomposition of saved measurements, not a causal operation ablation. The two architectures also have different matched-budget widths. It does not establish an LM-quality improvement or predict the fresh-seed and scale results.','']
    lines += ['## Compute and budget','',
      'Primary search, fresh-seed validation, primary scale, Q/K/V/O controls and supplemental third-candidate scale runs use NVIDIA L40S GPUs through Modal. Only the final diagnostic and recursive-replication panels use A100 after a provider-capacity fallback. Both configurations cap each app at four containers, with two physical CPU cores and 8 GiB host memory per container. CPU-only correctness checks do not count as trained-model results. Published rates and wall time produce estimates; actual provider billing receipts are not available in these artifacts.','',
      'Pilot history: the initial L4 app built its image but admitted no GPU container and was manually stopped. Two L40S timing/learning pilots used 120 and 1,200 steps. Pilot results are excluded from architecture selection. The full $1.25 pilot reserve conservatively covers all three attempts, image building and startup contingency; it is not actual spend.','']
    calls=spend.get('calls',[]);rate=spend.get('rate_per_sec',protocol.get('rate'))
    def call_rate(call):return call.get('rate_per_sec',rate or 0.)
    pilot=spend.get('pilot_reserved',0.)
    accounted=pilot+sum(c.get('accounted_upper',c.get('cap',0)) for c in calls)
    legacy_scaledown=sum(2*call_rate(c) for c in calls if call_rate(c) and abs(c.get('cap',0)-960*call_rate(c))<1e-8)
    total_upper=accounted+legacy_scaledown
    work_seconds=sum(c.get('measured_training_seconds',0) for c in calls)
    runtime_cost_estimate=sum(c.get('measured_training_seconds',0)*call_rate(c) for c in calls)
    launched_caps=pilot+sum(c.get('cap',0) for c in calls)
    lines += [f"Task cap: ${spend.get('cap',protocol.get('total_cap',25)):.2f}. Pilot reserve: ${pilot:.4f}. Ledger accounted upper including unresolved reservations: ${accounted:.4f}. Additional two-second scaledown allowance for legacy calls: ${legacy_scaledown:.4f}. Combined conservative accounting upper: **${total_upper:.4f}**. Sum of all historical launch caps: ${launched_caps:.4f} (not simultaneous reserved exposure). Recorded candidate execution time: {work_seconds:,.2f} seconds. Runtime-rate compute subtotal estimate, weighted by each call's GPU rate: ${runtime_cost_estimate:.4f}." if rate else 'Spend ledger or rate is not yet available.','',
      'L40S call caps use 900 seconds execution, 60 seconds startup and two seconds scaledown at $0.00058596/second including capped CPU/memory. A100 diagnostic/replication caps use 300 seconds execution plus the same 62-second allowance at $0.00062696/second, giving $0.22695952 per call. Initial L40S reservations used 960 seconds and omitted scaledown; the explicit legacy allowance above adds it back without rewriting those receipts. CPU and memory use explicit request/limit tuples, retries are disabled, and calls reserve budget before launch. Completed-call accounting uses remote wall time plus 62 seconds startup/cleanup allowance, bounded by the reservation; it is not a bill.','',
      'Each new ledger entry stores its own rate, GPU request and timeout. Older entries without those fields use the historical L40S rate; the top-level ledger rate is not applied to A100 calls.','',
      'The runtime-rate subtotal includes only recorded candidate execution durations. It excludes pilots, image building, startup/idle time and interrupted work without returned timing. Those omissions are covered by reserves and accounted bounds, not silently treated as free.','',
      '| Call | GPU / execution timeout | Candidates | Status | Planned estimate | Launch cap | Accounted upper / reservation | Cumulative accounted |','|---|---|---:|---|---:|---:|---:|---:|']
    cumulative=pilot
    for call in calls:
        upper=call.get('accounted_upper',call.get('cap',0));cumulative+=upper
        estimate=call.get('estimate')
        hardware=f"{call.get('gpu_requested','L40S')} / {call.get('timeout',900)}s"
        lines.append('| '+' | '.join([esc(call.get('label','unnamed')),hardware,str(call.get('count','—')),esc(call.get('status','unknown')),'not recorded' if estimate is None else '$'+fmt(estimate,4),'$'+fmt(call.get('cap'),4),'$'+fmt(upper,4),'$'+fmt(cumulative,4)])+' |')
    lines += ['', 'Full configuration, run statuses, timestamps and accounting: [spend.json](artifacts/spend.json). Completion receipt records the coordinator’s successful exit from the Modal app context; it is not independently a provider billing receipt or an app-inventory audit.','',
      '[Final cost summary](artifacts/final_cost_summary.json) separately records the conservative accounting upper and measured-runtime subtotal estimate; neither is a provider invoice. The independent [shutdown receipt](artifacts/shutdown_receipt.json) records final app states.','',
      '## Execution repair and provenance','']
    workspace_blocked=[c for c in calls if c.get('status')=='blocked_workspace_disabled']
    if workspace_blocked:
        lines += [f"The final workspace-disable interruption left {len(workspace_blocked)} in-flight calls marked `blocked_workspace_disabled`, each charged its full reserved cap (total ${sum(c.get('cap',0) for c in workspace_blocked):.4f}). Their missing measurements are not scored as architecture failures and are not counted as completed. No retry remains active.",'']
    if capacity_fallback:
        capacity_calls=[c for c in calls if c.get('status')=='canceled_for_capacity']
        lines += [f"A later L40S diagnostic app waited more than five minutes without an observed admitted container and was stopped. The ledger records {len(capacity_calls)} calls as `canceled_for_capacity`, charged their full reserved caps (${sum(c.get('cap',0) for c in capacity_calls):.4f}). This is provider admission failure, not an architecture failure or measured GPU run. Only the final diagnostic and replication panels switched to A100, with FP32/model/data recipes unchanged and seed-404 baselines rerun on A100 for hardware-matched comparisons. The primary L40S experiment is unchanged.",'',
          '[Capacity fallback receipt](artifacts/capacity_fallback.json), [provider-capacity log](artifacts/l40s_capacity.log), [A100 configuration](cloud_diag.py), [rate/timeout routing](fallback_runtime.py). Preserved L40S seed-404 references are shown separately and excluded from A100 seed means.','']
    if repair:
        canceled=[c for c in calls if c.get('status')=='canceled_for_repair']
        lines += [
          'Execution was deliberately stopped after the first 48 RL and 48 random results were saved. The repair added a finite-evaluation-metric guard and split scheduling across up to four GPUs. The model, data, training recipe and seeds were unchanged according to the repair receipt. Completed measured batches were retained; missing interrupted batches were rerun with the same recipe and seeds. No completed final result was dropped.','',
          f"The ledger records {len(canceled)} calls as `canceled_for_repair`, charged their full timeout caps (total ${sum(c.get('cap',0) for c in canceled):.4f}). Their reruns have separate ledger entries and are not hidden from accounting. The interruption receipt contains the cancellation traceback; it is not a failed architecture score.",'',
          '[Original provenance hashes](artifacts/provenance.json), [repair reason and replacement hashes](artifacts/repair_note.json), [interruption receipt](artifacts/repair_interruption.json). The old provenance snapshot remains historical; the following changed-file hashes identify the repaired implementation.','',
          '| File | Original SHA-256 | Repair SHA-256 |','|---|---|---|']
        for name,digest in repair.get('hashes',{}).items():
            lines.append(f"| {esc(name)} | `{provenance.get('hashes',{}).get(name,'not recorded')}` | `{digest}` |")
        lines += ['']
    elif interruption:
        lines += ['An interruption receipt exists but the repair note is missing; repair details cannot be verified from these artifacts.','']
    else:
        lines += ['No repair receipt is available in the current artifact set.','']
    lines += [
      '## Evidence and limits','',
      '- [Protocol](artifacts/protocol.json), [all conditions](artifacts/conditions.json), [frozen selection](artifacts/selected.json), [fresh seeds](artifacts/validation.json), [scale results](artifacts/scale.json), [completion receipt](artifacts/completion.json). Absent links indicate unfinished stages in a partial report.',
      '- [Engine](engine.py), [training/data harness](harness.py), [coordinator](run_experiment.py), [cloud configuration](cloud.py), [causality/type tests](test_engine.py), [target/split tests](test_protocol.py). Run `python test_engine.py` and `python test_protocol.py` for CPU correctness checks; no training is performed by those tests.',
      '- The original parent-directory implementation is preserved. This experiment extends its primitive DSL and GRU REINFORCE policy; it is not a comparison against all possible RL controllers or NAS techniques.',
      '- A short fixed training recipe rewards fast learning. Matched parameter caps do not match FLOPs, memory traffic, latency, or optimizer tuning. The common FFN scaffold may dominate small architectures.',
      '- One text corpus, short contexts, a synthetic suite, one search trace per method and one seed at scale limit generality. Positive transfer here would not establish general language-model or hardware superiority.',
      '- Literature motivation: [Takehi et al.](https://rikiyat.github.io/blog/weight-space-programming/), [Cmpnd dspy-wsp](https://www.cmpnd.ai/blog/weight-space-programming-dspy.html). Design references and current Modal rates are linked in [SOURCES.md](SOURCES.md).','']
    (ROOT/'REPORT.md').write_text('\n'.join(lines))
    return {'complete':completed,'conditions':list(conditions),'scale_sizes':list(scale),'readme':str(ROOT/'REPORT.md')}


if __name__=='__main__':
    print(json.dumps(write_report(),indent=2))
