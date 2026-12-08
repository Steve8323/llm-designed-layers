import modal
from pathlib import Path
image=modal.Image.debian_slim(python_version='3.11').pip_install('torch==2.6.0','numpy').add_local_dir(Path(__file__).parent,remote_path='/root/experiment',ignore=['artifacts','proposals','*.log','__pycache__'])
app=modal.App('astra-arch-diagnostic-a100')
@app.function(image=image,gpu='A100',cpu=(2,2),memory=(8192,8192),timeout=300,startup_timeout=60,retries=0,max_containers=4,scaledown_window=2)
def batch_eval(proposals, config):
    import sys,time,torch
    sys.path.insert(0,'/root/experiment')
    from harness import evaluate
    torch.set_num_threads(2)
    out=[]
    for p in proposals:
        r=evaluate(p,**config);out.append(r)
        print({'name':p.get('name'), 'score':r['score'],'seconds':r['seconds'],'status':r['status']},flush=True)
        if r['status']!='ok' and ('out of memory' in (r['error'] or '').lower()): raise RuntimeError(r['error'])
    return out
