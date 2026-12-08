import json,time,modal,faulthandler
faulthandler.dump_traceback_later(90,repeat=True)
from cloud import app,batch_eval
from engine import baselines
if __name__=='__main__':
    start=time.time()
    with modal.enable_output(), app.run():
        r=batch_eval.remote([dict(v,name=k) for k,v in baselines().items()],{'steps':1200})
    json.dump({'results':r,'wall_seconds':time.time()-start},open('artifacts/pilot.json','w'),indent=2)
    print([(x['proposal']['name'],x['seconds'],x['score']) for x in r])
