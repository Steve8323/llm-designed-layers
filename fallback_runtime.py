import run_experiment as r
from cloud_diag import batch_eval
def configure():
    r.batch_eval=batch_eval
    r.RATE=.000583+2*.0000131+8*.00000222
    r.CALL_CAP=362*r.RATE
    r.GPU_NAME='A100'
    r.REMOTE_TIMEOUT=300
