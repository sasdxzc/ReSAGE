"""Run one iTransformer experiment with full-horizon delayed feedback."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get('SOURCE_ROOT', ROOT)).resolve()
# The original bundle stored both the frozen package and its weights in F10/.
if (BASE / 'F10' / 'f10').is_dir():
    sys.path.insert(0, str(BASE / 'F10'))
    CHECKPOINTS = BASE / 'F10/outputs/iTransformer_5x3_20261116/iTransformer'
else:
    if BASE != ROOT:
        sys.path.insert(0, str(BASE))
    CHECKPOINTS = BASE / 'checkpoints/iTransformer'

from f10.data import native_args,set_seed
from f10.backbone import FrozenBackbone
from f10.training import load_artifact
from f10.config import load_config
from f10.integrity import state_sha256,tree_fingerprint,file_sha256,write_json
from data_provider.stream import load_series
from layers.prior import Prior
from models.resage import ReSAGE


def version():
    files = ('run.py', 'exp/online.py', 'data_provider/stream.py', 'models/resage.py',
             'layers/prior.py', 'layers/state.py', 'layers/evidence.py')
    return {name: file_sha256(ROOT / name) for name in files}


def read(path):
    return json.loads(path.read_text())

def run_stream(cfg,bb,p,rho,offset,series,seed,phase):
    x,marks,n=series
    rt=ReSAGE(cfg,bb,p,rho,offset,seed)
    h=cfg.pred_len
    metrics=torch.empty((n,2,2),dtype=torch.float64,device=x.device)
    selected=torch.empty((n,rt.c),dtype=torch.int8,device=x.device)
    graph=None
    start=time.perf_counter()
    # CUDA graph only removes Python launch overhead. Exactly one replay per forecast.
    # The state clock increments in the graph. No input window contains future rows.
    for i in range(n):
        if i>=96+h+3:
            if graph is None:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                    rt.step(x,marks)
            graph.replay()
        else:rt.step(x,marks,i>=h,i>=96+h,i>=96)
        updates=i+1-96-h
        if updates==1 or (updates>0 and updates%16==0):rt.state.solve()
        if (i+1)%rt.block==0 or i==n-1:
            first=i//rt.block*rt.block
            length=i+1-first
            # Score complete predictions off the update path. Source data never mutated.
            truth=x[96+first:96+i+h].unfold(0,h,1)
            err=rt.buf[:length].double()-truth[:,None].double()
            metrics[first:i+1,:,0]=err.square().mean((-1,-2))
            metrics[first:i+1,:,1]=err.abs().mean((-1,-2))
            selected[first:i+1]=rt.actions[:length]
            del truth,err
            if (i+1)%4096==0 or i==n-1:
                assert int(rt.time)==i+1
                print(phase,i+1,n,'sec',round(time.perf_counter()-start,1),flush=True)
    assert int(rt.time)==n and int(rt.releases)==n-h and int(rt.learned)==n-h-96
    assert int(rt.bank.state['clock'])==n-h-96+(int(seed['bank']['clock']) if seed else 0)
    assert int(rt.bank.state['origin'].max())==offset+n-1-h
    stats=metrics.cpu().numpy()
    actions=selected.cpu().numpy()
    assert np.array_equal(stats[:96,0],stats[:96,1]) and (actions[:96]==-1).all()
    assert (actions[96:]>=0).all() and (actions[96:]<=8).all() and np.isfinite(stats).all()
    weights=stats.mean(0)
    result=dict(windows=n,released=n-h,head_updates=n-h-96,backbone_only=96,
        first_origin=offset,last_origin=offset+n-1,last_feedback_origin=offset+n-h-1,
        action_counts=np.bincount(actions[96:].reshape(-1),minlength=9).tolist(),
        bb_mse=float(weights[0,0]),bb_mae=float(weights[0,1]),mse=float(weights[1,0]),mae=float(weights[1,1]),
        elapsed_seconds=time.perf_counter()-start)
    if phase=='suffix':rt.state.solve()
    trained=rt.seed(n) if phase.startswith('suffix') else None
    del graph,rt
    return result,trained,stats,actions

def run(stage,d,h,tag):
    torch.set_num_threads(1)
    set_seed(2026)
    cfg=native_args(d,BASE/'dataset',horizon=h)
    fc=load_config(horizon=h)
    path=CHECKPOINTS/d/f'L96_H{h}'
    bb=FrozenBackbone(cfg,path/'backbone/checkpoint.pt','cuda')
    prior,meta,_=load_artifact(path/'artifact.pt',fc,d,bb,'cuda')
    del _
    p=Prior(prior,fc)
    packed=state_sha256(p.rep.state_dict())
    series,tr,te,n=load_series(cfg,bb)
    root=ROOT/'outputs'/tag
    out=root/d/f'H{h}'
    out.mkdir(parents=True,exist_ok=True)
    rho=fc.calibration_decay
    stamp=version()
    info=dict(dataset=d,horizon=h,model='iTransformer',seed=2026,sources=stamp,data_sha256=bb.manifest['data_sha256'],
        backbone_sha256=bb.manifest['state_sha256'],prior_sha256=meta['state_sha256'],rho=rho)
    if stage=='val':
        boundary=meta['stages']['calibration_first_origin']
        assert meta['stages']['last_teacher_target_origin']+h<=boundary
        a,seed,_,_=run_stream(cfg,bb,p,rho,boundary,series(boundary+96,tr),None,'suffix')
        info['suffix']=a
        torch.save(seed,out/'seed.pt')
        info['seed_sha256']=file_sha256(out/'seed.pt')
        begin,end=tr,te
    else:
        assert stage=='test'
        seal=read(root/'freeze.json')
        assert seal['sources']==stamp and seal['cases'][f'{d}/H{h}']==file_sha256(out/'val.json')
        val=read(out/'val.json')
        assert all(val[k]==v for k,v in info.items())
        info['seed_sha256']=file_sha256(out/'seed.pt')
        assert info['seed_sha256']==val['seed_sha256']
        seed=torch.load(out/'seed.pt',map_location='cuda',weights_only=True)
        begin,end=te,n
    start=tree_fingerprint(seed)
    result,_,stats,actions=run_stream(cfg,bb,p,rho,begin-96,series(begin,end),seed,stage)
    assert stamp==version() and tree_fingerprint(seed)==start and state_sha256(prior.state_dict())==meta['state_sha256']
    assert state_sha256(p.rep.state_dict())==packed
    bb.verify()
    bb.close()
    file=out/(stage+'.npz')
    np.savez_compressed(file,metrics=stats,methods=['backbone','aligned'],columns=['MSE','MAE'],action=actions,
        forecast_rows=np.arange(begin,end-h+1))
    info.update(metrics=result,file_sha256=file_sha256(file),peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write_json(out/(stage+'.json'),info)
    print('OK',stage,d,h,result['mse'],result['mae'],info['peak_mib'],flush=True)
