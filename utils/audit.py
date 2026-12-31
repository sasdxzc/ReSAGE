"""Compare saved window records only. Never imported by the model."""
import sys,os,json,hashlib,csv
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
base=Path(os.environ.get('SOURCE_ROOT',root)).resolve()
ref=Path(os.environ.get('REFERENCE_DIR',base/'reference')).resolve()
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def report(stage,tag,freeze=False):
    assert stage in ('test','val') and (not freeze or stage=='val')
    dest=root/'outputs'/tag
    keys=[f'{d}/H{h}' for d in ('ETTh2','ETTm1','Weather','ECL','Traffic') for h in (24,48,96)]
    summary=[]
    files={}
    source=None
    old='validation' if stage=='val' else 'test'
    seal=read(dest/'freeze.json') if stage=='test' else None
    for key in keys:
        p=dest/key
        case=p/(stage+'.json')
        j=read(case)
        files[key]=digest(case)
        if source is None:source=j['sources']
        assert source==j['sources'] and all(digest(root/name)==s for name,s in source.items())
        assert j['seed_sha256']==digest(p/'seed.pt')
        assert j['model']=='iTransformer' and j['seed']==2026 and key==f"{j['dataset']}/H{j['horizon']}"
        assert j['backbone_sha256']==read(ref/key/'artifact.json')['backbone_sha256']
        if seal:
            assert seal['sources']==source and seal['cases'][key]==digest(p/'val.json')
            val=read(p/'val.json')
            for k in ('backbone_sha256','prior_sha256','data_sha256','rho','seed_sha256'):
                assert val[k]==j[k]
        m=j['metrics']
        rows=m['windows']
        h=j['horizon']
        assert m['head_updates']==rows-h-96 and m['released']==rows-h and m['backbone_only']==96
        new_npz=p/(stage+'.npz')
        assert digest(new_npz)==j['file_sha256']
        with np.load(new_npz,allow_pickle=False) as z:
            new=z['metrics']
            action=z['action']
            coord=z['forecast_rows']
        assert new.shape==(rows,2,2) and np.isfinite(new).all() and (action[:96]==-1).all()
        assert np.array_equal(new[:96,0],new[:96,1]) and (action[96:]>=0).all() and (action[96:]<=8).all()
        assert np.array_equal(np.bincount(action[96:].ravel(),minlength=9),m['action_counts'])
        assert np.allclose(new[:,1].mean(0),[m['mse'],m['mae']],rtol=1e-10,atol=1e-12)
        with np.load(ref/key/(old+'_records.npz'),allow_pickle=False) as z:
            assert np.array_equal(z['forecast_row'],coord)
            methods=list(z['methods'])
            v=z['window_metrics'][:,[methods.index('backbone'),methods.index('F12v4')]]
        # F12 v4 averaged on CPU, the candidate averages on GPU, both in double precision.
        np.testing.assert_allclose(new[:,0],v[:,0],rtol=1.e-8,atol=1.e-10)
        assert np.allclose(v[:,1].mean(0),[read(ref/key/(old+'_summary.json'))['methods']['F12v4'][k] for k in ('mse','mae')])
        r=dict(dataset=j['dataset'],H=h,windows=rows,releases=rows-h,head_updates=rows-h-96)
        for i,k in enumerate(('mse','mae')):
            b,a,t=new[:,0,i].mean(),v[:,1,i].mean(),new[:,1,i].mean()
            r.update({k+'_bb':b,k+'_v4':a,k+'_new':t,k+'_change_pct':100*(t/a-1),k+'_gain_vs_bb_pct':100*(1-t/b)})
        r['alternative_pct']=100*np.mean(action[96:]>0)
        summary.append(r)
    with (dest/(stage+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    means={k:float(np.mean([s[k] for s in summary])) for k in summary[0] if k.startswith(('mse','mae'))}
    for k in ('mse','mae'):
        means[k+'_mean_change_pct']=100*(means[k+'_new']/means[k+'_v4']-1)
    if stage=='test':
        means['meets_one_percent_limit']=all(means[k+'_mean_change_pct']<=1 for k in ('mse','mae'))
        for name in ('windows','releases','head_updates'):
            means[name]=sum(s[name] for s in summary)
    print(json.dumps(means,indent=2))
    (dest/(stage+'_mean.json')).write_text(json.dumps(means,indent=2))
    if freeze:
        with (dest/'freeze.json').open('x') as f:
            json.dump(dict(sources=source,cases=files,validation=means),f,indent=2)
if __name__=='__main__':report(sys.argv[1],sys.argv[2],'--freeze' in sys.argv)
