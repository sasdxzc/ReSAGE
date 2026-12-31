"""Train-only F6 response basis and global teacher, with RAM-only sampled caches."""
import hashlib
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from .base.representation import F6Representation
from .base.runtime import F6Actor, F6Context
from .config import workspace_path
from .integrity import file_sha256, state_sha256, source_fingerprints, finite_tree, write_json


def update_data_digest(digest,sample,horizon):
    x,y,mark,future_mark=sample
    for value in (x,np.asarray(y)[-horizon:],mark,np.asarray(future_mark)[-horizon:]):
        a=np.ascontiguousarray(np.asarray(value,dtype=np.float32))
        digest.update(str(a.shape).encode());digest.update(a.tobytes())


def dataset_fingerprint(dataset,horizon):
    digest=hashlib.sha256()
    for index in range(len(dataset)):update_data_digest(digest,dataset[index],horizon)
    return digest.hexdigest()


def chronological_split(windows,horizon,config):
    boundary=int(windows*config.train_prefix_fraction)
    queries=list(range(config.teacher_pair_lag,boundary-horizon+1,config.training_stride))
    if not queries or windows-boundary<=horizon:
        raise ValueError('Training needs H-separated prefix pairs and more than H suffix windows; provide at least about 4H training windows')
    old=[q-config.teacher_pair_lag for q in queries]
    if min(old)<0 or max(queries)+horizon>boundary or any(i+horizon>q for i,q in zip(old,queries)):
        raise ValueError('Invalid complete-H chronological purge')
    return dict(teacher_queries=queries,pair_origins=old,feature_origins=sorted(set(queries+old)),
                last_teacher_target_origin=max(queries),calibration_first_origin=boundary,
                calibration_windows=windows-boundary,purge_rule='last_teacher_origin+H <= calibration_first_origin')


def _check_dataset(dataset,config):
    if getattr(dataset,'set_type',None)!=0:raise ValueError('Prefix fitting accepts train only')
    if int(dataset.pred_len)!=config.horizon or int(dataset.seq_len)!=config.seq_len:
        raise ValueError('Dataset L/H differs from adapter configuration')
    return int(dataset[0][0].shape[-1])


def check_backbone_identity(backbone,config,dataset_key,channels):
    expected=dict(model=config.backbone,dataset=dataset_key,seq_len=config.seq_len,horizon=config.horizon,channels=channels)
    for key,value in expected.items():
        if backbone.manifest.get(key)!=value:raise ValueError('Backbone identity differs from adapter: '+key)


def _mixed_mse(error,tau,config):
    scale2=tau.square();mix=config.model_unit_loss_mix
    return (error.square()*((1-mix)/scale2+mix/scale2.mean())[None,None]).mean()


def train_prefix(dataset,backbone,config,output,dataset_key,device=None):
    """Return the prefix payload; output=None keeps it in RAM without a duplicate checkpoint."""
    c=_check_dataset(dataset,config);h=config.horizon
    check_backbone_identity(backbone,config,dataset_key,c)
    if file_sha256(Path(dataset.root_path)/dataset.data_path)!=backbone.manifest['data_sha256']:raise ValueError('Training data differ from backbone training')
    device=torch.device(device or backbone.device);basecfg=config.base
    split=chronological_split(len(dataset),h,basecfg);origins=split['feature_origins'];mapping={o:i for i,o in enumerate(origins)}
    count=len(origins);last=split['last_teacher_target_origin'];sources=source_fingerprints();started=time.perf_counter()
    required=count*c*(h*basecfg.dictionary_dim+basecfg.feature_dim+1+h)*4
    if required>config.max_training_cache_gib*2**30:
        raise MemoryError('Sampled prefix cache requires %.3f GiB, exceeding max_training_cache_gib'%(required/2**30))
    output=workspace_path(output) if output is not None else None
    if output is not None and output.exists():raise FileExistsError(output)
    torch.manual_seed(config.seed)
    model=F6Representation(basecfg,c,dataset_key).to(device)
    actor=F6Actor(basecfg,c,basecfg.structure_count).to(device)
    cached=dict(dictionary=np.empty((count,c,h,basecfg.dictionary_dim),np.float32),
                phi=np.empty((count,c,basecfg.feature_dim),np.float32),scale=np.empty((count,c),np.float32),
                target=np.empty((count,h,c),np.float32))
    context=F6Context(basecfg,dataset_key,device);pending={}
    gram=torch.zeros(basecfg.dictionary_dim-1,basecfg.dictionary_dim-1,dtype=torch.float64,device=device)
    gram_count=0;energy=np.zeros(c,np.float64);energy_count=0;origin=0
    with torch.no_grad():
        loader=DataLoader(Subset(dataset,range(last+1)),batch_size=basecfg.backbone_cache_batch_size,shuffle=False,num_workers=0)
        for xx,yy,marks,_ in loader:
            bb,zz=backbone(xx.to(device,dtype=torch.float32),marks.to(device,dtype=torch.float32))
            if bb.shape!=(len(xx),h,c) or zz.shape!=(len(xx),c,8):raise ValueError('Invalid backbone prefix shapes')
            for row in range(len(xx)):
                if origin>=h:context.mature(origin-h,pending.pop(origin-h),origin)
                x=xx[row].to(device,dtype=torch.float32);b=bb[row];z=zz[row]
                values=context.prepare(origin,x,b)
                residual=yy[row,-h:].to(device,dtype=torch.float32)-b
                if not bool(torch.isfinite(residual).all()):raise FloatingPointError('Nonfinite prefix residual')
                pending[origin]=residual.detach().clone()
                r=residual.cpu().numpy();energy+=np.square(r,dtype=np.float64).sum(0);energy_count+=h
                if origin in mapping:
                    built=model.build(x[None],b[None],z[None],**{k:values[k] for k in ('history','history_mask','templates','template_valid','revision')})
                    i=mapping[origin]
                    for name in ('dictionary','phi','scale'):cached[name][i]=built[name][0].cpu().numpy()
                    cached['target'][i]=r
                    normalized=built['dictionary'][...,1:].double()/built['scale'].double()[...,None,None]
                    flat=normalized.reshape(-1,basecfg.dictionary_dim-1);gram+=flat.T@flat;gram_count+=len(flat)
                origin+=1
    model.set_reference_gram((gram/gram_count).float());model.normalize_dictionary_()
    tau_array=np.maximum(np.sqrt(energy/energy_count),basecfg.scale_floor).astype(np.float32)
    tau=torch.as_tensor(tau_array,device=device)
    optimizer=torch.optim.Adam(list(model.parameters())+list(actor.parameters()),lr=basecfg.training_lr)
    generator=torch.Generator().manual_seed(basecfg.seed);epochs=[];steps=0
    def batch(indices):return {k:torch.as_tensor(np.asarray(v[indices]),device=device) for k,v in cached.items()}
    for epoch in range(basecfg.teacher_epochs):
        order=torch.randperm(len(split['teacher_queries']),generator=generator).tolist();totals=[]
        for start in range(0,len(order),basecfg.training_batch_size):
            q=[split['teacher_queries'][i] for i in order[start:start+basecfg.training_batch_size]]
            new=batch([mapping[i] for i in q]);old=batch([mapping[i-basecfg.teacher_pair_lag] for i in q])
            prediction=actor(new['phi'],model.project_dictionary(new['dictionary']),new['scale'])['correction']
            previous=actor(old['phi'],model.project_dictionary(old['dictionary']),old['scale'])['correction']
            absolute=prediction-new['target'];delta=(prediction-previous)-(new['target']-old['target'])
            loss=basecfg.absolute_weight*_mixed_mse(absolute,tau,basecfg)+basecfg.delta_weight*_mixed_mse(delta,tau,basecfg)
            if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite prefix training loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(actor.parameters()),basecfg.training_grad_clip,error_if_nonfinite=True)
            optimizer.step();model.normalize_dictionary_();steps+=1
            totals.append((float(loss.detach()),float(absolute.detach().square().mean()),float(delta.detach().square().mean()),float(grad)))
        means=np.asarray(totals).mean(0);epochs.append(dict(epoch=epoch+1,loss=float(means[0]),absolute_mse=float(means[1]),delta_mse=float(means[2]),gradient_norm=float(means[3])))
    model.freeze_dictionary();backbone.verify()
    geometry={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    teacher={k:v.detach().cpu().clone() for k,v in actor.state_dict().items()}
    metadata=dict(schema='standalone-F10-prefix-v1',dataset=dataset_key,backbone=config.backbone,channels=c,horizon=h,seq_len=config.seq_len,
        windows=len(dataset),split='train',train_only=True,formal=True,
        test_execution=False,validation_state_used=False,supervision_protocol='strict_full_h_v1',no_tail_flush=True,
        config=config.to_dict(),config_sha256=config.fingerprint(),source_sha256=sources,
        backbone_sha256=backbone.manifest['state_sha256'],projection_metadata=backbone.projection_metadata,
        stages=split,teacher_steps=steps,teacher_epochs=epochs,training_data_sha256=dataset_fingerprint(dataset,h),
        teacher_residual_scale=tau_array.tolist(),teacher_residual_scale_sha256=hashlib.sha256(tau_array.tobytes()).hexdigest(),
        teacher_scale_last_origin=last,state_sha256=state_sha256(geometry),teacher_actor_sha256=state_sha256(teacher),
        reference_gram_observations=gram_count,cache_bytes=required,cache_storage='RAM only; no historical model artifacts',
        elapsed_seconds=time.perf_counter()-started)
    payload=dict(metadata=metadata,state_dict=geometry,teacher_actor=teacher)
    if not finite_tree(payload):raise FloatingPointError('Nonfinite prefix payload')
    if source_fingerprints()!=sources:raise RuntimeError('Implementation/config changed during prefix training')
    if output is not None:
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('xb') as handle:torch.save(payload,handle)
        write_json(output.with_suffix('.json'),dict(metadata,artifact_sha256=file_sha256(output)))
    return payload


def load_prefix(path,dataset,backbone,config,dataset_key):
    c=_check_dataset(dataset,config)
    check_backbone_identity(backbone,config,dataset_key,c)
    if file_sha256(Path(dataset.root_path)/dataset.data_path)!=backbone.manifest['data_sha256']:raise ValueError('Training data differ from backbone training')
    payload=torch.load(workspace_path(path),map_location='cpu',weights_only=True);m=payload['metadata']
    expected=dict(schema='standalone-F10-prefix-v1',dataset=dataset_key,backbone=config.backbone,channels=c,horizon=config.horizon,
        seq_len=config.seq_len,windows=len(dataset),train_only=True,test_execution=False,validation_state_used=False,
        config_sha256=config.fingerprint(),backbone_sha256=backbone.manifest['state_sha256'],projection_metadata=backbone.projection_metadata)
    for k,v in expected.items():
        if m.get(k)!=v:raise ValueError('Prefix identity mismatch: '+k)
    if m['config']!=config.to_dict() or m['source_sha256']!=source_fingerprints():raise ValueError('Prefix configuration/implementation changed')
    tau=np.asarray(m['teacher_residual_scale'],dtype=np.float32)
    if tau.shape!=(c,) or not np.isfinite(tau).all() or np.any(tau<=0) or hashlib.sha256(tau.tobytes()).hexdigest()!=m['teacher_residual_scale_sha256']:
        raise ValueError('Prefix residual scale checksum failed')
    if m['teacher_steps']<=0:raise ValueError('Prefix teacher was never trained')
    if m['training_data_sha256']!=dataset_fingerprint(dataset,config.horizon):raise ValueError('Prefix training data changed')
    if m['stages']!=chronological_split(len(dataset),config.horizon,config.base):raise ValueError('Prefix chronology changed')
    if state_sha256(payload['state_dict'])!=m['state_sha256'] or state_sha256(payload['teacher_actor'])!=m['teacher_actor_sha256'] or not finite_tree(payload):
        raise ValueError('Prefix tensor checksum/finite check failed')
    return payload
