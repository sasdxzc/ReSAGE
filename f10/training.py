"""Train-only prefix fitting and complete-H online calibration."""
import time
import torch
from .config import workspace_path
from .integrity import file_sha256,state_sha256,tree_fingerprint,source_fingerprints,finite_tree,write_json
from .prefix import train_prefix,load_prefix,chronological_split,check_backbone_identity
from .representation import ResponseRepresentation
from .runtime import F10Runtime

SCHEMA='standalone-F10-artifact-v1'


def train_adapter(dataset,backbone,config,output,dataset_key,device=None,parameter_source=None,prefix_path=None):
    if getattr(dataset,'set_type',None)!=0:raise ValueError('Adapter training accepts train only')
    output=workspace_path(output)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    device=torch.device(device or backbone.device);sources=source_fingerprints();started=time.perf_counter()
    prefix=(train_prefix(dataset,backbone,config,None,dataset_key,device) if prefix_path is None
            else load_prefix(prefix_path,dataset,backbone,config,dataset_key))
    meta=prefix['metadata'];split=meta['stages'];boundary=split['calibration_first_origin']
    model=ResponseRepresentation(config,meta['channels'],dataset_key).to(device).initialize_prefix(prefix).freeze()
    model.model_version=state_sha256(model.state_dict())
    runtime=F10Runtime(model,config,dataset_key,device,stream_offset=boundary)
    count=len(dataset)-boundary
    for origin in range(count):
        x,_,marks,_=dataset[boundary+origin]
        if origin>=config.horizon:
            runtime.release(origin-config.horizon,x[-config.horizon:],current_step=origin)
        base,hidden=backbone(x[None],marks[None]);runtime.issue(origin,x,base[0],hidden[0])
        if (origin+1)%config.progress_stride==0 or origin+1==count:
            write_json(output.parent/'training_progress.json',dict(issued=origin+1,total=count,updates=runtime.next_release))
    runtime.finish();seed=runtime.export_seed();backbone.verify()
    if state_sha256(model.state_dict())!=model.model_version or not finite_tree(seed):raise RuntimeError('Invalid frozen representation or seed')
    checkpoint=workspace_path(backbone.checkpoint_path)
    metadata=dict(schema=SCHEMA,dataset=dataset_key,backbone=config.backbone,channels=model.channels,horizon=config.horizon,seq_len=config.seq_len,
        windows=len(dataset),split='train',formal=True,train_only=True,supervision_protocol='strict_full_h_v1',no_tail_flush=True,
        config=config.to_dict(),config_sha256=config.fingerprint(),source_sha256=sources,
        backbone_checkpoint=str(checkpoint.relative_to(workspace_path('.'))),backbone_sha256=backbone.manifest['state_sha256'],
        backbone_checkpoint_sha256=file_sha256(checkpoint),projection_metadata=backbone.projection_metadata,
        training_data_sha256=meta['training_data_sha256'],stages=split,prefix_metadata=meta,
        state_sha256=model.model_version,bootstrap_sha256=tree_fingerprint(seed),training_updates=runtime.next_release,
        representation=model.metadata(),parameter_source=str(workspace_path(parameter_source).relative_to(workspace_path('.'))) if parameter_source else None)
    payload=dict(metadata=metadata,state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},bootstrap=seed)
    if not finite_tree(payload):raise FloatingPointError('Nonfinite adapter artifact')
    if sources!=source_fingerprints():raise RuntimeError('Implementation/config changed during training')
    with output.open('xb') as handle:torch.save(payload,handle)
    result=dict(status='complete',dataset=dataset_key,backbone=config.backbone,horizon=config.horizon,
        artifact=str(output.relative_to(workspace_path('.'))),artifact_sha256=file_sha256(output),
        elapsed_seconds=time.perf_counter()-started,training_windows=len(dataset),updates=runtime.next_release)
    write_json(output.with_suffix('.json'),result)
    return output,result


def load_artifact(path,config,dataset_key,backbone,device='cpu'):
    path=workspace_path(path);payload=torch.load(path,map_location='cpu',weights_only=True);m=payload['metadata']
    check_backbone_identity(backbone,config,dataset_key,m['channels'])
    expected=dict(schema=SCHEMA,dataset=dataset_key,backbone=config.backbone,horizon=config.horizon,seq_len=config.seq_len,
        split='train',train_only=True,supervision_protocol='strict_full_h_v1',no_tail_flush=True,
        backbone_sha256=backbone.manifest['state_sha256'],projection_metadata=backbone.projection_metadata)
    for key,value in expected.items():
        if m.get(key)!=value:raise ValueError('Adapter artifact identity mismatch: '+key)
    if m.get('runtime_config',m['config'])!=config.to_dict() or m.get('runtime_config_sha256',m['config_sha256'])!=config.fingerprint():
        raise ValueError('Artifact configuration changed')
    if m.get('runtime_source_sha256',m['source_sha256'])!=source_fingerprints():raise ValueError('Artifact implementation changed')
    if m['backbone_checkpoint_sha256']!=file_sha256(backbone.checkpoint_path):raise ValueError('Backbone checkpoint changed')
    if m['stages']!=chronological_split(m['windows'],config.horizon,config.base):raise ValueError('Artifact chronology invalid')
    if state_sha256(payload['state_dict'])!=m['state_sha256'] or tree_fingerprint(payload['bootstrap'])!=m['bootstrap_sha256'] or not finite_tree(payload):
        raise ValueError('Adapter checksum/finite check failed')
    seed=payload['bootstrap']
    if seed['last_mature_global_origin']!=m['windows']-config.horizon-1:raise ValueError('Invalid mature seed timestamp')
    model=ResponseRepresentation(config,m['channels'],dataset_key).to(device)
    model.load_state_dict(payload['state_dict'],strict=True);model.freeze();model.model_version=state_sha256(model.state_dict())
    if not bool(model.prefix_initialized):raise ValueError('Artifact lacks a trained prefix')
    return model,m,seed
