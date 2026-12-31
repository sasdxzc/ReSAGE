"""iTransformer forecasting backbone and frozen single-forward features."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .integrity import file_sha256,state_sha256

MODELS=('iTransformer',)
ARCHITECTURE_FIELDS={
 'iTransformer':('d_model','n_heads','e_layers','d_ff','dropout','output_attention','use_norm','class_strategy','factor','activation','embed','freq'),
}
PROJECTION_SEED=2026
HIDDEN_DIM=8
ROOT=Path(__file__).resolve().parents[1]


def identity(native):
    return dict(model=native.model,dataset=native.dataset,seq_len=int(native.seq_len),horizon=int(native.pred_len),channels=int(native.enc_in))


def architecture_config(native):
    result={key:getattr(native,key) for key in ARCHITECTURE_FIELDS[native.model]}
    result.update(model=native.model,seq_len=int(native.seq_len),pred_len=int(native.pred_len),enc_in=int(native.enc_in))
    return result


def backbone_sources():
    paths=[ROOT/'f10'/name for name in ('backbone.py','backbone_training.py','integrity.py','data.py','paths.py')]
    paths.extend((ROOT/'f10/vendor').rglob('*.py'))
    paths.extend((ROOT/'configs'/name for name in ('BACKBONE_PARAMETERS.md','datasets.json')))
    return {str(p.relative_to(ROOT)):file_sha256(p) for p in sorted(paths)}


def build_model(native):
    if native.model not in MODELS or native.seq_len!=96 or native.pred_len not in (24,48,96) or native.enc_in<1:
        raise ValueError('Expected iTransformer, L96, H24/48/96 and positive channels')
    from .vendor.itransformer.model import Model
    return Model(native).float()


def forecast(model,native,x,marks=None):
    result=model(x,marks,None,None)
    result=result[0] if isinstance(result,tuple) else result
    if result.shape!=(len(x),native.pred_len,native.enc_in):raise ValueError('Backbone output shape disagrees with L/H/C identity')
    return result


forward_model=forecast


class FrozenBackbone:
    """One frozen iTransformer forward with fixed QR8 encoder features."""
    def __init__(self,native,checkpoint_path,device='cpu'):
        self.native=native;self.args=native;self.device=torch.device(device)
        from .paths import local_path
        self.checkpoint_path=local_path(checkpoint_path);self.manifest_path=self.checkpoint_path.parent/'metadata.json'
        self.manifest=json.loads(self.manifest_path.read_text())
        expected=identity(native);m=self.manifest
        if m.get('schema')!='F10-backbone-v1' or m.get('identity')!=expected or m.get('architecture_config')!=architecture_config(native):raise ValueError('Backbone checkpoint architecture/identity mismatch')
        if m.get('runtime_source_sha256',m.get('source_sha256'))!=backbone_sources():raise ValueError('Backbone source provenance changed')
        if file_sha256(self.checkpoint_path)!=m['checkpoint_sha256']:raise ValueError('Backbone checkpoint file checksum failed')
        state=torch.load(self.checkpoint_path,map_location='cpu',weights_only=True)
        if state_sha256(state)!=m['state_sha256']:raise ValueError('Backbone tensor checksum failed')
        self.model=build_model(native);self.model.load_state_dict(state,strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        self._versions={k:v._version for k,v in self.model.state_dict(keep_vars=True).items()}
        self._metadata_sha=file_sha256(self.manifest_path);self._captured={};self._hooks=[];self.forward_calls=0;self.closed=False
        width=int(native.d_model);rule='first C final encoder tokens; timestamp tokens excluded'
        self._hooks.append(self.model.encoder.register_forward_hook(self._capture('encoder')))
        if width<HIDDEN_DIM:raise ValueError('Fixed QR8 requires a feature source of dimension at least8')
        projection_path=self.checkpoint_path.parent/'projection.pt'
        if file_sha256(projection_path)!=m['projection_file_sha256']:raise ValueError('Projection checkpoint checksum failed')
        projection=torch.load(projection_path,map_location='cpu',weights_only=True)
        self.projection=projection.to(self.device);self._projection_sha=hashlib.sha256(projection.contiguous().numpy().tobytes()).hexdigest()
        self.projection_metadata=dict(method='seeded_data_independent_orthogonal',seed=PROJECTION_SEED,shape=list(projection.shape),sha256=self._projection_sha,fit_split=None,hidden_rule=rule,model=native.model)
        if m.get('projection_metadata')!=self.projection_metadata:raise ValueError('Backbone hidden projection provenance differs')

    def _capture(self,key):
        def hook(module,args,output):self._captured[key]=output
        return hook

    def _check(self):
        if self.closed:raise RuntimeError('Frozen backbone is closed')
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):raise RuntimeError('Backbone is no longer frozen/evaluation-only')
        if {k:v._version for k,v in self.model.state_dict(keep_vars=True).items()}!=self._versions:raise RuntimeError('Frozen backbone parameters/buffers changed')

    @torch.no_grad()
    def __call__(self,x,marks=None):
        self._check();self._captured={}
        x=torch.as_tensor(x,device=self.device,dtype=torch.float32)
        if x.ndim!=3 or x.shape[1:]!=(self.native.seq_len,self.native.enc_in):raise ValueError('Backbone input must be B,L,C with checkpoint identity')
        marks=None if marks is None else torch.as_tensor(marks,device=self.device,dtype=torch.float32)
        prediction=forecast(self.model,self.native,x,marks)
        hidden=self._captured['encoder'];hidden=hidden[0] if isinstance(hidden,tuple) else hidden;hidden=hidden[:,:self.native.enc_in]
        projected=hidden@self.projection
        if projected.shape!=(len(x),self.native.enc_in,HIDDEN_DIM) or not bool(torch.isfinite(prediction).all() and torch.isfinite(projected).all()):raise ValueError('Invalid backbone prediction/hidden features')
        self.forward_calls+=1;self._check()
        return prediction.detach(),projected.detach()

    def synchronize(self):
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)

    def verify(self):
        self._check()
        if state_sha256(self.model.state_dict())!=self.manifest['state_sha256']:raise RuntimeError('Frozen backbone weights changed')
        if file_sha256(self.checkpoint_path)!=self.manifest['checkpoint_sha256'] or file_sha256(self.manifest_path)!=self._metadata_sha:raise RuntimeError('Frozen backbone artifact files changed')
        if json.loads(self.manifest_path.read_text())!=self.manifest or backbone_sources()!=self.manifest.get('runtime_source_sha256',self.manifest['source_sha256']):raise RuntimeError('Frozen backbone provenance changed')
        actual=hashlib.sha256(self.projection.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        if actual!=self._projection_sha:raise RuntimeError('Frozen hidden projection changed')
        return True

    def close(self):
        for hook in self._hooks:hook.remove()
        self._hooks=[];self._captured={};self.closed=True


def projection_metadata(native):
    """The same deterministic feature contract used before saving a checkpoint."""
    width=int(native.d_model);rule='first C final encoder tokens; timestamp tokens excluded'
    if width<HIDDEN_DIM:raise ValueError('Fixed QR8 requires feature dimension at least8')
    generator=torch.Generator(device='cpu').manual_seed(PROJECTION_SEED)
    q=torch.linalg.qr(torch.randn(width,HIDDEN_DIM,generator=generator,dtype=torch.float32),mode='reduced').Q
    return dict(method='seeded_data_independent_orthogonal',seed=PROJECTION_SEED,shape=list(q.shape),sha256=hashlib.sha256(q.contiguous().numpy().tobytes()).hexdigest(),fit_split=None,hidden_rule=rule,model=native.model)
