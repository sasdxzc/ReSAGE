"""Package-local explicit parameters; no legacy workspace or artifact imports."""
from dataclasses import dataclass
from types import MappingProxyType
from pathlib import Path
import hashlib,json,math,re
from .base.config import from_parameters
ROOT=Path(__file__).resolve().parents[1]
DEFAULT_CONFIG=ROOT/'configs/F10_PARAMETERS.md'
@dataclass(frozen=True)
class F10Config:
    base:object
    parameters:object
    representation:object
    backbone:str
    def __post_init__(self):
        p=dict(self.parameters)
        for k,v in p.items():
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0:raise ValueError('Invalid F10 parameter '+k)
        for k in ('recent_capacity','phase_bins','state_bins','support_count','lead_segments','extension_low_bins','progress_stride'):
            if type(p[k]) is not int:raise ValueError('Integer parameter required: '+k)
        if p['state_bins']!=4 or p['lead_segments']!=3 or not 0<p['calibration_decay']<=1:raise ValueError('Invalid F10 architecture')
        if p['support_count']>p['recent_capacity']+p['phase_bins']*p['state_bins']:raise ValueError('Support exceeds capacity')
        if self.backbone!='iTransformer':raise ValueError('Unsupported backbone')
        rep=dict(self.representation)
        if set(rep)!={'direction_floor','state_clip'} or any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0 for v in rep.values()):raise ValueError('Invalid representation parameters')
        object.__setattr__(self,'parameters',MappingProxyType(p));object.__setattr__(self,'representation',MappingProxyType(rep))
    def __getattr__(self,name):
        for source in ('parameters','representation'):
            values=object.__getattribute__(self,source)
            if name in values:return values[name]
        return getattr(object.__getattribute__(self,'base'),name)
    @property
    def backbone_config(self):return self.base
    def to_dict(self):return dict(base=self.base.to_dict(),parameters=dict(self.parameters),representation=dict(self.representation),backbone=self.backbone)
    def fingerprint(self):return hashlib.sha256(json.dumps(self.to_dict(),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def workspace_path(path):
    p=Path(path);p=(ROOT/p if not p.is_absolute() else p).resolve()
    if not p.is_relative_to(ROOT):raise ValueError('Package output paths must remain in '+str(ROOT))
    return p
def load_config(path=None,horizon=48,backbone='iTransformer'):
    path=workspace_path(path or DEFAULT_CONFIG)
    blocks=re.findall(r'```json\s*\n(.*?)\n```',path.read_text(encoding='utf-8'),re.S)
    if len(blocks)!=1:raise ValueError('One JSON parameter block required')
    d=json.loads(blocks[0])
    if set(d)!={'schema','base','representation','parameters'} or d['schema']!='standalone-F10-parameters-v1':raise ValueError('Standalone F10 parameter schema mismatch')
    base=dict(d['base']);parameters=dict(d['parameters'])
    return F10Config(from_parameters(base,horizon),parameters,d['representation'],backbone)
