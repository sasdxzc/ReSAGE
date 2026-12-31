"""F6 parameters; the Markdown JSON block is the only default-value source."""
from dataclasses import asdict, dataclass, fields
from pathlib import Path
import hashlib,json,math,re
ROOT=Path(__file__).resolve().parents[2]

@dataclass(frozen=True)
class F6Config:
    horizon: int
    seq_len: int
    structure_count: int
    dictionary_dim: int
    feature_dim: int
    hidden_dim: int
    history_windows: int
    history_stride: int
    scale_floor: float
    numerical_epsilon: float
    feature_clip: float
    shape_clip: float
    dictionary_rms_bound: float
    reference_ridge: float
    lead_bands: int
    memory_size: int
    template_match_length: int
    revision_lag: int
    periods: dict
    template_periods: dict
    train_prefix_fraction: float
    training_stride: int
    training_batch_size: int
    backbone_cache_batch_size: int
    teacher_epochs: int
    training_lr: float
    absolute_weight: float
    delta_weight: float
    teacher_pair_lag: int
    model_unit_loss_mix: float
    training_grad_clip: float
    online_raw_loss_weight: float
    actor_lr: float
    actor_weight_bound: float
    actor_gradient_ridge: float
    actor_anchor_strength: float
    correction_rms_bound: float
    local_memory_horizons: float
    local_prior: float
    local_lr_boost: float
    local_correlation_threshold: float
    seed: int
    def __post_init__(self):
        for item in fields(self):
            value=getattr(self,item.name)
            if item.type is int and (type(value)is not int or value<1):raise ValueError(item.name+' must be a positive integer')
            if item.type is float and (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0):raise ValueError(item.name+' must be finite and nonnegative')
            if item.type is bool and type(value)is not bool:raise ValueError(item.name+' must be boolean')
        if not 2<=self.structure_count<=self.dictionary_dim:raise ValueError('Invalid response rank')
        if self.dictionary_dim!=20 or self.feature_dim!=40 or self.hidden_dim!=8:raise ValueError('F6 dictionary/feature/hidden schema is 20/40/8')
        if not 2<=self.lead_bands<=4:raise ValueError('F6 uses 2 to 4 lead bands')
        if not 0<self.train_prefix_fraction<1:raise ValueError('Invalid train prefix')
        for name in ('scale_floor','numerical_epsilon','feature_clip','shape_clip','dictionary_rms_bound','reference_ridge','training_lr','training_grad_clip','actor_lr','actor_weight_bound','actor_gradient_ridge','correction_rms_bound','local_memory_horizons','local_prior'):
            if getattr(self,name)<=0:raise ValueError(name+' must be positive')
        if self.horizon not in (24,48,96) or self.seq_len!=96:raise ValueError("Supported L96 horizons are 24/48/96")
        if self.teacher_pair_lag<self.horizon:raise ValueError('Paired complete targets must be separated by H')
        if not 0<=self.model_unit_loss_mix<=1:raise ValueError('Invalid mixed loss weight')
        for name in ('local_correlation_threshold',):
            if not 0<getattr(self,name)<=1:raise ValueError(name+' outside (0,1]')
        expected={'ETTh2','ETTm1','Weather','ECL','Traffic'}
        if set(self.periods)!=expected or set(self.template_periods)!=expected:raise ValueError('F6 dataset period keys mismatch')
        for dataset in expected:
            pair=self.periods[dataset];periods=self.template_periods[dataset]
            if len(pair)!=2 or any(type(p)is not int or p<1 for p in pair):raise ValueError('Expected daily and weekly sample counts')
            if not periods or len(periods)>8 or any(type(p)is not int or p<1 for p in periods) or len(set(periods))!=len(periods):raise ValueError('Invalid template periods')
            if self.memory_size<max(pair+periods)+self.horizon+self.template_match_length:raise ValueError('Observation memory does not cover templates')
        if (self.history_windows-1)*self.history_stride+self.horizon>self.memory_size:raise ValueError('Insufficient mature history memory')
        if self.revision_lag>=self.horizon:raise ValueError('Revision lag must be below H')
    def to_dict(self):return asdict(self)
    def fingerprint(self):return hashlib.sha256(json.dumps(self.to_dict(),sort_keys=True,separators=(',',':')).encode()).hexdigest()

BaseConfig=F6Config

def from_parameters(values,horizon=48):
    values=dict(values)
    values.update(horizon=int(horizon),seq_len=96,history_stride=int(horizon),teacher_pair_lag=int(horizon),revision_lag=min(24,int(horizon)-1))
    if set(values)!={f.name for f in fields(F6Config)}:raise ValueError("Base parameter fields mismatch")
    return F6Config(**values)
