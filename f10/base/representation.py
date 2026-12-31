"""Physical response dictionary; only its low-rank shape mixing U is learned."""
import math
import torch
from torch import nn
from torch.nn import functional as F

DICTIONARY_NAMES=(
    'dc','long_trend','short_trend','forecast_shape','observed_recent_shape',
    'observed_pooled_shape','forecast_velocity','forecast_curvature','forecast_quadratic',
    'forecast_cubic','observed_quadratic','forecast_low_frequency','forecast_high_frequency',
    'forecast_revision','trend_disagreement','recent_period_mismatch','matched_period_mismatch',
    'recent_period_velocity','matched_period_velocity','observed_velocity')
FEATURE_NAMES=(
    'constant',*('input_dct_'+str(i) for i in range(1,9)),*('forecast_dct_'+str(i) for i in range(4)),
    *('hidden_'+str(i) for i in range(8)), 'input_level','input_log_scale','input_recent_shift','input_short_scale',
    'mature_recent_bias','mature_history_bias','mature_recent_trend','mature_history_rms',
    'recent_period_valid','matched_period_valid','recent_period_alignment','matched_period_alignment',
    'shape_direction_rms','period_direction_rms','revision_direction_rms','revision_level',
    'forecast_recent_gap','template_level_gap','mature_history_available')

def _dct(length,count,start=0):
    position=torch.arange(length,dtype=torch.float32)[:,None]+.5
    freq=torch.arange(start,start+count,dtype=torch.float32)[None]
    basis=math.sqrt(2/length)*torch.cos(math.pi*position*freq/length)
    if start==0:basis[:,0]=1/math.sqrt(length)
    return basis

class F6Representation(nn.Module):
    def __init__(self,config,channels,dataset,horizon=None,seq_len=None):
        super().__init__()
        horizon=config.horizon if horizon is None else horizon
        seq_len=config.seq_len if seq_len is None else seq_len
        if horizon not in (24,48,96) or seq_len!=96 or channels<1 or dataset not in config.periods:raise ValueError('F10 supports L96/H24,H48,H96 known datasets')
        self.config=config;self.channels=int(channels);self.dataset=dataset;self.horizon=horizon;self.seq_len=seq_len
        self.structure_count=config.structure_count
        self.feature_dim=config.feature_dim;self.dictionary_names=DICTIONARY_NAMES;self.feature_names=FEATURE_NAMES
        self.history_windows=config.history_windows
        self.register_buffer('input_basis',_dct(seq_len,8,1))
        self.register_buffer('forecast_basis',_dct(horizon,4))
        self.register_buffer('trend_axis',torch.arange(seq_len,dtype=torch.float32)-(seq_len-1)/2)
        lead=torch.arange(1,horizon+1,dtype=torch.float32)
        self.register_buffer('damped_lead',horizon*(1-torch.exp(-lead/horizon)))
        shape=torch.zeros(config.dictionary_dim,dtype=torch.bool);shape[list(range(3,13))+[19]]=True
        period=torch.zeros(config.dictionary_dim,dtype=torch.bool);period[15:19]=True
        self.register_buffer('ablation_shape_mask',shape);self.register_buffer('period_mask',period)
        self.register_buffer('dictionary_shape_mask',torch.arange(config.dictionary_dim)>0)
        self.register_buffer('shape_mask',torch.arange(self.structure_count)>0)
        self.register_buffer('reference_gram',torch.eye(config.dictionary_dim-1))
        self.register_buffer('reference_ready',torch.tensor(False))
        self.register_buffer('dictionary_frozen',torch.tensor(False))
        u=torch.zeros(config.dictionary_dim-1,config.structure_count-1)
        selected=[0,2,5,7,12,14,15]+[i for i in range(config.dictionary_dim-1) if i not in [0,2,5,7,12,14,15]]
        for k,row in enumerate(selected[:config.structure_count-1]):u[row,k]=1
        self.U=nn.Parameter(u)
    @staticmethod
    def _center(x):return x-x.mean(-1,keepdim=True)
    def _velocity(self,x):
        return self._center(torch.cat((x[...,1:]-x[...,:-1],torch.zeros_like(x[...,:1])),-1))
    def _polynomial(self,z,degree):
        previous=[self._center(z)]
        for p in range(2,degree+1):
            value=self._center(z.pow(p))
            for old in previous:
                weight=(value*old).mean(-1,keepdim=True)/old.square().mean(-1,keepdim=True).clamp_min(self.config.numerical_epsilon)
                value=value-old*weight
            previous.append(self._center(value))
        return previous[-1]
    def project_dictionary(self,dictionary):
        if dictionary.shape[-2:]!=(self.horizon,self.config.dictionary_dim):raise ValueError('Invalid F6 dictionary shape')
        return torch.cat((dictionary[...,:1],dictionary[...,1:]@self.U),-1)
    def build(self,x,base,hidden,history,history_mask,templates,template_valid,revision):
        b=len(x);c=self.channels;h=self.horizon;w=self.history_windows
        expected=((x,(b,96,c)),(base,(b,h,c)),(hidden,(b,c,8)),(history,(b,w,h,c)),
                  (history_mask,(b,w)),(templates,(b,c,h,2)),(template_valid,(b,c,2)),(revision,(b,h,c)))
        if any(tuple(value.shape)!=shape for value,shape in expected):raise ValueError('F6 build input shape mismatch')
        if any(value.device!=x.device for value,_ in expected):raise ValueError('F6 build inputs must share device')
        eps=self.config.numerical_epsilon
        xx=x.transpose(1,2);bb=base.transpose(1,2);rev=revision.transpose(1,2)
        mean=xx.mean(-1);scale=xx.var(-1,unbiased=False).add(eps).sqrt().clamp_min(self.config.scale_floor)
        centered=self._center(xx);bs=self._center(bb);recent=self._center(xx[...,-h:])
        pooled=self._center(xx.reshape(b,c,h,self.seq_len//h).mean(-1))
        slope=(centered*self.trend_axis).sum(-1)/self.trend_axis.square().sum()
        short=self._center(xx[...,-24:]);st=self.trend_axis[-24:]-self.trend_axis[-24:].mean()
        short_slope=(short*st).sum(-1)/st.square().sum()
        longtrend=slope[...,None]*self.damped_lead;shorttrend=short_slope[...,None]*self.damped_lead
        z=(bs/scale[...,None]).clamp(-self.config.shape_clip,self.config.shape_clip)
        zr=(recent/scale[...,None]).clamp(-self.config.shape_clip,self.config.shape_clip)
        low=(bs@self.forecast_basis[:,1:])@self.forecast_basis[:,1:].T
        valid=template_valid.to(x.dtype)
        temp=templates.permute(0,1,3,2)
        mismatch=self._center(temp-bb[:,:,None])*valid[...,None]
        values=[scale[...,None].expand(-1,-1,h),longtrend,shorttrend,bs,recent,pooled,
                self._velocity(bs),self._velocity(self._velocity(bs)),self._polynomial(z,2)*scale[...,None],
                self._polynomial(z,3)*scale[...,None],self._polynomial(zr,2)*scale[...,None],low,bs-low,rev,
                longtrend-shorttrend,mismatch[:,:,0],mismatch[:,:,1],
                self._velocity(temp[:,:,0])*valid[:,:,0,None],self._velocity(temp[:,:,1])*valid[:,:,1,None],self._velocity(recent)]
        d=torch.stack([values[0]]+[self._center(value) for value in values[1:]],-1)
        rms=d.square().mean(-2).sqrt()
        cap=self.config.dictionary_rms_bound*scale[...,None]
        d=d*torch.minimum(torch.ones_like(rms),cap/rms.clamp_min(eps))[...,None,:]
        hm=history_mask.to(x.dtype);count=hm.sum(-1).clamp_min(1)
        hist=history.permute(0,3,1,2);weighted=hist*hm[:,None,:,None]
        last=hist[:,:,-1]*hm[:,-1,None,None]
        hmean=weighted.mean(-1).sum(-1)/count[:,None]
        hrms=(hist.square()*hm[:,None,:,None]).mean(-1).sum(-1).div(count[:,None]).sqrt()
        observed_recent=xx[...,-8:].mean(-1)
        alignment=(self._center(temp)*bs[:,:,None]).mean(-1)
        den=(self._center(temp).square().mean(-1)+bs[:,:,None].square().mean(-1)).clamp_min(eps)
        alignment=2*alignment/den*valid
        inputcoef=(centered@self.input_basis)/(math.sqrt(self.seq_len)*scale[...,None])
        forecastcoef=((bb-mean[...,None])@self.forecast_basis)/(math.sqrt(h)*scale[...,None])
        drms=d.square().mean(-2).sqrt()/scale[...,None]
        scalar=torch.stack((mean,scale.log(),(observed_recent-mean)/scale,
            (short.square().mean(-1).sqrt().clamp_min(self.config.scale_floor)/scale).log(),
            last.mean(-1)/scale,hmean/scale,(last[...,-h//2:].mean(-1)-last[...,:h//2].mean(-1))/scale,hrms/scale),-1)
        extra=torch.stack((drms[...,self.ablation_shape_mask].square().mean(-1).sqrt(),drms[...,self.period_mask].square().mean(-1).sqrt(),drms[...,13],
            rev.mean(-1)/scale,(bb.mean(-1)-observed_recent)/scale,
            ((temp.mean(-1)-bb.mean(-1)[...,None])*valid).sum(-1)/valid.sum(-1).clamp_min(1)/scale,
            hm.mean(-1)[:,None].expand(-1,c)),-1)
        phi=torch.cat((torch.ones_like(scale[...,None]),inputcoef,forecastcoef,hidden,scalar,valid,alignment,extra),-1)
        if phi.shape[-1]!=self.config.feature_dim:raise RuntimeError('F6 feature schema mismatch')
        phi=torch.cat((phi[...,:1],torch.asinh(phi[...,1:]).clamp(-self.config.feature_clip,self.config.feature_clip)),-1)
        active_mask=torch.arange(self.config.structure_count,device=x.device)>0
        return dict(A=self.project_dictionary(d),phi=phi,scale=scale,dictionary=d,
            dictionary_names=self.dictionary_names,shape_mask=active_mask,dictionary_shape_mask=self.dictionary_shape_mask,period_mask=self.period_mask,
            template_alignment=alignment,template_valid=valid)
    forward=build
    @torch.no_grad()
    def set_reference_gram(self,gram):
        if bool(self.dictionary_frozen):raise RuntimeError('F6 dictionary is frozen')
        gram=torch.as_tensor(gram,device=self.U.device,dtype=self.U.dtype)
        if gram.shape!=self.reference_gram.shape or not bool(torch.isfinite(gram).all()):raise ValueError('Invalid train reference Gram')
        gram=(gram+gram.T)/2
        if float(torch.linalg.eigvalsh(gram).min()) < -1e-4*max(1.,float(gram.abs().max())):raise ValueError('Reference Gram is not PSD')
        self.reference_gram.copy_(gram);self.reference_ready.fill_(True);self.normalize_dictionary_()
    @torch.no_grad()
    def normalize_dictionary_(self):
        if bool(self.dictionary_frozen):raise RuntimeError('F6 dictionary is frozen')
        metric=self.reference_gram+self.config.reference_ridge*torch.eye(self.U.shape[0],device=self.U.device,dtype=self.U.dtype)
        inner=self.U.T@metric@self.U;values,vectors=torch.linalg.eigh((inner+inner.T)/2)
        self.U.copy_(self.U@(vectors*values.clamp_min(1).rsqrt()[None,:])@vectors.T)
    def freeze_dictionary(self):
        if not bool(self.reference_ready):raise RuntimeError('F6 requires train-only reference Gram before freezing')
        self.U.requires_grad_(False);self.dictionary_frozen.fill_(True);self.eval();return self
    freeze_geometry=freeze_dictionary
    def online_parameters(self):return []
    def geometry_state_dict(self):return self.state_dict()
