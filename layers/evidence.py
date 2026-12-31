"""F10's delayed evidence bank, adapted for ReSAGE (7)-(10), (18)-(19)."""
import torch
from .prior import rms

def paired_statistics(default,alternatives,residual,tau):
    delta=alternatives-default[:,None]
    amplitude=delta.square().mean(-1).sqrt()
    unit=delta/amplitude.clamp_min(1e-8*tau[:,None])[...,None]
    z=(unit*(residual-default)[:,None]).mean(-1)/tau[:,None]
    gain=2*amplitude*tau[:,None]*z-amplitude.square()
    return unit,amplitude,z,gain

def overlap_support(origins,weights,horizon):
    distance=(origins[...,None]-origins[...,None,:]).abs()
    kernel=(1-distance.float()/horizon).clamp_min(0)
    blocks=origins//horizon
    kernel=torch.maximum(kernel,(blocks[...,None]==blocks[...,None,:]).float())
    mass=(weights[...,None]*weights[...,None,:]*kernel).sum((-1,-2))
    return weights.sum(-1).square()/mass.clamp_min(1e-12)

def geometry(default,candidates,tau):
    d=candidates-default[:,None]
    a=d.square().mean(-1).sqrt()
    u=d/a.clamp_min(1e-8*tau[:,None])[...,None]
    b=default.square().mean(-1).sqrt()
    v=default/b.clamp_min(1e-8*tau)[:,None]
    return u,v,torch.log1p(a/tau[:,None]),torch.log1p(b/tau),(u*v[:,None]).mean(-1),a

class Evidence:
    def __init__(self,tau,h,period,f,seed=None):
        self.h=h;self.tau=tau;self.period=period;self.f=f
        self.recent=f['recent_capacity']
        self.n=self.recent+f['phase_bins']*f['state_bins']
        c=len(tau);n=self.n
        def z(*shape,dtype=torch.float32):
            return torch.zeros(*shape,dtype=dtype,device=tau.device)
        self.positions=torch.arange(n,device=tau.device)
        self.state=dict(origin=z(n,dtype=torch.long)-1000000,serial=z(n,dtype=torch.long)-1000000,
            counts=z(n-self.recent,dtype=torch.long),clock=z(1,dtype=torch.long),
            key=z(c,n,22),u=z(c,8,n,h),v=z(c,n,h),a=z(c,8,n),b=z(c,n),
            unorm=z(c,8,n),vnorm=z(c,n),interaction=z(c,8,n),valid=z(c,8,n,dtype=torch.bool),resp=z(c,8,n),
            err=z(c,8,n),harm=z(c,8,n))
        if seed is not None:
            for k,v in self.state.items():v.copy_(seed[k])
    def put(self,origin,key,default,candidates,prediction,residual):
        s=self.state;f=self.f
        # Same global phase/trend-sign strata as F10. Retention never depends on gains.
        phase=origin.remainder(self.period)*f['phase_bins']//self.period
        bucket=phase*4+(key[:,2].mean()>0).long()+2*(key[:,5].mean()>0).long()
        cnt=s['counts'].index_select(0,bucket)+1
        s['counts'].index_copy_(0,bucket,cnt)
        num=(origin+0x9e3779b9*(bucket+1))&0xffffffff
        num=((num^(num>>16))*0x7feb352d)&0xffffffff
        num=((num^(num>>15))*0x846ca68b)&0xffffffff
        accept=((num^(num>>16))%cnt)==0
        ring=s['clock']%self.recent
        # For a rejected reservoir draw, write only the rolling slot.
        secondary=torch.where(accept,bucket+self.recent,ring)
        u,v,a,b,chi,amp=geometry(default,candidates,self.tau)
        response=(u*(residual-default)[:,None]).mean(-1)/self.tau[:,None]
        gain=2*amp*self.tau[:,None]*response-amp.square()
        for pos in (ring,secondary):
            s['origin'].index_copy_(0,pos,origin)
            s['serial'].index_copy_(0,pos,s['clock'])
            for name,x,axis in (('key',key,1),('u',u,2),('v',v,1),('a',a,2),('b',b,1),
                  ('unorm',u.square().mean(-1),2),('vnorm',v.square().mean(-1),1),('interaction',chi,2),('valid',amp>1e-8*self.tau[:,None],2),
                  ('resp',response,2),('err',(prediction-response).square(),2),('harm',(-gain).clamp_min(0),2)):
                s[name].index_copy_(axis,pos,x.unsqueeze(axis))
        s['clock'].add_(1)
    def choose(self,t,key,default,candidates):
        f=self.f;s=self.state;h=self.h
        u,v,a,b,chi,amp=geometry(default,candidates,self.tau)
        times=s['origin']
        # A recent source can also occupy its reservoir slot. Count it only once.
        active=(s['serial']>=0)&(times+h<=t)&((self.positions<self.recent)|(s['serial']<s['clock']-self.recent))
        env=(s['key']-key[:,None]).square().mean(-1)/(2*f['environment_bandwidth']**2)
        cosine=(s['u'].flatten(0,1)@u.reshape(-1,h,1)).view(len(v),8,self.n)/h
        cs=(s['v']@v[...,None]).squeeze(-1)/h
        # Exact waveform distances support zero defaults and tiny increments.
        wave=(u.square().mean(-1)[...,None]+s['unorm']-2*cosine).clamp_min(0)
        wave+=(v.square().mean(-1)[:,None]+s['vnorm']-2*cs).clamp_min(0)[:,None]
        mag=(a[...,None]-s['a']).square()+(b[:,None]-s['b']).square()[:,None]
        interaction=(chi[...,None]-s['interaction']).square()
        phase=((times%self.period)-(t%self.period)).abs().float()/self.period
        phase=4*torch.minimum(phase,1-phase).square()
        D=env[:,None]+f['wave_distance_weight']*wave+f['amplitude_distance_weight']*mag
        D+=f['interaction_distance_weight']*interaction+f['phase_distance_weight']*phase
        logits=-D-f['age_weight']*torch.log1p((t-times).float().clamp_min(0)/h)
        eligible=active&s['valid']&(cosine>=f['cosine_floor'])
        available=logits.masked_fill(~eligible,-1e30)
        blocks=times//h
        idx=[];vals=[]
        for _ in range(f['support_count']):
            score,j=available.max(-1)
            idx.append(j);vals.append(score)
            taken=blocks.index_select(0,j.flatten()).view_as(j)
            available=available.masked_fill(blocks==taken[...,None],-1e30)
        idx=torch.stack(idx,-1);values=torch.stack(vals,-1)
        weight=values.softmax(-1)*(values>-1e29)
        origins=times.index_select(0,idx.flatten()).view_as(idx)
        support=overlap_support(origins,weight,h)
        z=s['resp'].gather(-1,idx)
        mean=(weight*z).sum(-1)
        noise=(weight*((z-mean[...,None]).square()+s['err'].gather(-1,idx))).sum(-1)
        noise=(noise+f['projection_noise_floor']**2).sqrt()
        margin=noise*(f['confidence_penalty']/support.clamp_min(1).sqrt()+
            f['novelty_penalty']*(weight*D.gather(-1,idx)).sum(-1).clamp_min(0).sqrt())
        harm=(weight*s['harm'].gather(-1,idx)).sum(-1)
        score=2*amp*self.tau[:,None]*(mean-margin)-amp.square()-f['paired_risk_weight']*harm
        score=score.masked_fill((support<f['minimum_support'])|(amp<=1e-8*self.tau[:,None]),-1e30)
        best,ix=score.max(-1)
        use=best>0
        alt=candidates.gather(1,ix[:,None,None].expand(-1,1,h))[:,0]
        return torch.where(use[:,None],alt,default),mean,torch.where(use,ix+1,0)
