"""Algorithm 1. The model sees only X_t, timestamps, and saved issuance state."""
import math
import torch
from f10.backbone import forecast
from layers.prior import basis,center,rms,response,budget,online_step
from layers.evidence import Evidence
from layers.state import StatePrior

class ReSAGE:
    def __init__(self,cfg,bb,prior,rho,offset,seed=None,block=128):
        self.bb,self.cfg,self.p,self.f=bb,cfg,prior,prior.f
        c,h=prior.c,prior.h
        self.c,self.h,self.offset,self.rho,self.block=c,h,offset,rho,block
        self.tau=prior.tau
        dev=prior.tau.device
        def z(*shape,dtype=torch.float32):return torch.zeros(*shape,device=dev,dtype=dtype)
        def clock(n):return torch.arange(n,device=dev)
        self.time=z(1,dtype=torch.long)
        self.inputs=clock(96)
        self.lags=clock(96//h)*h-96
        self.steps=clock(h)
        self.revise=(h-1-self.steps).clamp_max(24)
        self.xbasis=basis(96,dev)[:,:2]
        trend=clock(96).float()-47.5
        self.trend=trend*h/trend.square().sum()
        self.segments=1-torch.eye(3,device=dev).repeat_interleave(h//3,dim=1)
        self.V=prior.V0.clone().detach()
        self.T=z(c,6,40)
        self.m=z(c,3);self.m[:,:2]=1
        self.bank=Evidence(self.tau,h,self.f['periods'][cfg.dataset][0],dict(self.f,confidence_penalty=1.),None if seed is None else seed['bank'])
        if seed is not None:
            for k in ('V','T','m'):getattr(self,k).copy_(seed[k])
            assert seed['rho']==rho and seed['last']+h<=offset
        self.state=StatePrior(self.f,cfg.dataset,self.tau,h,None if seed is None else seed['state'])
        self.resids=z(96,c,h)
        self.desc=z(h,c,11)
        self.bases=z(h,h,c)
        self.pending=dict(D=z(h,c,3,h//3,12),A=z(h,c,h,3*prior.k),Z=z(h,c,h,6),scale=z(h,c),phi=z(h,c,40),
            raw=z(h,c,h),default=z(h,c,h),candidates=z(h,c,8,h),prediction=z(h,c,8),key=z(h,c,22))
        self.buf=z(block,2,c,h)
        self.actions=z(block,c,dtype=torch.long)
        self.releases=z(1,dtype=torch.long)
        self.learned=z(1,dtype=torch.long)
    def seed(self,n):
        # Only the trained heads, calibration, and bounded evidence survive a split reset.
        return dict(state=self.state.export(),V=self.V,T=self.T,m=self.m,bank=self.bank.state,last=self.offset+n-self.h-1,rho=self.rho)
    @staticmethod
    def read(x,slot):
        return x.index_select(0,slot)[0]
    def context(self,t,x,bb):
        lag=torch.minimum(self.revise,t)
        prev=self.bases.reshape(self.h*self.h,self.c)
        index=((t-lag)%self.h)*self.h+self.steps+lag
        revision=(bb-prev.index_select(0,index).T)*(lag>0).float()
        mean=x.mean(-1)
        std=x.std(-1,unbiased=False)
        shift=bb[:,self.h//2:].mean(-1)-bb[:,:self.h//2].mean(-1)
        residual=self.read(self.resids,(t-self.h)%96).mean(-1)*(t>=self.h)
        phys=torch.stack((mean,x@self.trend,x[:,-8:].mean(-1)-mean,bb.mean(-1)-mean,shift,
                         revision.mean(-1),residual),-1)
        phys=torch.asinh(phys/self.tau[:,None]).clamp(-12,12)
        logscale=std.clamp_min(1e-8).log().clamp(-12,12)
        spec=torch.cat((center(x)@self.xbasis/math.sqrt(96),center(bb)@self.p.basis[:,:1]/math.sqrt(self.h)),-1)
        spec=torch.asinh(spec/std[:,None].clamp_min(.1)).clamp(-8,8)
        return revision,torch.cat((phys[:,:1],logscale[:,None],phys[:,1:],spec),-1)
    def release(self,t,slot,truth,learn):
        residual=truth-self.read(self.bases,slot).T
        if learn:
            snap={k:self.read(v,slot) for k,v in self.pending.items()}
            f=self.f;raw=snap['raw']
            self.bank.put(t+self.offset-self.h,snap['key'],snap['default'],snap['candidates'],snap['prediction'],residual)
            online_step(self.V,self.p.V0,snap['A'],snap['phi'],snap['scale'],residual,
                f['actor_weight_bound'],f['correction_rms_bound'],f['actor_step'],f['actor_gradient_ridge'],f['actor_anchor'])
            online_step(self.T,0.,snap['Z'],snap['phi'],self.tau,residual-raw,
                f['extension_weight_bound'],f['extension_rms_bound'],f['extension_step'],f['extension_ridge'],f['extension_anchor'])
            align=(raw*residual).mean(-1)
            energy=raw.square().mean(-1)
            m=torch.stack((align,energy,(energy-2*align).clamp_min(0)),-1)/self.tau[:,None].square()
            self.m.mul_(self.rho).add_(m,alpha=1-self.rho)
            self.state.update(snap['D'],residual)
            self.learned.add_(1)
        self.resids.index_copy_(0,(t-self.h)%96,residual[None])
        self.releases.add_(1)
    def issue(self,t,slot,desc,xall,x,bb,hidden,revision):
        f=self.f
        hist=self.resids.index_select(0,(t+self.lags)%96)
        R=hist.transpose(0,1).reshape(self.c,96)
        template,valid=self.state.templates(xall,t+96,bb)
        A,phi,scale=self.p.features(x,bb,hidden,hist.transpose(1,2),template,valid,revision)
        state,D=self.state.propose(x.T,bb,template,revision,hist[-1])
        lim=torch.minimum(f['budget_multiplier']*torch.maximum(self.tau,rms(hist[-1])),f['budget_tau_cap']*self.tau)
        raw=budget(response(self.V,A,phi,scale,f['actor_weight_bound'],f['correction_rms_bound']),lim)
        alpha=(self.m[:,0]/(self.m[:,1]+f['calibration_risk_weight']*self.m[:,2]).clamp_min(1e-12)).clamp(0,1)[:,None]
        # Regularize at proposal time; the bank sees the true default and all final alternatives.
        default=alpha*raw
        Z=self.p.extension(R,raw)
        ext=response(self.T,Z,phi,self.tau,f['extension_weight_bound'],f['extension_rms_bound'])
        extended=alpha*budget(raw+ext,lim)
        teacher=budget(self.p.teacher(A,phi,scale),lim)
        cand=torch.stack((extended,teacher,torch.zeros_like(raw),default/2,center(default)),-2)
        candidates=torch.cat((cand,default[:,None]*self.segments),1)
        # Shrink non-null proposals towards a common contextual prior *before* scoring.
        # Candidate 3 is always the exact, unmodified backbone.
        default=.5*(default+state)
        candidates=.5*(candidates+state[:,None])
        candidates[:,2].zero_()
        key=torch.cat((desc,desc-self.read(self.desc,slot)),-1)
        correction,prediction,action=self.bank.choose(t+self.offset,key,default,candidates)
        fields=dict(D=D,A=A,Z=Z,scale=scale,phi=phi,raw=raw,default=default,candidates=candidates,prediction=prediction,key=key)
        for k,v in fields.items():self.pending[k].index_copy_(0,slot,v[None])
        return correction,action
    @torch.no_grad()
    def step(self,xall,marks,release=True,learn=True,active=True):
        t=self.time
        slot=t%self.h
        idx=t+self.inputs
        x=xall.index_select(0,idx).T.contiguous().T
        if release:self.release(t,slot,x[-self.h:].T,learn)
        bb=forecast(self.bb.model,self.cfg,x[None],marks.index_select(0,idx).T.contiguous().T[None])[0].T
        enc=self.bb._captured['encoder']
        hidden=(enc[0] if isinstance(enc,tuple) else enc)[:,:self.c]@self.bb.projection
        revision,desc=self.context(t,x.T,bb)
        if active:correction,action=self.issue(t,slot,desc,xall,x,bb,hidden,revision)
        else:correction,action=torch.zeros_like(bb),torch.full_like(bb[:,0],-1,dtype=torch.long)
        self.bases.index_copy_(0,slot,bb.T[None])
        self.desc.index_copy_(0,slot,desc[None])
        self.buf.index_copy_(0,t%self.block,torch.stack((bb,bb+correction))[None])
        self.actions.index_copy_(0,t%self.block,action[None])
        t.add_(1)
