"""ReSAGE residual dictionary (Appendix A.1) and the two F10-style heads."""
import math
import torch
from f10.base.runtime import lead_partition,expand_candidates

def center(x):
    return x-x.mean(-1,keepdim=True)

def rms(x,dim=-1):
    return x.square().mean(dim).clamp_min(1e-24).sqrt()

def cap(x,limit):
    return x*(limit/rms(x)).clamp_max(1)[...,None]

def budget(x,b):
    return cap(x.unflatten(-1,(3,-1)),b[...,None]).flatten(-2)

def basis(h,device):
    t=torch.arange(h,device=device)+.5
    return math.sqrt(2/h)*torch.cos((math.pi/h)*t[:,None]*torch.arange(1,9,device=device)[None])

def response(V,D,phi,scale,omega,kappa):
    w=omega*torch.tanh((V@phi.unsqueeze(-1))/omega)
    return cap((D@w).squeeze(-1),scale*kappa)

def online_step(V,prior,D,phi,scale,target,omega,kappa,step,ridge,anchor):
    # Eq. (11),(20): normalization by a per-channel upper curvature estimate.
    with torch.enable_grad():
        param=V.detach().requires_grad_()
        pred=response(param,D,phi,scale,omega,kappa)
        loss=((pred-target).square().mean(-1)/scale.square()).sum()
        grad,=torch.autograd.grad(loss,param)
    G=(D.transpose(-2,-1)@D)/D.size(-2)
    bound=G.abs().sum(-1).amax(-1)/scale.square()
    denom=2*bound*phi.square().sum(-1)+ridge
    V.add_(grad/denom.clamp_min(1.e-8)[:,None,None]+anchor*(V-prior),alpha=-step)

class Prior:
    """Reuse the frozen prefix representation, never the old online bank."""
    def __init__(self,model,fc):
        self.f={**fc.base.to_dict(),**fc.parameters}
        self.c,self.h,self.k=model.channels,fc.horizon,fc.structure_count
        self.tau,self.V0=model.teacher_tau,model.global_actor.V
        from copy import deepcopy
        self.rep=deepcopy(model.f6)
        # Use precisely L/H complete residuals, and static indices for CUDA graph replay.
        self.rep.history_windows=96//self.h
        for name in ('ablation_shape_mask','period_mask'):
            setattr(self.rep,name,getattr(self.rep,name).nonzero().flatten())
        self.masks=model.global_actor.lead_masks
        self.basis=basis(self.h,self.tau.device)
        h,device,f=self.h,self.tau.device,self.f
        # Real low/high frequency filters and their quadratures (non-DC, non-Nyquist).
        Id=torch.eye(h,dtype=torch.float64)
        coef=torch.fft.rfft(Id,norm='ortho')
        w=torch.arange(h//2+1)
        bands=[(w>0)&(w<=f['extension_low_bins']),(w>f['extension_low_bins'])&(w<h//2)]
        B=torch.stack([torch.fft.irfft(coef*m*z,n=h,norm='ortho') for m in bands for z in (1.,-1j)],-1)
        self.filters=B.flatten(1).float().to(device)
    def features(self,x,base,hidden,history,template,valid,revision):
        context=self.rep.build(x[None],base.T[None],hidden,history[None],
             history.new_ones(1,len(history)),template[None],valid[None],revision.T[None])
        return expand_candidates(context['A'],self.masks)[0],context['phi'][0],context['scale'][0]
    def teacher(self,D,phi,scale):
        return response(self.V0,D,phi,scale,self.f['actor_weight_bound'],self.f['correction_rms_bound'])
    def extension(self,R,raw):
        # Two aligned profiles plus four frequency components of the remaining profile.
        recent=R[:,-self.h:]-raw
        avg=R.reshape(self.c,-1,self.h).mean(1)-raw
        freq=(center(recent)@self.filters).reshape(self.c,self.h,4)
        Z=torch.cat((recent[...,None],avg[...,None],freq),-1)
        bound=self.f['extension_direction_bound']*self.tau[:,None]
        return Z*(bound/rms(Z,-2)).clamp_max(1)[:,None,:]
