"""Causal contextual shrinkage for the correction head (F11 state basis)."""
import math
import torch
from .prior import budget,rms

class StatePrior:
    def __init__(self,f,dataset,tau,h,seed):
        device=tau.device
        self.h,self.tau=h,tau
        self.a=1-math.exp(-1/(24*h))
        self.energy=tau.square()
        self.eye=torch.eye(12,device=device)
        self.G=tau.new_zeros(len(tau),3,12,12)
        self.B=tau.new_zeros(len(tau),3,12,1)
        self.W=torch.zeros_like(self.B)
        if seed is not None:
            for k,v in seed.items():getattr(self,k).copy_(v)
        self.axis=torch.linspace(-1,1,h,device=device)
        ax=torch.linspace(-1,1,96,device=device)
        self.long=ax/ax.square().sum()/48
        short=ax[-24:]-ax[-24:].mean()
        self.short=short/short.square().sum()/48
        day=f['periods'][dataset][0]
        ps=sorted(set(f['template_periods'][dataset])|{day})
        self.day=ps.index(day)
        self.ps=torch.tensor(ps,device=device)[:,None]
        self.use=torch.tensor([p in f['template_periods'][dataset] for p in ps],device=device)
        self.match=f['template_match_length']
        self.ref=torch.arange(self.match,device=device)-self.match-self.ps
        self.lead=torch.arange(h,device=device)%self.ps-self.ps

    def export(self):
        return dict(G=self.G,B=self.B,W=self.W,energy=self.energy)

    def templates(self,observed,end,base):
        # Both offsets are strictly negative. Unavailable profiles have zero weight.
        refs=(end+self.ref).clamp_min(0)
        prev=observed.index_select(0,refs.flatten()).view(len(self.ps),self.match,-1)
        past=observed.index_select(0,(end+self.lead).clamp_min(0).flatten()).view(len(self.ps),self.h,-1)
        now=observed.index_select(0,end+self.ref[0]+self.ps[0])
        valid=end>=self.ps+self.match
        a=now-now.mean(0)
        b=prev-prev.mean(1,keepdim=True)
        score=(2*(a*b).mean(1)/(a.square().mean(0)+b.square().mean(1)).clamp_min(1e-12)).clamp(0,1)
        aligned=past+now.mean(0)-prev.mean(1,keepdim=True)
        w=score.square()*valid*self.use[:,None]
        mass=w.sum(0)
        recent=torch.where(valid[self.day],aligned[self.day],base.T)
        matched=torch.where(mass>1e-12,(w[:,None]*aligned).sum(0)/mass.clamp_min(1e-12),base.T)
        return (torch.stack((recent.T,matched.T),-1),
                torch.stack((valid[self.day].expand_as(mass),mass>1e-12),-1))

    def propose(self,x,base,template,revision,hist):
        mean=x.mean(-1,keepdim=True)
        b=base.mean(-1,keepdim=True)
        recent=x[:,-8:].mean(-1,keepdim=True)
        scale=torch.maximum(self.tau,self.energy.sqrt())
        scale=torch.maximum(scale,x.std(-1,unbiased=False).clamp_min(.1))
        scale=torch.maximum(scale,(recent-b).abs().squeeze(-1))
        trend=(x@self.long)[:,None]*self.h*self.axis
        short=(x[:,-24:]@self.short)[:,None]*self.h*self.axis
        bias=hist.mean(-1,keepdim=True)
        drift=hist[:,self.h//2:].mean(-1,keepdim=True)-hist[:,:self.h//2].mean(-1,keepdim=True)
        D=torch.stack([z.expand_as(base) for z in (scale[:,None],recent-b,mean-b,base-b,trend,short,
            template[:,:,0]-base,template[:,:,1]-base,x[:,-1:]-base,bias,drift*self.axis,revision)],-1)
        D=D*(3*scale[:,None]/rms(D,1).clamp_min(1e-8)).clamp_max(1)[:,None]
        D=D.unflatten(1,(3,-1))
        y=(D@self.W).flatten(1)
        return budget(y,3*scale),D

    def update(self,D,residual):
        design=D/self.tau[:,None,None,None]
        target=residual.unflatten(1,(3,-1))[...,None]/self.tau[:,None,None,None]
        self.G.lerp_(design.transpose(-2,-1)@design/design.shape[-2],self.a)
        self.B.lerp_(design.transpose(-2,-1)@target/design.shape[-2],self.a)
        self.energy.lerp_(residual.square().mean(-1),1-math.exp(-1/(4*self.h)))

    def solve(self):
        diag=self.G.diagonal(dim1=-2,dim2=-1).clamp_min(1e-4)
        A=self.G+.2*torch.diag_embed(diag)+1e-6*self.eye
        self.W.copy_(torch.linalg.solve(A,self.B))
