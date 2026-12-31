"""Frozen F6 physical response space with learned source-to-query applicability."""
import torch
from torch import nn
from .base.representation import F6Representation
from .base.runtime import F6Actor

STATE_NAMES=("input_level","input_log_scale","input_horizon_trend","input_recent_shift",
    "forecast_level_gap","forecast_trend","forecast_curvature_rms","revision_bias","revision_rms",
    "mature_recent_bias","mature_history_bias","mature_history_rms","mature_recent_trend",
    "recent_period_alignment","matched_period_alignment","history_available",
    *("input_dct_"+str(i) for i in range(1,9)),*("forecast_dct_"+str(i) for i in range(4)),
    *("hidden_"+str(i) for i in range(8)))
PHYSICAL_STATE_INDICES=(0,2,3,4,5,6,7,8,9,10,11,12)
EMBEDDING_INDICES=(0,1,2,3,4,5,7,9,16,17,25)

class ResponseRepresentation(nn.Module):
    def __init__(self,config,channels,dataset,horizon=None,seq_len=None):
        super().__init__()
        horizon=config.horizon if horizon is None else horizon
        seq_len=config.seq_len if seq_len is None else seq_len
        self.config=config;self.channels=int(channels);self.dataset=dataset
        self.horizon=horizon;self.seq_len=seq_len;self.state_dim=len(STATE_NAMES)
        self.structure_count=config.structure_count*config.lead_bands
        self.feature_dim=config.feature_dim;self.state_names=STATE_NAMES
        self.f6=F6Representation(config.base,channels,dataset,horizon,seq_len)
        self.global_actor=F6Actor(config.base,channels,config.structure_count,config.feature_dim,horizon)
        self.register_buffer("teacher_tau",torch.ones(channels))
        self.register_buffer("prefix_initialized",torch.tensor(False))
        for module in (self.f6,self.global_actor):
            for parameter in module.parameters():parameter.requires_grad_(False)
        self.model_version="unfitted"

    def initialize_prefix(self,payload):
        meta=payload["metadata"]
        if meta.get("dataset")!=self.dataset or int(meta.get("channels",-1))!=self.channels or not meta.get("train_only"):
            raise ValueError("F7 requires matching train-only F6 prefix")
        self.f6.load_state_dict(payload["state_dict"],strict=True)
        self.f6.freeze_dictionary()
        # Deliberately never read the suffix-calibrated payload['actor_state'].
        self.global_actor.load_state_dict(payload["teacher_actor"],strict=True)
        tau=torch.as_tensor(meta["teacher_residual_scale"],device=self.teacher_tau.device,dtype=self.teacher_tau.dtype)
        if tau.shape!=self.teacher_tau.shape or not bool(torch.isfinite(tau).all() and (tau>0).all()):raise ValueError("Invalid prefix residual scale")
        self.teacher_tau.copy_(tau);self.prefix_initialized.fill_(True)
        return self

    def condition_state(self,state):
        if state.shape[-1]!=self.state_dim:raise ValueError("F7 state schema mismatch")
        if state.ndim==2 and state.shape[0]==self.channels:tau=self.teacher_tau[:,None]
        elif state.ndim==3 and state.shape[0]==self.channels:tau=self.teacher_tau[:,None,None]
        else:raise ValueError("condition_state expects C,S or C,N,S")
        # Raw physical quantities are preserved in state; only metric inputs are transformed.
        semantic=state[...,:16]
        physical=torch.tensor([i in PHYSICAL_STATE_INDICES for i in range(16)],device=state.device)
        # Functional masking avoids CUDA index_put on transposed singleton-source strides.
        semantic=torch.where(physical,torch.asinh(semantic/tau),semantic)
        semantic=semantic.clamp(-self.config.state_clip,self.config.state_clip)
        return torch.cat((semantic,state[...,16:].clamp(-self.config.state_clip,self.config.state_clip)),-1)

    def build(self,x,base,hidden,history,history_mask,templates,template_valid,revision):
        if not bool(self.prefix_initialized):raise RuntimeError("F7 prefix state not initialized")
        built=self.f6.build(x,base,hidden,history,history_mask,templates,template_valid,revision)
        action=self.global_actor(built["phi"],built["A"],built["scale"])
        physical=action["candidates"]
        floor=self.config.direction_floor*self.teacher_tau[None,:,None]
        divisor=physical.square().mean(-2).sqrt().clamp_min(floor)
        candidates=physical/divisor[...,None,:]
        prior=action["weights"]*divisor
        xx=x.transpose(1,2);bb=base.transpose(1,2);rev=revision.transpose(1,2)
        mean=xx.mean(-1);scale=built["scale"]
        centered=xx-mean[...,None]
        slope=(centered*self.f6.trend_axis).sum(-1)/self.f6.trend_axis.square().sum()
        hist=history.permute(0,3,1,2);mask=history_mask.to(x.dtype)
        count=mask.sum(-1).clamp_min(1)
        last=hist[:,:,-1]*mask[:,-1,None,None]
        hmean=(hist.mean(-1)*mask[:,None]).sum(-1)/count[:,None]
        hrms=((hist.square().mean(-1)*mask[:,None]).sum(-1)/count[:,None]).sqrt()
        curvature=bb[...,2:]-2*bb[...,1:-1]+bb[...,:-2]
        raw=torch.stack((mean,scale.log(),slope*self.horizon,xx[...,-8:].mean(-1)-mean,
            bb.mean(-1)-mean,bb[...,-self.horizon//2:].mean(-1)-bb[...,:self.horizon//2].mean(-1),curvature.square().mean(-1).sqrt(),
            rev.mean(-1),rev.square().mean(-1).sqrt(),last.mean(-1),hmean,hrms,
            last[...,-self.horizon//2:].mean(-1)-last[...,:self.horizon//2].mean(-1),built["template_alignment"][...,0],
            built["template_alignment"][...,1],mask.mean(-1)[:,None].expand(-1,self.channels)),-1)
        state=torch.cat((raw,built["phi"][...,1:21]),-1)
        # Batch-first condition transform avoids ambiguity when B happens to equal C.
        conditioned=torch.stack([self.condition_state(value) for value in state])
        embedding=conditioned[...,list(EMBEDDING_INDICES)]
        gram=torch.einsum("bchp,bchq->bcpq",candidates,candidates)/self.horizon
        return dict(candidates=candidates,prior=prior,state=state,embedding=embedding,scale=scale,divisor=divisor,
                    gram=gram,phi=built["phi"],global_correction=action["correction"],
                    template_valid=built["template_valid"],history_mask=history_mask)
    forward=build

    def freeze(self):
        for parameter in self.parameters():parameter.requires_grad_(False)
        self.eval();return self

    def metadata(self):
        return dict(schema='F10-response-v1',state_names=list(STATE_NAMES),state_dim=self.state_dim,
            embedding_indices=list(EMBEDDING_INDICES),embedding_dim=len(EMBEDDING_INDICES),
            geometry='frozen prefix U, separate DC, three triangular lead masks',horizon=self.horizon,
            global_prior='frozen prefix teacher physical correction',all_online_representation_parameters_frozen=True)

F7Representation=ResponseRepresentation
