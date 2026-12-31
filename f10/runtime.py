"""F10: preserve an adaptive anchor, judge complete actions by paired mature gains.

Every source is an immutable issued prediction. Evidence covers all mature
origins, with bounded recent and phase/state reservoir memory. The conservative
support measure accounts for overlap; it is not an independence guarantee.
"""
import math
import torch
from .base.runtime import F6Actor,F6Context
from .extension import StructuralExtension

ACTIONS=('extension','teacher','zero','half','drop_dc','drop_first','drop_middle','drop_last')

def paired_statistics(default,alternatives,residual,tau):
    delta=alternatives-default[:,None]
    amplitude=delta.square().mean(-1).sqrt()
    unit=delta/amplitude.clamp_min(1e-8*tau[:,None])[...,None]
    z=(unit*(residual-default)[:,None]).mean(-1)/tau[:,None]
    gain=2*amplitude*tau[:,None]*z-amplitude.square()
    return unit,amplitude,z,gain

def overlap_support(origins,weights,horizon=48):
    """Origins/weights [...,K]; penalize both within-block and overlapping mass."""
    distance=(origins[...,None]-origins[...,None,:]).abs()
    kernel=(1-distance.float()/horizon).clamp_min(0)
    same=origins.div(horizon,rounding_mode='floor')[...,None]==origins.div(horizon,rounding_mode='floor')[...,None,:]
    kernel=torch.maximum(kernel,same.to(weights.dtype))
    mass=(weights[...,None]*weights[...,None,:]*kernel).sum((-1,-2))
    return torch.where(weights.sum(-1)>0,weights.sum(-1).square()/mass.clamp_min(1e-12),torch.zeros_like(mass))

class _Bank:
    """Fixed GPU tensors with CPU integer chronology; no histories grow unbounded."""
    def __init__(self, capacity, device):
        self.capacity, self.device = int(capacity), device
        self.origins = [None] * self.capacity
        self.data = {}
        self.cursor = 0

    def put(self, origin, record, slot=None):
        if slot is None:
            slot = self.cursor % self.capacity
            self.cursor += 1
        if not self.data:
            self.data = {key: value.new_zeros((value.shape[0], self.capacity) + value.shape[1:])
                         for key, value in record.items()}
        if set(record) != set(self.data):
            raise ValueError('F10 bank schema changed during stream')
        for key, value in record.items():
            self.data[key][:, slot].copy_(value.detach())
        self.origins[slot] = int(origin)

    def slots(self):
        unique = {}
        for slot, origin in enumerate(self.origins):
            if origin is not None and origin not in unique:
                unique[origin] = slot
        return [unique[origin] for origin in sorted(unique)]

    def export(self):
        slots = self.slots()
        return dict(origins=[self.origins[k] for k in slots],
                    data={key: value[:, slots].detach().cpu().clone() for key, value in self.data.items()})


class Evidence:
    def __init__(self,config,device,period):
        self.config,self.period=config,int(period)
        self.recent=int(config.recent_capacity)
        self.strata=int(config.phase_bins*config.state_bins)
        self.bank=_Bank(self.recent+self.strata,device)
        self.counts=[0]*self.strata
        self.updates=0
    def put(self,origin,record,state_bin):
        self.bank.put(origin,record,self.updates%self.recent)
        phase=(origin%self.period)*self.config.phase_bins//self.period
        stratum=phase*self.config.state_bins+int(state_bin)
        self.counts[stratum]+=1
        # Fixed integer mixing implements label-independent reservoir sampling.
        number=(int(origin)+0x9e3779b9*(stratum+1))&0xffffffff
        number=((number^(number>>16))*0x7feb352d)&0xffffffff
        number=((number^(number>>15))*0x846ca68b)&0xffffffff
        number^=number>>16
        if self.counts[stratum]==1 or number%self.counts[stratum]==0:
            self.bank.put(origin,record,self.recent+stratum)
        self.updates+=1
    def export(self):
        return dict(origins=list(self.bank.origins),data={k:v.detach().cpu().clone() for k,v in self.bank.data.items()},
                    counts=list(self.counts),updates=self.updates)
    def load(self,seed,offset,last):
        origins=seed['origins']
        if len(origins)!=self.bank.capacity or len(seed['counts'])!=self.strata:raise ValueError('F10 memory dimensions differ')
        if any(o is not None and (o+self.config.horizon>offset or last is None or o>last) for o in origins):raise ValueError('F10 evidence contains immature origin')
        data=seed['data']
        if any(v.shape[1]!=self.bank.capacity or not bool(torch.isfinite(v).all()) for v in data.values()):raise ValueError('Invalid F10 evidence values')
        self.bank.origins=list(origins);self.bank.data={k:v.to(self.bank.device).clone() for k,v in data.items()}
        self.counts=list(seed['counts']);self.updates=int(seed['updates'])
        if sum(self.counts)!=self.updates:raise ValueError('F10 evidence coverage count differs')

class F10Runtime:
    def __init__(self,model,config,dataset,device='cpu',bootstrap=None,stream_offset=0):
        self.model,self.config,self.dataset=model,config,dataset
        self.device=torch.device(device);self.channels=model.channels;self.horizon=config.horizon
        self.stream_offset=int(stream_offset);self.model_version=str(model.model_version)
        self.score_target='normalized_directional_response'
        self.actor=F6Actor(config.backbone_config,self.channels,config.structure_count,config.feature_dim).to(self.device)
        self.actor.load_state_dict(model.global_actor.state_dict());self.anchor=self.actor.V.detach().clone()
        self.extension=StructuralExtension(config,self.channels,self.device)
        self.context=F6Context(config.backbone_config,dataset,self.device)
        self.period=int(config.periods[dataset][0]);self.evidence=Evidence(config,self.device,self.period)
        self.calibration=torch.stack((torch.ones(self.channels,device=self.device),torch.ones(self.channels,device=self.device),torch.zeros(self.channels,device=self.device)),-1)
        self.pending={};self.embeddings={}
        self.next_issue=self.next_release=0;self.finished=False;self.last_mature_global_origin=None
        if bootstrap is not None:self._load_seed(bootstrap)
    def _update_actor(self,snapshot,residual):
        cfg=self.config.backbone_config;A=snapshot['physical'];scale=snapshot['scale'];phi=snapshot['phi']
        gram=A.transpose(1,2)@A/self.horizon;inner=(A.transpose(1,2)@residual.T[...,None])[...,0]/self.horizon
        with torch.enable_grad():
            self.actor.zero_grad(set_to_none=True)
            result=self.actor.forward_expanded(phi[None],A[None],scale[None]);w=result['weights'][0]
            change=(w*(gram@w[...,None])[...,0]).sum(-1)-2*(w*inner).sum(-1)
            (change/scale.square()).sum().backward()
        curvature=gram.abs().sum(-1).amax(-1)/scale.square()
        denominator=2*curvature*phi.square().sum(-1)+cfg.actor_gradient_ridge
        gradient=self.actor.V.grad/denominator[:,None,None]
        self.actor.V.add_(-self.config.actor_step*(gradient+self.config.actor_anchor*(self.actor.V-self.anchor)))
        self.actor.zero_grad(set_to_none=True)

    def _cap(self,response,budget):
        segments=response.reshape(*response.shape[:-1],self.config.lead_segments,-1)
        rms=segments.square().mean(-1).sqrt()
        factor=(budget[...,None]/rms.clamp_min(1e-12)).clamp(max=1)
        return (segments*factor[...,None]).reshape_as(response)

    def _alpha(self):
        return (self.calibration[:,0]/(self.calibration[:,1]+self.config.calibration_risk_weight*self.calibration[:,2]).clamp_min(1e-12)).clamp(0,1)
    def _geometry(self,default,alternatives):
        tau=self.model.teacher_tau
        delta=alternatives-default[:,None]
        amplitude=delta.square().mean(-1).sqrt()
        unit=delta/amplitude.clamp_min(1e-8*tau[:,None])[...,None]
        a0=default.square().mean(-1).sqrt()
        u0=default/a0.clamp_min(1e-8*tau)[:,None]
        interaction=(unit*u0[:,None]).mean(-1)
        return dict(unit=unit,amplitude=amplitude,default_unit=u0,default_amplitude=a0,interaction=interaction,
                    unit_norm=unit.square().mean(-1),default_norm=u0.square().mean(-1))
    def _score(self,default,alternatives,key,current):
        geometry=self._geometry(default,alternatives);a=geometry['amplitude'];tau=self.model.teacher_tau
        empty=dict(expected_gain=torch.zeros_like(a),lower_gain=torch.full_like(a,-1e30),support=torch.zeros_like(a),projection_mean=torch.zeros_like(a),prediction_mean=torch.zeros_like(a))
        bank=self.evidence.bank;slots=bank.slots()
        if not slots:return empty
        if any(bank.origins[i]+self.horizon>current for i in slots):raise ValueError('Immature F10 switching evidence')
        # Score in fixed storage: copying all historical waveform tensors each
        # window costs hundreds of MB on Traffic. Mask unused/duplicate slots.
        origins=torch.tensor([o if o is not None else current-self.horizon for o in bank.origins],device=self.device)
        active=torch.zeros(bank.capacity,device=self.device,dtype=torch.bool);active[slots]=True
        old=bank.data
        env=(old['key']-key[:,None]).square().mean(-1)/(2*self.config.environment_bandwidth**2)
        cosine=torch.einsum('cjh,cnjh->cjn',geometry['unit'],old['unit'])/self.horizon
        baseline_cos=torch.einsum('ch,cnh->cn',geometry['default_unit'],old['default_unit'])/self.horizon
        wave=(geometry['unit_norm'][...,None]+old['unit_norm'].transpose(1,2)-2*cosine).clamp_min(0)
        baseline_wave=(geometry['default_norm'][:,None]+old['default_norm']-2*baseline_cos).clamp_min(0)
        wave+=baseline_wave[:,None]
        amp=(torch.log1p(a/tau[:,None])[...,None]-torch.log1p(old['amplitude']/tau[:,None,None]).transpose(1,2)).square()
        amp+=(torch.log1p(geometry['default_amplitude']/tau)[:,None]-torch.log1p(old['default_amplitude']/tau[:,None])).square()[:,None]
        interaction=(geometry['interaction'][...,None]-old['interaction'].transpose(1,2)).square()
        phase=((origins%self.period).float()/self.period-(current%self.period)/self.period).abs()
        phase=torch.minimum(phase,1-phase).square()*4
        distance=env[:,None]+self.config.wave_distance_weight*wave+self.config.amplitude_distance_weight*amp
        distance+=self.config.interaction_distance_weight*interaction+self.config.phase_distance_weight*phase[None,None]
        age=(current-origins).float()/self.horizon
        logits=-distance-self.config.age_weight*torch.log1p(age)[None,None]
        eligible=(cosine>=self.config.cosine_floor)&(old['amplitude'].transpose(1,2)>1e-8*tau[:,None,None])&active[None,None]
        # Prevent dense recent windows from occupying every retrieved position.
        # Pick the best source per H block, then account for residual overlap.
        k=min(self.config.support_count,len({bank.origins[i]//self.horizon for i in slots}))
        available=logits.masked_fill(~eligible,-1e30);blocks=origins.div(self.horizon,rounding_mode='floor')
        indices=[];scores=[];validity=[]
        for _ in range(k):
            value,index=available.max(-1)
            indices.append(index);scores.append(value);validity.append(value>-1e29)
            same_block=blocks[None,None]==blocks[index][...,None]
            available=available.masked_fill(same_block,-1e30)
        index=torch.stack(indices,-1);score=torch.stack(scores,-1);valid=torch.stack(validity,-1)
        weight=(score-score.amax(-1,keepdim=True)).exp()*valid
        weight/=weight.sum(-1,keepdim=True).clamp_min(1e-12)
        z=old['z'].transpose(1,2).gather(-1,index)
        projection_mean=(weight*z).sum(-1)
        normalized_gain=old['normalized_gain'].transpose(1,2).gather(-1,index)
        target=z
        mean=projection_mean
        variance=(weight*(target-mean[...,None]).square()).sum(-1)
        prediction_error=old['prediction_error'].transpose(1,2).gather(-1,index)
        # Keep every positive realized harm; no winsorization of tail evidence.
        harm=(-normalized_gain).clamp_min(0)
        support=overlap_support(origins[index],weight,self.horizon)
        noise=(variance+(weight*prediction_error.square()).sum(-1)+self.config.projection_noise_floor**2).sqrt()
        margin=self.config.confidence_penalty*noise/support.clamp_min(1).sqrt()
        margin+=self.config.novelty_penalty*noise*(weight*distance.gather(-1,index)).sum(-1).clamp_min(0).sqrt()
        expected=2*a*tau[:,None]*mean-a.square()
        margin_scale=2*a*tau[:,None]
        lower=expected-margin_scale*margin-self.config.paired_risk_weight*tau[:,None].square()*(weight*harm).sum(-1)
        lower=torch.where((support>=self.config.minimum_support)&(a>1e-8*tau[:,None]),lower,torch.full_like(lower,-1e30))
        return dict(expected_gain=expected,lower_gain=lower,support=support,projection_mean=projection_mean,prediction_mean=mean)
    def _choose(self,default,alternatives,scores,allowed):
        allowed=torch.as_tensor(allowed,device=self.device,dtype=torch.long)
        values=scores['lower_gain'][:,allowed]
        best,index=values.max(-1);chosen=allowed[index]
        use=best>0
        response=alternatives.gather(1,chosen[:,None,None].expand(-1,1,self.horizon))[:,0]
        response=torch.where(use[:,None],response,default)
        diag={'choice':torch.where(use,chosen+1,torch.zeros_like(chosen))}
        for name in ('expected_gain','lower_gain','support'):
            value=scores[name].gather(1,chosen[:,None])[:,0]
            diag[name]=torch.where(use,value,torch.zeros_like(value))
        return response,diag
    @torch.no_grad()
    def issue(self,origin,x,base,hidden):
        if self.finished or origin!=self.next_issue or self.next_release!=max(0,origin-self.horizon+1):raise ValueError('F10 requires ordered full-H release before issue')
        x,base,hidden=[torch.as_tensor(v,device=self.device,dtype=torch.float32).detach() for v in (x,base,hidden)]
        x,base,hidden=[v[None] if v.ndim==2 else v for v in (x,base,hidden)]
        if x.shape!=(1,96,self.channels) or base.shape!=(1,self.horizon,self.channels):raise ValueError('F10 L96/configured-H contract')
        context=self.context.prepare(origin,x,base)
        built=self.model.build(x,base,hidden,**{k:v for k,v in context.items() if k!='history_origins'})
        physical=built['candidates'][0]*built['divisor'][0][:,None,:]
        action=self.actor.forward_expanded(built['phi'],physical[None],built['scale'])
        embedding=built['embedding'][0];old=self.embeddings.get(origin-self.horizon,embedding)
        key=torch.cat((embedding,embedding-old),-1)
        current=self.stream_offset+origin;tau=self.model.teacher_tau
        history=context['history'][0];mask=context['history_mask'][0]
        rms=history[-1].square().mean(0).sqrt() if bool(mask[-1]) else tau
        budget=torch.minimum(self.config.budget_multiplier*torch.maximum(tau,rms),self.config.budget_tau_cap*tau)
        raw=self._cap(action['correction'][0].T,budget)
        alpha=self._alpha();default=alpha[:,None]*raw
        B,_=self.extension.build(self.context,origin,x,base,raw.T,tau)
        extra=self.extension.predict(built['phi'][0],B,tau)
        raw_extended=self._cap(raw+extra,budget)
        extended=alpha[:,None]*raw_extended
        teacher=self._cap(built['global_correction'][0].T,budget)
        alternatives=[extended,teacher,torch.zeros_like(default),.5*default,default-default.mean(-1,keepdim=True)]
        for segment in range(3):
            local=default.clone();local[:,segment*(self.horizon//3):(segment+1)*(self.horizon//3)]=0;alternatives.append(local)
        alternatives=torch.stack(alternatives,1)
        scores=self._score(default,alternatives,key,current)
        correction,_=self._choose(default,alternatives,scores,range(8))
        if not bool(torch.isfinite(correction).all()):raise FloatingPointError('Nonfinite F10 action')
        def clone(v):return v.detach().clone()
        self.pending[origin]=dict(global_origin=current,base=clone(base[0]),physical=clone(physical),
            phi=clone(built['phi'][0]),scale=clone(built['scale'][0]),key=clone(key),B=clone(B),raw=clone(raw),
            default=clone(default),alternatives=clone(alternatives),
            prediction_mean=clone(scores['prediction_mean']),
            state_bin=int((embedding[:,2].mean()>0).item())+2*int((embedding[:,5].mean()>0).item()))
        self.embeddings[origin]=clone(embedding);self.embeddings.pop(origin-self.horizon,None);self.next_issue+=1
        return dict(prediction=base[0]+correction.T,correction=correction.T.clone())
    @torch.no_grad()
    def release(self,origin,truth,current_step):
        if self.finished or origin!=self.next_release or current_step!=origin+self.horizon or current_step!=self.next_issue:raise ValueError('F10 only accepts next complete-H feedback')
        s=self.pending[origin];truth=torch.as_tensor(truth,device=self.device,dtype=torch.float32).detach()
        if truth.ndim==3:truth=truth[0]
        if truth.shape!=s['base'].shape or not bool(torch.isfinite(truth).all()):raise ValueError('Invalid F10 target')
        residual=truth-s['base'];tau=self.model.teacher_tau
        bb_error=(truth.double()-s['base'].double()).square()
        raw_prediction=s['base']+s['raw'].T
        raw_gain=(bb_error-(truth.double()-raw_prediction.double()).square()).mean(0)
        geometry=self._geometry(s['default'],s['alternatives'])
        unit,amplitude,z,gain=paired_statistics(s['default'],s['alternatives'],residual.T,tau)
        normalized_gain=gain/tau[:,None].square()
        target=z
        bank_record=dict(geometry,key=s['key'],z=z,normalized_gain=normalized_gain,
                         prediction_error=target-s['prediction_mean'])
        g=s['global_origin'];self.evidence.put(g,bank_record,s['state_bin'])
        raw=s['raw'];energy=raw.square().mean(-1)/tau.square();alignment=(raw*residual.T).mean(-1)/tau.square()
        raw_harm=(-raw_gain/tau.double().square()).clamp_min(0).to(raw.dtype)
        target=torch.stack((alignment,energy,raw_harm),-1)
        self.calibration.mul_(self.config.calibration_decay).add_(target,alpha=1-self.config.calibration_decay)
        # Both content learners use issuance snapshots, independently of adoption.
        self._update_actor(s,residual)
        self.extension.update(s['phi'],s['B'],residual.T-s['raw'],tau)
        self.context.mature(origin,residual,current_step)
        self.last_mature_global_origin=g;del self.pending[origin];self.next_release+=1
    def export_seed(self):
        return dict(schema='standalone-F10-seed-v1',model_version=self.model_version,config_sha256=self.config.fingerprint(),score_target=self.score_target,
            actor={k:v.detach().cpu().clone() for k,v in self.actor.state_dict().items()},anchor=self.anchor.detach().cpu().clone(),
            extension=self.extension.export(),evidence=self.evidence.export(),calibration=self.calibration.detach().cpu().clone(),
            last_mature_global_origin=self.last_mature_global_origin)
    def _load_seed(self,seed):
        if seed.get('schema')!='standalone-F10-seed-v1' or seed['model_version']!=self.model_version or seed['config_sha256']!=self.config.fingerprint() or seed.get('score_target')!=self.score_target:raise ValueError('F10 seed contract mismatch')
        last=seed['last_mature_global_origin']
        if last is not None and last+self.horizon>self.stream_offset:raise ValueError('F10 seed has immature labels')
        self.actor.load_state_dict(seed['actor']);self.anchor.copy_(seed['anchor'].to(self.device))
        self.extension.load(seed['extension']);self.evidence.load(seed['evidence'],self.stream_offset,last)
        self.calibration.copy_(seed['calibration'].to(self.device));self.last_mature_global_origin=last
        if not all(bool(torch.isfinite(v).all()) for v in list(self.actor.state_dict().values())+[self.calibration,self.extension.theta]):raise ValueError('Nonfinite F10 seed')
        if self.extension.updates!=self.evidence.updates:raise ValueError('F10 mature learner counts differ')
    def finish(self):
        if self.finished or self.next_release!=max(0,self.next_issue-self.horizon) or len(self.pending)!=min(self.horizon,self.next_issue):raise ValueError('F10 invalid strict-H final state')
        self.finished=True
