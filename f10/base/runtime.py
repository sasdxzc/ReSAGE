"""F6 causal context and one actor trained from complete-H issued losses.

All candidate credit uses immutable issuance tensors. Local shrinkage is an
empirical calibration rule, not a guarantee about future gains or concept drift.
"""
import math
import torch
from torch import nn


def lead_partition(horizon, bands, device=None, dtype=torch.float32):
    if bands == 1:
        return torch.ones(horizon, 1, device=device, dtype=dtype)
    position = torch.linspace(0, 1, horizon, device=device, dtype=dtype)[:, None]
    centers = torch.linspace(0, 1, bands, device=device, dtype=dtype)[None]
    masks = (1 - (position - centers).abs() * (bands - 1)).clamp_min(0)
    return masks / masks.sum(-1, keepdim=True)


def expand_candidates(candidates, lead_masks):
    """[B,C,H,K] -> [B,C,H,K*L], structure-major, lead-minor."""
    expanded = candidates[..., None] * lead_masks[None, None, :, None, :]
    # Shape directions stay mean-free after lead modulation, as actually deployed.
    shape = torch.arange(candidates.shape[-1], device=candidates.device) > 0
    expanded = expanded - expanded.mean(2, keepdim=True) * shape[None, None, None, :, None]
    return expanded.flatten(-2)


class F6Actor(nn.Module):
    def __init__(self, config, channels, structure_count, feature_dim=40, horizon=None):
        super().__init__()
        self.config = config
        self.channels, self.structure_count = int(channels), int(structure_count)
        horizon=config.horizon if horizon is None else horizon
        self.feature_dim, self.horizon = int(feature_dim), int(horizon)
        self.V = nn.Parameter(torch.zeros(channels, structure_count * config.lead_bands, feature_dim))
        self.register_buffer('lead_masks', lead_partition(horizon, config.lead_bands))

    @property
    def weight(self):
        return self.V

    def forward_expanded(self, phi, candidates, scale):
        linear = torch.einsum('bcd,cpd->bcp', phi, self.V)
        bound = self.config.actor_weight_bound
        bounded = bound * torch.tanh(linear / bound)
        raw = torch.einsum('bchp,bcp->bch', candidates, bounded)
        rms = raw.square().mean(-1).clamp_min(1e-24).sqrt()
        factor = (self.config.correction_rms_bound * scale / rms.clamp_min(1e-12)).clamp(max=1)
        weights = bounded * factor[..., None]
        correction = torch.einsum('bchp,bcp->bhc', candidates, weights)
        return dict(raw_weights=bounded, weights=weights, correction=correction,
                    candidates=candidates, energy_factor=factor)

    def forward(self, phi, A, scale):
        return self.forward_expanded(phi, expand_candidates(A, self.lead_masks), scale)


class F6Context:
    """Observed templates, same-target revisions, and fully mature residuals.

    Raw observation index t-1 is the last row of X at origin t. Templates never
    index t or later; short periods repeat the last observed phase cycle.
    """
    def __init__(self, config, dataset, device='cpu', horizon=None):
        horizon=config.horizon if horizon is None else horizon
        self.config, self.dataset = config, dataset
        self.device, self.horizon = torch.device(device), int(horizon)
        self.periods = tuple(sorted(set(config.template_periods[dataset])))
        self.recent_period = int(config.periods[dataset][0])
        self.match_length = int(config.template_match_length)
        self.capacity = int(config.memory_size)
        if self.capacity < max(max(self.periods), self.recent_period) + self.match_length:
            raise ValueError('F6 observation memory cannot cover configured templates')
        self.next_origin = self.next_mature = 0
        self.observations = None
        self.earliest = None
        self.last_x = None
        self.forecasts, self.residuals = {}, {}

    def _matrix(self, value):
        value = torch.as_tensor(value, device=self.device, dtype=torch.float32).detach()
        if value.ndim == 3 and value.shape[0] == 1:
            value = value[0]
        if value.ndim != 2 or not bool(torch.isfinite(value).all()):
            raise ValueError('F6 context expects one finite time/channel window')
        return value

    def mature(self, origin, residual, current_step):
        if origin != self.next_mature or current_step != origin + self.horizon or current_step != self.next_origin:
            raise ValueError('F6 context requires complete-H chronological feedback before prepare')
        residual = self._matrix(residual)
        if self.observations is None or residual.shape != (self.horizon, self.observations.shape[1]):
            raise ValueError('Invalid F6 matured residual shape')
        self.residuals[origin] = residual.clone()
        self.next_mature += 1
        oldest = origin - (self.config.history_windows - 1) * self.config.history_stride
        for key in tuple(self.residuals):
            if key < oldest:
                del self.residuals[key]

    def _templates(self, origin, base):
        periods = sorted(set(self.periods + (self.recent_period,)))
        p = torch.tensor(periods, device=self.device, dtype=torch.long)
        lead = torch.arange(self.horizon, device=self.device)
        target_index = origin - p[:, None] + lead[None] % p[:, None]
        reference_index = origin - p[:, None] - self.match_length + torch.arange(self.match_length, device=self.device)[None]
        values = self.observations[target_index.remainder(self.capacity)]
        references = self.observations[reference_index.remainder(self.capacity)]
        current_index = origin - self.match_length + torch.arange(self.match_length, device=self.device)
        current = self.observations[current_index.remainder(self.capacity)]
        available = torch.tensor([origin - period - self.match_length >= self.earliest for period in periods], device=self.device)
        aligned = values + (current.mean(0)[None] - references.mean(1))[:, None]
        a = current - current.mean(0)
        b = references - references.mean(1, keepdim=True)
        denominator = a.square().mean(0)[None] + b.square().mean(1)
        agreement = (2 * (a[None] * b).mean(1) / denominator.clamp_min(1e-12)).clamp(0, 1)
        agreement = torch.where(denominator > 1e-12, agreement, torch.zeros_like(agreement))
        agreement = agreement * available[:, None]
        recent_index = periods.index(self.recent_period)
        recent_valid = available[recent_index].expand(base.shape[1])
        recent = torch.where(recent_valid[None], aligned[recent_index], base)
        selected = torch.tensor([period in self.periods for period in periods], device=self.device)
        weights = agreement.square() * selected[:, None]
        mass = weights.sum(0)
        matched_valid = mass > 1e-12
        matched = (aligned * weights[:, None]).sum(0) / mass.clamp_min(1e-12)[None]
        matched = torch.where(matched_valid[None], matched, base)
        templates = torch.stack((recent, matched), -1).permute(1, 0, 2)
        valid = torch.stack((recent_valid, matched_valid), -1)
        return templates, valid

    def prepare(self, origin, x, base):
        expected_mature = max(0, origin - self.horizon + 1)
        if origin != self.next_origin or self.next_mature != expected_mature:
            raise ValueError('F6 context requires release before each chronological prepare')
        x, base = self._matrix(x), self._matrix(base)
        if x.shape[0] != 96 or base.shape != (self.horizon, x.shape[1]):
            raise ValueError('F6 context requires L96/configured-H matching channels')
        if self.observations is None:
            self.observations = torch.zeros(self.capacity, x.shape[1], device=self.device)
            index = torch.arange(-len(x), 0, device=self.device).remainder(self.capacity)
            self.observations[index] = x
            self.earliest = -len(x)
        else:
            if not torch.equal(x[:-1], self.last_x[1:]):
                raise ValueError('F6 observed windows are not consecutive')
            self.observations[(origin - 1) % self.capacity] = x[-1]
            self.earliest = max(self.earliest, origin - self.capacity)
        self.last_x = x.clone()
        templates, template_valid = self._templates(origin, base)
        history_origins = [origin - self.horizon - (self.config.history_windows - 1 - slot) * self.config.history_stride
                           for slot in range(self.config.history_windows)]
        history = torch.stack([self.residuals[j] if j in self.residuals else torch.zeros_like(base) for j in history_origins])
        mask = torch.tensor([j in self.residuals for j in history_origins], device=self.device)
        lead = torch.arange(self.horizon, device=self.device)
        age = (self.horizon - 1 - lead).clamp(max=min(self.config.revision_lag, origin))
        past = torch.stack([base] + [self.forecasts[origin - offset] for offset in range(1, min(self.config.revision_lag, origin) + 1)])
        revision = base - past[age, lead + age]
        self.forecasts[origin] = base.clone()
        for key in tuple(self.forecasts):
            if key < origin - self.config.revision_lag:
                del self.forecasts[key]
        self.next_origin += 1
        return dict(history=history[None], history_mask=mask[None], templates=templates[None],
                    template_valid=template_valid[None], revision=revision[None],
                    history_origins=torch.tensor(history_origins, device=self.device))
