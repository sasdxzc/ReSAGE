"""Small conditional directions for the error left by the adaptive response.

All directions are issued from observed inputs and the current forecast. Only
complete-H mature feedback may call ``update``; the caller retains issued phi,
B, tau and the budgeted adaptive response used to form its remaining-error target.
"""

import torch
from torch import nn


class StructuralExtension(nn.Module):
    direction_names = ('day_mismatch', 'week_mismatch', 'low_amplitude',
                       'low_phase', 'high_amplitude', 'high_phase')

    def __init__(self, config, channels, device='cpu'):
        super().__init__()
        self.config = config
        self.channels, self.device = int(channels), torch.device(device)
        self.theta = nn.Parameter(torch.zeros(self.channels, 6, 40, device=self.device))
        self.updates = 0

    def _tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self.device).detach()

    @torch.no_grad()
    def build(self, context, origin, x, base, adaptive, tau):
        """Return B[C,H,6] and issuance diagnostics after context.prepare()."""
        x, base, adaptive, tau = map(self._tensor, (x, base, adaptive, tau))
        if x.ndim == 3 and x.shape[0] == 1:
            x = x[0]
        if base.ndim == 3 and base.shape[0] == 1:
            base = base[0]
        if adaptive.ndim == 3 and adaptive.shape[0] == 1:
            adaptive = adaptive[0]
        if (base.ndim != 2 or adaptive.shape != base.shape or
                base.shape[1] != self.channels or tau.shape != (self.channels,)):
            raise ValueError('F10 extension expects base/adaptive[H,C] and tau[C]')
        if context.observations is None or context.next_origin != origin + 1:
            raise ValueError('F10 extension requires the prepared current context')
        horizon = base.shape[0]
        match = int(self.config.backbone_config.template_match_length)
        if x.ndim != 2 or x.shape[0] < match or x.shape[1] != self.channels:
            raise ValueError('F10 extension expects an observed input window[L,C]')
        day, week = map(int, self.config.periods[context.dataset])
        periods = torch.tensor((day, week, 2 * week, 4 * week, 8 * week),
                               dtype=torch.long, device=self.device)
        lead = torch.arange(horizon, device=self.device)
        reference_index = origin - periods[:, None] - match + torch.arange(match, device=self.device)[None]
        # Modulo repeats a fully observed cycle when day < horizon. No target
        # index is origin or later, including the day=24, H=48 case.
        target_index = origin - periods[:, None] + lead[None].remainder(periods[:, None])
        available = (reference_index[:, 0] >= context.earliest)
        available &= (reference_index[:, 0] >= origin - context.capacity)
        available &= (target_index.amax(1) < origin)
        references = context.observations[reference_index.remainder(context.capacity)]
        values = context.observations[target_index.remainder(context.capacity)]
        current = x[-match:]
        a = current - current.mean(0)
        b = references - references.mean(1, keepdim=True)
        denominator = a.square().mean(0)[None] + b.square().mean(1)
        agreement = (2 * (a[None] * b).mean(1) / denominator.clamp_min(1e-12)).clamp(0, 1)
        agreement = torch.where(denominator > 1e-12, agreement, torch.zeros_like(agreement))
        agreement *= available[:, None]
        aligned = values + (current.mean(0)[None] - references.mean(1))[:, None]
        q = base + adaptive
        day_valid = available[0].expand(self.channels)
        day_direction = torch.where(day_valid[None], aligned[0] - q, torch.zeros_like(q))
        week_weights = agreement[1:].square()
        mass = week_weights.sum(0)
        week_valid = mass > 1e-12
        prototype = (aligned[1:] * week_weights[:, None]).sum(0) / mass.clamp_min(1e-12)[None]
        week_direction = torch.where(week_valid[None], prototype - q, torch.zeros_like(q))

        # Real FFT endpoints are not a conjugate pair. Exclude DC and even-H
        # Nyquist from both bands, and rotate only the remaining complex bins.
        shape = q.T - q.T.mean(-1, keepdim=True)
        spectrum = torch.fft.rfft(shape, dim=-1, norm='ortho')
        bins = torch.arange(spectrum.shape[-1], device=self.device)
        positive = bins > 0
        if horizon % 2 == 0:
            positive &= bins < horizon // 2
        low = positive & (bins <= int(self.config.extension_low_bins))
        high = positive & ~low
        directions = [day_direction.T, week_direction.T]
        for mask in (low, high):
            band = spectrum * mask[None]
            directions.append(torch.fft.irfft(band, n=horizon, dim=-1, norm='ortho'))
            directions.append(torch.fft.irfft(-1j * band, n=horizon, dim=-1, norm='ortho'))
        B = torch.stack(directions, -1)
        raw_rms = B.square().mean(1).sqrt()
        bound = float(self.config.extension_direction_bound) * tau.clamp_min(1e-8)
        B *= (bound[:, None] / raw_rms.clamp_min(1e-8)).clamp_max(1)[:, None]
        metadata = {
            'direction_names': self.direction_names,
            'day_valid': day_valid.clone(),
            'week_valid': week_valid.clone(),
            'prototype_lags': periods.clone(),
            'prototype_available': available.clone(),
            'prototype_agreement': agreement.T.clone(),
            'week_weights': (week_weights / mass.clamp_min(1e-12)[None]).T.clone(),
            'direction_rms_before_cap': raw_rms.clone(),
            'direction_rms': B.square().mean(1).sqrt(),
        }
        return B, metadata

    def _correction(self, phi, B, tau):
        bound = float(self.config.extension_weight_bound)
        linear = torch.einsum('cf,ckf->ck', phi, self.theta)
        weights = bound * torch.tanh(linear / bound)
        correction = torch.einsum('chk,ck->ch', B, weights)
        rms = correction.square().mean(-1).clamp_min(1e-16).sqrt()
        factor = (float(self.config.extension_rms_bound) * tau / rms).clamp_max(1)
        return correction * factor[:, None]

    @torch.no_grad()
    def predict(self, phi, B, tau):
        """Return a physical-unit correction[C,H], with zero initial output."""
        phi, B, tau = map(self._tensor, (phi, B, tau))
        return self._correction(phi, B, tau.clamp_min(1e-8))

    def update(self, phi, B, remaining_residual, tau):
        """Learn truth - (issued backbone + issued budgeted adaptive response)."""
        phi, B, target, tau = map(self._tensor, (phi, B, remaining_residual, tau))
        tau = tau.clamp_min(1e-8)
        if phi.shape != (self.channels, 40) or B.shape != (self.channels, target.shape[-1], 6):
            raise ValueError('Invalid F10 extension maturity snapshot')
        with torch.enable_grad():
            self.theta.grad = None
            correction = self._correction(phi, B, tau)
            loss = ((correction - target).square().mean(-1) / tau.square()).sum()
            loss.backward()
        with torch.no_grad():
            gram = torch.bmm(B.transpose(1, 2), B) / B.shape[1]
            curvature = gram.abs().sum(-1).amax(-1) / tau.square()
            denominator = 2 * curvature * phi.square().sum(-1) + float(self.config.extension_ridge)
            gradient = self.theta.grad / denominator.clamp_min(1e-8)[:, None, None]
            gradient += float(self.config.extension_anchor) * self.theta
            self.theta.add_(gradient, alpha=-float(self.config.extension_step))
            self.theta.grad = None
            self.updates += 1
        return loss.detach() / self.channels

    def export(self):
        return {'theta': self.theta.detach().cpu().clone(), 'updates': self.updates}

    @torch.no_grad()
    def load(self, state):
        theta = self._tensor(state['theta'])
        if theta.shape != self.theta.shape:
            raise ValueError('F10 extension state dimensions do not match')
        self.theta.copy_(theta)
        self.updates = int(state['updates'])
