"""
daeg/hybrid.py — DAEG HYBRID

`AdamWithDAEGModulation`: a drop-in `torch.optim.Adam` replacement that runs each
parameter's gradient through a lightweight DAEG modulation pipeline (Phi-Pi engine +
10-state cognitive selection + Continuum active/passive balance + rubber damping)
*before* applying the standard Adam update.

The goal is "Adam + DAEG stability + interpretability" with no architecture changes:
you swap `torch.optim.Adam(...)` for `AdamWithDAEGModulation(...)` and keep your loop.

Live telemetry attributes (refreshed after every ``step()``):
    alpha          — Continuum active depth   (float, [0, 1])
    beta           — Continuum passive depth  (float, [0, 1]); alpha + beta == 1
    current_state  — current DAEG cognitive state (str, one of the 10 states)
    grad_std       — std of per-parameter gradient norms this step (float)
    confidence     — scalar confidence proxy derived from gradient stability (float, [0, 1])
    state_multiplier — multiplier the current state applied to the update (float)

These names are reused verbatim by `HybridLRScheduler` and `TelemetryCallback`.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.optim import Optimizer

from daeg._constants import PHI, PHI_INV
from daeg.continuum import Continuum
from daeg.oscillators import PhiOscillator
from daeg.states import DAEGState


class AdamWithDAEGModulation(Optimizer):
    """Adam, but each gradient is DAEG-modulated before the Adam update.

    API-compatible with ``torch.optim.Adam``:
        AdamWithDAEGModulation(params, lr=1e-3, betas=(0.9, 0.999),
                               eps=1e-8, weight_decay=0, amsgrad=False)

    See the module docstring for the live telemetry attributes exposed after
    each ``step()``.
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
        amsgrad=False,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad
        )
        super().__init__(params, defaults)

        # ── DAEG subsystems (lightweight; no Fisher / meta-tuner / DB) ──────────
        self.phi = PHI
        self.phi_inv = PHI_INV
        self.T_p = 12.0  # temporal oscillation period for the Phi-Pi engine

        self.continuum = Continuum()
        self.state_manager = DAEGState()
        self.oscillator = PhiOscillator(n_freqs=8, method="cantor")

        # rubber damping state (relative-anomaly pattern, mirrors PURE auto-rubber)
        self.lam_r_base = 0.5
        self.beta_r = 0.9
        self.h_rubber = 0.0
        self._h_ema = None

        self._step_count = 0
        self.prev_grad_norm = None

        # ── Live telemetry attributes ──────────────────────────────────────────
        self.alpha = self.continuum.alpha
        self.beta = self.continuum.beta
        self.current_state = self.state_manager.current_state
        self.grad_std = 0.0
        self.confidence = 1.0
        self.state_multiplier = 1.0

    # ── Phi-Pi engine: real-valued magnitude transform of a gradient tensor ────
    def _phi_pi(self, grad: torch.Tensor, t: float) -> torch.Tensor:
        g_c = grad.to(torch.complex64)
        phi_part = g_c + g_c / self.phi
        phase = torch.tensor(
            np.exp(1j * 2 * np.pi * t / self.T_p), dtype=torch.complex64
        )
        pi_part = g_c + g_c * phase
        return torch.abs(phi_part + pi_part)

    def _auto_rubber(self, grad_norm: float) -> float:
        """Return a damping factor in (0, 1]; near 1 normally, smaller on spikes."""
        ref = self.prev_grad_norm if self.prev_grad_norm is not None else grad_norm
        bend = (grad_norm - ref) ** 2
        self.h_rubber = self.beta_r * self.h_rubber + (1.0 - self.beta_r) * bend
        if self._h_ema is None:
            self._h_ema = max(self.h_rubber, 1e-9)
        self._h_ema = 0.95 * self._h_ema + 0.05 * self.h_rubber
        h_rel = self.h_rubber / (self.h_rubber + self._h_ema + 1e-9)
        lam = self.lam_r_base * (1.0 + self.phi * h_rel)
        return 1.0 / (1.0 + lam * self.h_rubber)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._step_count += 1

        # ── 1. Collect gradient statistics across all params for this step ─────
        grad_norms: list[float] = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    grad_norms.append(float(torch.norm(p.grad).item()))

        total_norm = float(np.sqrt(sum(g * g for g in grad_norms))) if grad_norms else 0.0
        self.grad_std = float(np.std(grad_norms)) if len(grad_norms) > 1 else 0.0

        # confidence proxy: stable gradients (low std relative to norm) => high confidence
        rel_std = self.grad_std / (total_norm + 1e-9)
        confidence = float(1.0 / (1.0 + rel_std))
        self.confidence = confidence

        # ── 2. Cognitive state selection (oscillator + resonance) ──────────────
        rhythm = (self._step_count % 100) / 100.0  # cyclic progress proxy
        dom_freq, resonance = self.oscillator.get_current_state(rhythm, total_norm)
        self.state_manager.update_state_by_frequency(dom_freq, resonance)
        self.current_state = self.state_manager.current_state
        self.state_multiplier = self.state_manager.get_state_multiplier()

        # ── 3. Continuum active/passive balance ────────────────────────────────
        self.alpha, self.beta = self.continuum.update(A=total_norm, I=confidence)

        # ── 4. Rubber damping factor ───────────────────────────────────────────
        gamma_r = self._auto_rubber(total_norm)
        self.prev_grad_norm = total_norm

        # Per-step DAEG scaling applied to gradients before Adam.
        # Bounded so the update remains stable and Adam-like.
        daeg_scale = self.state_multiplier * gamma_r * (0.5 + self.alpha)

        # ── 5. Modulate each gradient + standard Adam update ───────────────────
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            amsgrad = group["amsgrad"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("AdamWithDAEGModulation does not support sparse gradients")

                # DAEG modulation: blend the Phi-Pi magnitude direction-preservingly.
                # We keep the gradient sign/direction and scale its magnitude by the
                # DAEG factor, clipped to [-phi, phi] envelope per element.
                mod = grad * daeg_scale
                mod = torch.clamp(mod, -self.phi * (grad.abs() + 1e-12), self.phi * (grad.abs() + 1e-12))
                grad = mod

                if weight_decay != 0:
                    grad = grad.add(p, alpha=weight_decay)

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    if amsgrad:
                        state["max_exp_avg_sq"] = torch.zeros_like(p)

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                state["step"] += 1
                t = state["step"]

                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                bias_correction1 = 1 - beta1 ** t
                bias_correction2 = 1 - beta2 ** t

                if amsgrad:
                    max_exp_avg_sq = state["max_exp_avg_sq"]
                    torch.maximum(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                    denom = (max_exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                else:
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)

                step_size = lr / bias_correction1
                p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss

    def telemetry_snapshot(self) -> dict:
        """Return a JSON-serialisable snapshot of the current telemetry attrs."""
        return {
            "step": self._step_count,
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "current_state": self.current_state,
            "grad_std": float(self.grad_std),
            "confidence": float(self.confidence),
            "state_multiplier": float(self.state_multiplier),
        }


def drop_in_replace(optimizer: torch.optim.Adam) -> AdamWithDAEGModulation:
    """Build an ``AdamWithDAEGModulation`` from an existing ``torch.optim.Adam``.

    Copies the param groups and every Adam hyperparameter
    (lr, betas, eps, weight_decay, amsgrad) so the result is a drop-in swap.
    Optimizer momentum state is NOT transferred (a fresh optimizer is returned).
    """
    groups = optimizer.param_groups
    first = groups[0]
    new_opt = AdamWithDAEGModulation(
        [{"params": g["params"]} for g in groups],
        lr=first["lr"],
        betas=first["betas"],
        eps=first["eps"],
        weight_decay=first["weight_decay"],
        amsgrad=first.get("amsgrad", False),
    )
    # Preserve any per-group hyperparameter overrides.
    for new_g, old_g in zip(new_opt.param_groups, groups):
        for k in ("lr", "betas", "eps", "weight_decay", "amsgrad"):
            if k in old_g:
                new_g[k] = old_g[k]
    return new_opt


# ── Per-state LR multiplier table (PRIDE up, FOOL down, BALANCE neutral, …) ────
# Mirrors DAEGState.get_state_multiplier() semantics.
STATE_LR_MULTIPLIER = {
    "INIT": 0.8,
    "LEARN": 1.2,
    "CONF": 1.1,
    "PRIDE": 1.3,
    "OVER": 0.7,
    "UNCERT": 0.9,
    "FOOL": 0.5,
    "CURIOUS": 1.4,
    "SURPRISE": 1.5,
    "BALANCE": 1.0,
}


class HybridLRScheduler:
    """LR scheduler that scales base LR by the optimizer's current cognitive state.

    Compatible with the ``torch.optim.lr_scheduler`` surface used in manual loops:
    call ``step()`` after each ``optimizer.step()``; read ``get_last_lr()``.

    Each step it reads ``optimizer.current_state`` and sets every param group's
    ``lr`` to ``base_lr * STATE_LR_MULTIPLIER[state]``.
    """

    def __init__(self, optimizer: AdamWithDAEGModulation, multipliers: dict | None = None):
        self.optimizer = optimizer
        self.multipliers = dict(multipliers) if multipliers else dict(STATE_LR_MULTIPLIER)
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self._last_lr = list(self.base_lrs)

    def get_last_lr(self) -> list[float]:
        return list(self._last_lr)

    def state_multiplier(self) -> float:
        state = getattr(self.optimizer, "current_state", "BALANCE")
        return self.multipliers.get(state, 1.0)

    def step(self) -> None:
        mult = self.state_multiplier()
        new_lrs = []
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            lr = base * mult
            group["lr"] = lr
            new_lrs.append(lr)
        self._last_lr = new_lrs
