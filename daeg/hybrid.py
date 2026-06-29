"""
daeg/hybrid.py — DAEG HYBRID

`AdamWithDAEGModulation`: a drop-in `torch.optim.Adam` replacement implementing
the EXACT update rule:

    W = W - lr * g_daeg * m / (sqrt(v) + eps)

where ``m``/``v`` are the standard Adam bias-corrected first/second moment
estimates (unchanged Adam math), and ``g_daeg`` is a single scalar (per
optimizer.step(), shared across all parameters) damping multiplier computed
from the DAEG pipeline (Phi-Pi engine + 10-state cognitive selection +
Continuum active/passive balance + rubber damping).

g_daeg CONTRACT (must hold exactly):
    - range: strictly (0, 1] — g_daeg is a pure damping factor.
    - DAEG can only RESTRAIN Adam, never amplify it. No values > 1.0 ever.
    - g_daeg == 1.0  =>  pure, unmodified Adam (neutral / BALANCE-like state).
    - g_daeg -> 0    =>  maximum restraint (FOOL state / high uncertainty).

The goal is "Adam + DAEG stability + interpretability" with no architecture
changes: you swap `torch.optim.Adam(...)` for `AdamWithDAEGModulation(...)`
and keep your loop.

VISIBILITY CONTRACT:
    The 10-state cognitive machinery runs INSIDE the optimizer every step but
    is invisible to the caller by default — `step()` takes no state-related
    arguments and does not print/return state info. State/alpha/beta/confidence
    are exposed ONLY via:
        (a) the optional `TelemetryCallback` (the sanctioned read path), or
        (b) `debug=True` at construction time, which logs state info at
            DEBUG level via the standard `logging` module.
    The live attributes below still exist on the instance (so TelemetryCallback
    can read them) but are not surfaced through the step() return value.

Live telemetry attributes (refreshed after every ``step()``):
    alpha          — Continuum active depth   (float, [0, 1])
    beta           — Continuum passive depth  (float, [0, 1]); alpha + beta == 1
    current_state  — current DAEG cognitive state (str, one of the 10 states)
    grad_std       — std of per-parameter gradient norms this step (float)
    confidence     — scalar confidence proxy derived from gradient stability (float, [0, 1])
    g_daeg         — the damping scalar actually applied this step (float, (0, 1])

These names are reused verbatim by `HybridLRScheduler` and `TelemetryCallback`.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import torch
from torch.optim import Optimizer

from daeg._constants import PHI, PHI_INV
from daeg.continuum import Continuum
from daeg.oscillators import PhiOscillator
from daeg.states import DAEGState
from daeg.meta_tuner import MetaAutoTuner

logger = logging.getLogger(__name__)

# ── Per-state damping table for g_daeg ──────────────────────────────────────
# IMPORTANT: every value is in (0, 1] — DAEG only restrains Adam, never
# amplifies it. This intentionally differs from DAEGState.get_state_multiplier()
# (PURE's table, which has multipliers > 1.0 for PRIDE/CURIOUS/SURPRISE) because
# in HYBRID the *only* lever exposed to the Adam update is a damping factor.
# BALANCE == 1.0 exactly (neutral state == unmodified Adam). FOOL is the floor.
STATE_DAMPING = {
    "INIT": 0.85,
    "LEARN": 0.95,
    "CONF": 0.97,
    "PRIDE": 0.90,     # confident overreach restrained, not amplified
    "OVER": 0.60,
    "UNCERT": 0.75,
    "FOOL": 0.15,      # maximum restraint
    "CURIOUS": 0.92,
    "SURPRISE": 0.55,
    "BALANCE": 1.0,    # neutral: g_daeg == 1.0 => pure Adam
}


class AdamWithDAEGModulation(Optimizer):
    """Adam, with a single scalar DAEG damping factor ``g_daeg`` inserted into
    the final update step:

        W = W - lr * g_daeg * m / (sqrt(v) + eps)

    API-compatible with ``torch.optim.Adam``:
        AdamWithDAEGModulation(params, lr=1e-3, betas=(0.9, 0.999),
                               eps=1e-8, weight_decay=0, amsgrad=False, debug=False)

    See the module docstring for the ``g_daeg`` contract and the live
    telemetry attributes exposed after each ``step()``.
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
        amsgrad=False,
        grad_clip=None,
        use_meta_tuner: bool = False,
        debug=False,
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

        self.debug = debug
        self.grad_clip = grad_clip

        if use_meta_tuner:
            self.meta_tuner = MetaAutoTuner(
                init_lr=lr,
                init_eta=0.5,
                init_T_p=12.0,
                init_lambda_r=1.0,
                min_dwell=3,
            )
        else:
            self.meta_tuner = None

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

        # Test/debug-only override: when set, step() uses this value for
        # g_daeg instead of computing it, so the g_daeg==1.0 == pure-Adam
        # equivalence can be tested deterministically (bypasses the DAEG
        # pipeline's natural drift away from 1.0). None => normal behaviour.
        self._force_g_daeg: float | None = None

        # ── Live telemetry attributes (read via TelemetryCallback / debug=True) ─
        self.alpha = self.continuum.alpha
        self.beta = self.continuum.beta
        self.current_state = self.state_manager.current_state
        self.grad_std = 0.0
        self.confidence = 1.0
        self.g_daeg = 1.0  # neutral until the first step() runs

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

    def compute_g_daeg(self, grad_norms: list, loss_val: float) -> float:
        """
        Вычислить скаляр демпфирования g_daeg на основе градиентных норм и loss.

        Pipeline: grad norms -> grad_std/confidence -> cognitive state
        (oscillator + resonance) -> state_damp -> Continuum active/passive
        balance -> rubber damping -> g_daeg.

        Updates the live telemetry attributes (grad_std, confidence,
        current_state, alpha, beta) exactly as step() previously did inline.

        Returns:
            float strictly in (0, 1] -- DAEG can only restrain Adam, never
            amplify it.
        """
        total_norm = float(np.sqrt(sum(g * g for g in grad_norms))) if grad_norms else 0.0
        self.grad_std = float(np.std(grad_norms)) if len(grad_norms) > 1 else 0.0

        # confidence proxy: stable gradients (low std relative to norm) => high confidence
        rel_std = self.grad_std / (total_norm + 1e-9)
        confidence = float(1.0 / (1.0 + rel_std))
        self.confidence = confidence

        # ── Cognitive state selection (oscillator + resonance) ──────────────────
        rhythm = (self._step_count % 100) / 100.0  # cyclic progress proxy
        dom_freq, resonance = self.oscillator.get_current_state(rhythm, total_norm)
        self.state_manager.update_state_by_frequency(dom_freq, resonance)
        self.current_state = self.state_manager.current_state

        # ── Continuum active/passive balance ─────────────────────────────────────
        self.alpha, self.beta = self.continuum.update(A=total_norm, I=confidence)

        # ── g_daeg combines (a) the per-state damping table, (b) the rubber
        # damping factor, and (c) self.continuum.alpha (the Continuum's active
        # depth) -- used HERE, explicitly, as a direct multiplicative term.
        state_damp = STATE_DAMPING.get(self.current_state, 1.0)
        gamma_r = self._auto_rubber(total_norm)

        # self.continuum.alpha (active depth, in [0, 1]) is used directly as a
        # damping factor: low active depth (system mostly passive/accumulating)
        # restrains the update further; alpha == 1 leaves this term at 1.0.
        continuum_term = self.continuum.alpha

        raw = state_damp * gamma_r * continuum_term

        # Hard contract: g_daeg in strictly (0, 1]. Clip the ceiling (DAEG never
        # amplifies) and floor it just above 0 (never fully zero / never negative).
        g_daeg = float(min(raw, 1.0))
        g_daeg = max(g_daeg, 1e-6)

        self.prev_grad_norm = total_norm

        if self.meta_tuner is not None:
            current_state = getattr(self, 'current_state', 'BALANCE')
            grad_std_val  = float(np.std(grad_norms)) if len(grad_norms) > 1 else 0.0
            tuner_adj = self.meta_tuner.step(current_state, grad_std_val, loss_val)
            if tuner_adj and 'base_lr' in tuner_adj:
                new_lr = tuner_adj['base_lr']
                for group in self.param_groups:
                    group['lr'] = new_lr

        return g_daeg

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._step_count += 1

        # ── 0. Optional gradient clipping (applied before any DAEG statistics) ──
        if self.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(
                [p for g in self.param_groups for p in g["params"] if p.grad is not None],
                self.grad_clip,
            )

        # ── 1. Collect gradient statistics across all params for this step ─────
        grad_norms: list[float] = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    grad_norms.append(float(torch.norm(p.grad).item()))

        loss_val = float(loss) if loss is not None else 0.0

        # ── 2-4. g_daeg: single scalar damping multiplier for this step ─────────
        # Runs every step but is NOT returned/printed -- invisible by default.
        # Read it via TelemetryCallback, or pass debug=True for DEBUG-level logs.
        computed_g_daeg = self.compute_g_daeg(grad_norms, loss_val)
        if self._force_g_daeg is not None:
            self.g_daeg = float(self._force_g_daeg)
        else:
            self.g_daeg = computed_g_daeg

        if self.debug:
            logger.debug(
                "DAEG step=%d state=%s alpha=%.4f beta=%.4f confidence=%.4f "
                "g_daeg=%.6f",
                self._step_count, self.current_state, self.alpha, self.beta,
                self.confidence, self.g_daeg,
            )

        # ── 5. Standard Adam moments, then apply the exact update rule:
        #        W = W - lr * g_daeg * m / (sqrt(v) + eps)
        #      g_daeg is the SAME scalar for every parameter this step.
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

                # Standard Adam moment updates (m, v) -- unchanged.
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

                # W = W - lr * g_daeg * m / (sqrt(v) + eps)
                # (m here is the bias-corrected exp_avg via step_size; g_daeg is
                # the single scalar computed once above for this whole step.)
                step_size = lr / bias_correction1
                p.addcdiv_(exp_avg, denom, value=-step_size * self.g_daeg)

        return loss

    def warm_restart(self):
        """
        Сбросить Adam моменты (exp_avg, exp_avg_sq) для всех параметров.
        DAEG внутреннее состояние (осциллятор, память, состояние) НЕ сбрасывать.
        """
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                if 'exp_avg' in state:
                    state['exp_avg'].zero_()
                if 'exp_avg_sq' in state:
                    state['exp_avg_sq'].zero_()

    @property
    def meta_tuner_info(self) -> dict:
        """Текущие параметры MetaAutoTuner или пустой dict если отключён."""
        if self.meta_tuner is None:
            return {}
        return self.meta_tuner.get_params()

    def telemetry_snapshot(self) -> dict:
        """Return a JSON-serialisable snapshot of the current telemetry attrs.

        This is the sanctioned way to read DAEG internal state from outside
        the optimizer (alongside TelemetryCallback) -- step() itself never
        returns this information.
        """
        return {
            "step": self._step_count,
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "current_state": self.current_state,
            "grad_std": float(self.grad_std),
            "confidence": float(self.confidence),
            "g_daeg": float(self.g_daeg),
        }


def drop_in_replace(optimizer: torch.optim.Adam, debug: bool = False) -> AdamWithDAEGModulation:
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
        debug=debug,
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
