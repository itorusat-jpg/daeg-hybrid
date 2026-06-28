"""
daeg/core.py — DAEG PURE Production Core
Symmetry & Stability Edition

Pipeline per gradient tensor:
  Input → Phi-Pi Engine → Symmetry/Logic Membrane → State Selection
       → Meta-Auto-Tuner → Fisher/Rubber Damping → Memory Balance
       → Anti-Vanishing → Clip [-φ, φ] → Momentum → Weight Update
"""

import numpy as np
import torch
from daeg._constants import PHI, PHI_INV, PHI_SQ
from daeg.metrics import DAEGMetrics
from daeg.states import DAEGState
from daeg.memory import DAEGMemory
from daeg.oscillators import PhiOscillator
from daeg.logic import PhiLogic
from daeg.fisher import FisherMemory, ConsolidationState
from daeg.meta_tuner import MetaAutoTuner
from daeg.continuum import Continuum


class DAEGOptimizer:
    """
    DAEG PURE — bio-mimetic gradient modulator.

    Wraps any base optimizer (SGD recommended). Call modulate_gradient()
    on each parameter's .grad tensor before optimizer.step().

    Cognitive states (10):
        INIT, LEARN, CONF, PRIDE, OVER, UNCERT, FOOL, CURIOUS, SURPRISE, BALANCE

    Key validated mechanisms:
        R1  balance_factor capped at φ⁻¹ — prevents memory amplification runaway
        R2  g_total clipped to [−φ, φ]  — natural harmonic ceiling
        R3  dynamic Logic Membrane (loss/conf signal deltas, adaptive threshold 0.20)
        R4  warmup bypass: LEARN state for first φ⁻¹ fraction of total steps
        R5  confidence-scaled L2 penalty in PRIDE state
        R6  minimum state dwell-time of 2 steps
        Auto-Rubber  λ_rubber scales with relative h_rubber anomaly, not absolute
        γ_step       eta damped when MetaTuner fires discrete shifts
        Fisher       per-parameter λ_rubber scaled by Fisher importance [base, base·φ²]
    """

    def __init__(self, params: dict):
        mr  = params['meta_regulator']
        mp  = params['model_params']
        rp  = params['rubber_params']
        pp  = params['phi_pi_params']
        st  = params['states']
        mem = params['memory_system']
        tr  = params.get('training', {})

        # ── Core constants ────────────────────────────────────────────────────
        self.phi       = float(mr['phi'])
        self.phi_inv   = 1.0 / self.phi
        self.delta_max = float(mr['delta_max'])
        self.eta       = float(mr['eta'])
        self.T_p       = float(pp['T_p'])
        self.base_lr   = float(mp['base_lr'])

        self.v_thresh  = float(mp['vanishing_threshold'])
        self.mu        = float(mp['mu'])

        # ── Rubber base (auto-rubber reads this, MetaTuner writes lam_r) ─────
        self.lam_r      = float(rp['lambda_rubber'])
        self.lam_r_base = float(rp['lambda_rubber'])   # immutable origin for auto-rubber
        self.beta_r     = float(rp['beta'])
        self.h_rubber   = 0.0
        self._h_ema     = None   # initialised on first step

        # ── γ_step: damp eta when MetaTuner fires discrete jumps ─────────────
        self._h_step    = 0.0
        self._ema_step  = None
        self._lam_step  = 7.0
        self._beta_step = 0.95
        self._prev_eta  = self.eta

        # ── φ-weighted meta-regulator inputs ─────────────────────────────────
        raw = np.array([self.phi, 1.0, self.phi_inv, self.phi_inv**2, self.phi])
        self.weights = raw / raw.sum()

        # ── Sub-systems ───────────────────────────────────────────────────────
        self.metrics = DAEGMetrics(lambda_conf=float(mp['lambda_conf']))
        self.state_manager = DAEGState(
            theta_pride=float(st['theta_pride']),
            theta_fool=float(st['theta_fool']),
            epsilon_loss=float(st['epsilon_loss']),
        )
        self.memory     = DAEGMemory(params)
        self.oscillator = PhiOscillator(n_freqs=8, method='cantor')
        self.logic      = PhiLogic()

        tau_m = max(float(mem['tau_m']), 10.0)
        self.fisher        = FisherMemory(lambda_r_base=self.lam_r, tau_m=tau_m)
        self.consolidation = ConsolidationState(tau_m=tau_m)

        self.meta_tuner = MetaAutoTuner(
            init_lr=self.base_lr,
            init_eta=self.eta,
            init_T_p=self.T_p,
            init_lambda_r=self.lam_r,
            min_dwell=3,
        )
        self.continuum = Continuum()
        self.alpha = self.continuum.alpha
        self.beta  = self.continuum.beta

        # ── Step counters & history ───────────────────────────────────────────
        total_steps         = int(tr.get('total_steps', 0))
        self.warmup_steps   = int(np.floor(total_steps * self.phi_inv)) if total_steps > 0 else 0
        self.global_step    = 0

        self.prev_loss      = None
        self.prev_conf      = None
        self.prev_grad_norm = None
        self.prev_grads: dict = {}

        self._prev_state_consol = 'BALANCE'

        # ── Live observable metrics (read by dashboard / tests) ───────────────
        self.auto_lambda  = self.lam_r
        self.gamma_step   = 1.0
        self.balance_factor = 0.0

    # ── Phi-Pi Engine ─────────────────────────────────────────────────────────
    def _phi_pi(self, grad: torch.Tensor, t: float) -> torch.Tensor:
        """
        ΦΠ(g, t) = (g + g/φ) + (g + g·e^{i·2π·t/T_p})

        Converts gradient to complex, applies phi (spatial recursion) and pi
        (temporal oscillation), returns the magnitude — a real-valued tensor
        of the same shape as the input.
        """
        g_c     = grad.to(torch.complex64)
        phi_part = g_c + g_c / self.phi
        phase    = torch.tensor(np.exp(1j * 2 * np.pi * t / self.T_p), dtype=torch.complex64)
        pi_part  = g_c + g_c * phase
        return torch.abs(phi_part + pi_part)

    # ── Meta-regulator ────────────────────────────────────────────────────────
    def _meta_reg(self, conf: float, delta: float,
                  loss_d: float, conf_d: float, rhythm: float) -> float:
        """M_t = σ(w·[C, δ, ∂L/∂t, ∂C/∂t, R(t)])"""
        z = (self.weights[0] * conf +
             self.weights[1] * delta +
             self.weights[2] * loss_d +
             self.weights[3] * conf_d +
             self.weights[4] * rhythm)
        return float(1.0 / (1.0 + np.exp(-z)))

    # ── Auto-Rubber ───────────────────────────────────────────────────────────
    def _auto_rubber(self, grad_norm: float, compat: float, param_key: str) -> float:
        """
        Returns gamma_rubber for this parameter.

        Auto-rubber scales λ_rubber with the *relative* h_rubber anomaly:
            h_rel = h / (h + EMA(h))   ∈ [0, 1]
            λ_t   = λ_base × (1 + φ × h_rel) ∈ [λ_base, λ_base × φ²]

        Fisher protection layered on top:
            λ_fisher = fisher.get_lambda(param_key) ∈ [λ_base, λ_base × φ²]
            effective_λ = max(λ_t, λ_fisher) × (2 − compat)

        Result: only anomalous gradient spikes trigger strong damping.
        Critical Fisher parameters stay protected even without spikes.
        """
        ref = self.prev_grad_norm if self.prev_grad_norm is not None else grad_norm
        bend = (grad_norm - ref) ** 2
        self.h_rubber = self.beta_r * self.h_rubber + (1.0 - self.beta_r) * bend

        if self._h_ema is None:
            self._h_ema = max(self.h_rubber, 1e-9)
        self._h_ema = 0.95 * self._h_ema + 0.05 * self.h_rubber

        h_rel     = self.h_rubber / (self.h_rubber + self._h_ema + 1e-9)
        lam_auto  = self.lam_r_base * (1.0 + self.phi * h_rel)
        lam_fisher = self.fisher.get_lambda(param_key)
        eff_lam   = max(lam_auto, lam_fisher) * (2.0 - compat)
        gamma_r   = 1.0 / (1.0 + eff_lam * self.h_rubber)

        self.auto_lambda = lam_auto   # expose for dashboard
        return gamma_r

    # ── γ_step: eta damping on MetaTuner jumps ────────────────────────────────
    def _compute_gamma_step(self) -> float:
        """
        Dampen eta when the MetaTuner has fired a discrete jump.
        Uses the same relative-anomaly rubber pattern as auto-rubber.
        """
        delta_eta = (self.eta - self._prev_eta) ** 2
        self._h_step = self._beta_step * self._h_step + (1.0 - self._beta_step) * delta_eta

        if self._ema_step is None:
            self._ema_step = max(self._h_step, 1e-9)
        self._ema_step = 0.95 * self._ema_step + 0.05 * self._h_step

        h_rel = self._h_step / (self._h_step + self._ema_step + 1e-9)
        return 1.0 / (1.0 + self._lam_step * h_rel)

    # ── Main pipeline ─────────────────────────────────────────────────────────
    def modulate_gradient(
        self,
        gradient: torch.Tensor,
        probs: torch.Tensor,
        loss: float,
        rhythm: float,
        param_id: int,
    ) -> torch.Tensor:
        """
        Modulate a single parameter gradient through the full DAEG pipeline.

        Args:
            gradient:  param.grad (PyTorch tensor, any shape)
            probs:     batch-mean softmax probabilities (shape [N_classes])
            loss:      scalar loss value for this batch
            rhythm:    training progress ∈ (0, 1]
            param_id:  id(param) — unique integer key for momentum & Fisher

        Returns:
            Modulated gradient tensor (same shape as input).
        """
        self.global_step += 1
        param_key = str(param_id)

        # ── 1. Phi-Pi Engine ─────────────────────────────────────────────────
        working_grad = self._phi_pi(gradient, rhythm)
        grad_norm    = torch.norm(working_grad).item()

        # ── 2. Symmetry / Logic Membrane (R3 dynamic) ────────────────────────
        loss_d_logic = (loss - self.prev_loss) if self.prev_loss is not None else 0.0
        try:
            compat = self.logic.get_dynamic_compatibility(loss_d_logic, 0.0, rhythm)
        except Exception:
            compat = 0.2
        compat_threshold = 0.20

        # ── 3. State Selection (R4 warmup, R6 dwell) ─────────────────────────
        dom_freq, resonance = self.oscillator.get_current_state(rhythm, grad_norm)

        if self.global_step <= self.warmup_steps:
            self.state_manager.current_state = "LEARN"
        elif compat < compat_threshold:
            self.state_manager.current_state = "UNCERT"
        else:
            self.state_manager.update_state_by_frequency(dom_freq, resonance)

        state_mult = self.state_manager.get_state_multiplier()

        # ── 4. Meta-Auto-Tuner ───────────────────────────────────────────────
        tuner_adj = self.meta_tuner.step(self.state_manager.current_state, grad_norm, loss)
        if tuner_adj:
            self.eta     = tuner_adj['eta']
            self.T_p     = tuner_adj['T_p']
            self.lam_r   = tuner_adj['lambda_r']
            self.base_lr = tuner_adj['base_lr']

        gamma_step      = self._compute_gamma_step()
        self._prev_eta  = self.eta
        self.gamma_step = gamma_step
        eta_eff         = self.eta * gamma_step

        # ── 4b. Consolidation detection ──────────────────────────────────────
        state_changed = (self.state_manager.current_state != self._prev_state_consol)
        self._prev_state_consol = self.state_manager.current_state
        self.consolidation.update(grad_norm, state_changed)

        # ── 5. Fisher / Auto-Rubber Damping ──────────────────────────────────
        gamma_r = self._auto_rubber(grad_norm, compat, param_key)

        # ── 6. Bayesian Confidence ────────────────────────────────────────────
        conf  = float(self.metrics.get_bayesian_confidence(probs, grad_norm))
        delta = self.delta_max * (1.0 - conf)

        # ── 6b. Continuum (active/passive balance) ───────────────────────────
        self.alpha, self.beta = self.continuum.update(A=grad_norm, I=conf)

        # ── 7. Living Memory Balance (R1 capped) ─────────────────────────────
        self.memory.update_growth()
        balance = self.memory.calculate_balance(conf)
        self.balance_factor = balance

        loss_d = (loss - self.prev_loss) if self.prev_loss is not None else 0.0
        conf_d = (conf - self.prev_conf) if self.prev_conf is not None else 0.0

        # ── 8. Meta-Regulation → g_total ─────────────────────────────────────
        m_t       = self._meta_reg(conf, delta, loss_d, conf_d, rhythm)
        m_t_r     = gamma_r * m_t
        d_norm    = delta / (self.delta_max + 1e-9)
        g_delta   = 2.0 / (1.0 + np.exp(-3.0 * d_norm)) - 1.0
        g_meta    = g_delta * (1.0 + eta_eff * (m_t_r - 0.5))
        g_total   = g_meta * (1.0 + balance)

        # ── 8b. Continuum modulation (active/passive balance scales gradient) ─
        g_total   = g_total * (0.5 + self.continuum.alpha)

        # ── 9. Anti-Vanishing Guard ───────────────────────────────────────────
        raw_gn = torch.norm(gradient).item()
        if raw_gn < self.v_thresh:
            g_total *= self.v_thresh / (raw_gn + 1e-9)

        # ── 10. Clip to [−φ, φ] (R2) ─────────────────────────────────────────
        g_total = float(np.clip(g_total, -self.phi, self.phi))

        # ── 11. PRIDE confidence-scaled L2 (R5) ──────────────────────────────
        if self.state_manager.current_state == "PRIDE":
            gradient = gradient * (1.0 + self.phi_inv * conf)

        # ── 12. Consolidation penalty (Fisher elastic pull toward θ_A) ────────
        #    Applied via get_consolidation_penalty() in the training loop.
        #    The penalty is not inline here to keep gradient shapes explicit.

        # ── 13. Momentum ──────────────────────────────────────────────────────
        prev_grad     = self.prev_grads.get(param_id, torch.zeros_like(gradient))
        momentum_term = self.mu * prev_grad
        self.prev_grads[param_id] = gradient.detach().clone()

        # ── Persist step state ────────────────────────────────────────────────
        self.prev_loss      = loss
        self.prev_conf      = conf
        self.prev_grad_norm = grad_norm

        return (gradient * g_total * state_mult) + momentum_term

    # ── Fisher helpers ────────────────────────────────────────────────────────
    def get_consolidation_penalty(
        self, param_key: str, weight_tensor: torch.Tensor
    ) -> 'torch.Tensor | None':
        """
        Returns φ⁻¹·F_i·(θ − θ_A) as a gradient correction tensor,
        or None when consolidation is inactive or no snapshot exists.

        Training loop usage:
            penalty = daeg.get_consolidation_penalty(str(id(p)), p.data)
            if penalty is not None:
                p.grad = p.grad + penalty
        """
        if not (self.consolidation.is_active and self.fisher.has_snapshot):
            return None
        w_np  = weight_tensor.detach().cpu().numpy()
        pen   = self.fisher.get_penalty(str(id(weight_tensor)), w_np)
        return torch.tensor(
            pen, dtype=weight_tensor.dtype, device=weight_tensor.device
        ).reshape(weight_tensor.shape)

    def accumulate_fisher(self, grads_dict: dict) -> None:
        """Accumulate squared gradients for Fisher estimation (call per batch, Task A)."""
        self.fisher.accumulate(grads_dict)

    def finalise_task(self, weights_dict: dict) -> None:
        """Finalise Fisher, snapshot θ_A, reset accumulation buffers (call after Task A)."""
        self.fisher.finalise()
        self.fisher.snapshot_weights(weights_dict)
        self.fisher.reset_accumulation()
