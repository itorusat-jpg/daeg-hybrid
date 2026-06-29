"""
daeg/fisher.py

Fisher Information Memory — Task 4: Anti-Forgetting Mechanism

Implements:
  1. FisherMemory       — accumulates diagonal Fisher information per parameter
                         across a task, normalises it, and stores a weight snapshot.
  2. ConsolidationState — tracks whether the system is in a consolidation phase
                         triggered by task boundary detection.

Bio-mimetic rationale:
  The Fisher information matrix diagonal F_i ≈ E[(∂L/∂θ_i)²] measures how
  sensitive the loss is to changes in parameter θ_i. Parameters with high
  Fisher information are critical for the current task — like synaptic weights
  that encode important memories in biological neural systems.

  The golden ratio enters in two places:
    1. lambda_r scaling: lambda_r_i = lambda_base * (1 + φ * F_norm_i)
       When F_norm_i=1: lambda_r_i = lambda_base * φ²  (next Fibonacci power)
    2. Consolidation penalty weight: φ⁻¹ * F_i * (θ - θ_A)
       φ⁻¹ ≈ 0.618 provides a "gentle pull" — not a hard constraint.

  The consolidation window N = ⌊tau_m × φ⁻¹⌋ steps uses the same tau_m
  as the Living Memory system, maintaining temporal coherence across modules.
"""
import numpy as np

PHI     = 1.61803398875
PHI_INV = 1.0 / PHI
PHI_SQ  = PHI ** 2          # ≈ 2.618 — max lambda_r multiplier


class FisherMemory:
    """
    Diagonal Fisher Information accumulator.

    Usage:
        fisher = FisherMemory()

        # During Task A final epoch — accumulate squared gradients:
        for batch in task_A_data:
            grads = compute_gradients(batch)
            fisher.accumulate(grads_dict)   # dict: param_key -> flat_grad_array

        # After Task A training:
        fisher.finalise()                   # normalise + snapshot weights
        fisher.snapshot_weights(params)     # store θ_A

        # During Task B training — get per-param lambda_r:
        lam_i = fisher.get_lambda(param_key, lambda_r_base)
        penalty = fisher.get_penalty(param_key, current_weight)
    """

    def __init__(self, lambda_r_base=1.0, tau_m=100):
        self.lambda_r_base  = float(lambda_r_base)
        self.tau_m          = max(float(tau_m), 10.0)
        self.n_consolidate  = int(np.floor(self.tau_m * PHI_INV))

        # Accumulated squared gradients per param key (running sum)
        self._accum:   dict[str, np.ndarray] = {}
        self._n_accum: int = 0

        # Normalised Fisher (0–1 range) — computed in finalise()
        self.fisher_norm: dict[str, float] = {}

        # Task A weight snapshot θ_A
        self.theta_A: dict[str, np.ndarray] = {}

        # Whether a task snapshot exists
        self.has_snapshot: bool = False

    # ── Accumulation ──────────────────────────────────────────────────────────
    def accumulate(self, grads: dict):
        """
        Accumulate squared gradients over one batch.
        grads: {param_key: flat_numpy_array_of_gradients}
        Call once per batch during the final N epochs of a task.
        """
        for key, g in grads.items():
            g_flat = np.asarray(g, dtype=np.float64).ravel()
            if key not in self._accum:
                self._accum[key] = np.zeros_like(g_flat)
            self._accum[key] += g_flat ** 2
        self._n_accum += 1

    def finalise(self):
        """
        Normalise accumulated Fisher to [0,1] range per parameter.
        Call after the final accumulation batch, before snapshot_weights().
        """
        if self._n_accum == 0:
            return
        for key in self._accum:
            # Divide by count → expected squared gradient
            f_raw = self._accum[key] / self._n_accum
            # Reduce to scalar: L2 norm of Fisher vector (single value per param tensor)
            f_scalar = float(np.sqrt(np.mean(f_raw ** 2)))
            self.fisher_norm[key] = f_scalar

        # Global normalisation to [0, 1] across all params
        if self.fisher_norm:
            f_max = max(self.fisher_norm.values()) + 1e-9
            for key in self.fisher_norm:
                self.fisher_norm[key] /= f_max

    def snapshot_weights(self, params: dict):
        """
        Store θ_A: the parameter values at the end of Task A.
        params: {param_key: numpy_array}
        """
        self.theta_A = {k: v.copy() for k, v in params.items()}
        self.has_snapshot = True

    def reset_accumulation(self):
        """Clear accumulation buffers for a new task (but keep Fisher + snapshot)."""
        self._accum   = {}
        self._n_accum = 0

    # ── Query ─────────────────────────────────────────────────────────────────
    def get_lambda(self, param_key: str) -> float:
        """
        Returns the Fisher-weighted lambda_r for this parameter.

        lambda_r_i = lambda_r_base × (1 + φ × F_norm_i)

        Range: [lambda_r_base, lambda_r_base × φ²]
          F=0 → standard rubber, unprotected parameter
          F=1 → φ² amplified rubber, strongly protected parameter
        """
        if not self.has_snapshot:
            return self.lambda_r_base
        f = self.fisher_norm.get(param_key, 0.0)
        return self.lambda_r_base * (1.0 + PHI * f)

    def get_penalty(self, param_key: str, theta_current: np.ndarray) -> np.ndarray:
        """
        Returns the consolidation pull toward θ_A for this parameter.

        penalty = φ⁻¹ × F_norm_i × (θ_i − θ_A_i)

        This is added to the gradient (not the loss) — a gradient-space
        elastic pull toward Task A weights, scaled by Fisher importance.
        φ⁻¹ ≈ 0.618 keeps the pull gentle and phi-harmonic.

        Returns zeros if no snapshot exists or param not found.
        """
        if not self.has_snapshot or param_key not in self.theta_A:
            return np.zeros_like(theta_current)
        f    = self.fisher_norm.get(param_key, 0.0)
        diff = (theta_current - self.theta_A[param_key]).ravel()
        return (PHI_INV * f * diff).reshape(theta_current.shape)

    def get_protection_summary(self) -> dict:
        """Returns a summary of Fisher protection levels for logging."""
        if not self.fisher_norm:
            return {}
        vals = list(self.fisher_norm.values())
        return {
            'n_params':       len(vals),
            'f_mean':         float(np.mean(vals)),
            'f_max':          float(np.max(vals)),
            'high_prot_pct':  float(np.mean(np.array(vals) > 0.5) * 100),
            'lambda_r_range': (self.lambda_r_base,
                               float(self.lambda_r_base * PHI_SQ)),
        }


class ConsolidationState:
    """
    Tracks whether the system is in an active consolidation phase.

    Task boundary detection (from Stage 5 observations):
      - grad_norm_spike: rolling_mean × φ > current → boundary likely
      - rapid_transition: state changed in last 2 steps → boundary

    Consolidation phase:
      - Active for N_consolidate = ⌊tau_m × φ⁻¹⌋ steps
      - During phase: FisherMemory.get_penalty() is added to gradient
      - After phase: returns to normal operation, lambda_r stays elevated
    """

    def __init__(self, tau_m: float = 100.0):
        self.n_consolidate    = int(np.floor(max(tau_m, 10.0) * PHI_INV))
        self._active          = False
        self._steps_remaining = 0
        self._rolling_gn      = 0.0   # EMA of grad_norm
        self._boundary_count  = 0     # consecutive boundary signals
        self._boundary_thresh = 2     # need 2 consecutive signals to trigger

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def steps_remaining(self) -> int:
        return self._steps_remaining

    def update(self, grad_norm: float, state_changed: bool) -> bool:
        """
        Call once per step. Returns True if consolidation was just triggered.

        grad_norm:     current batch gradient L2 norm
        state_changed: whether the state machine transitioned this step
        """
        # Update rolling mean (EMA with phi_inv decay — consistent with rubber)
        self._rolling_gn = (PHI_INV * self._rolling_gn
                            + (1.0 - PHI_INV) * grad_norm)

        triggered = False

        if self._active:
            self._steps_remaining -= 1
            if self._steps_remaining <= 0:
                self._active = False
        else:
            # Boundary detection: grad_norm spike OR rapid state transition
            gn_spike = (self._rolling_gn > 1e-6 and
                        grad_norm > PHI * self._rolling_gn)
            boundary_signal = gn_spike or state_changed

            if boundary_signal:
                self._boundary_count += 1
            else:
                self._boundary_count = max(0, self._boundary_count - 1)

            if self._boundary_count >= self._boundary_thresh:
                self._active          = True
                self._steps_remaining = self.n_consolidate
                self._boundary_count  = 0
                triggered             = True

        return triggered

    def get_status(self) -> dict:
        return {
            'consolidation_active':   self._active,
            'steps_remaining':        self._steps_remaining,
            'n_consolidate':          self.n_consolidate,
            'rolling_gn':             round(self._rolling_gn, 6),
            'boundary_count':         self._boundary_count,
        }
