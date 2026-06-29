"""
daeg/meta_tuner.py

Meta-Auto-Tuner — Task 3: Self-Regulating Hyperparameter Adjustment

The tuner observes the DAEG state machine and adjusts three parameters
in real time:
    base_lr   — learning rate fed to the base SGD step
    eta       — meta-regulator sensitivity (amplifies g_meta deviation)
    T_p       — phi-pi operator period (controls oscillation rhythm)

Additionally it can adjust:
    lambda_r  — rubber damping strength (raised in SURPRISE, lowered in FOOL)

Bio-mimetic rationale:
  A biological learning system does not use a fixed learning rate schedule.
  It accelerates when curious, slows when uncertain, resets tempo when stuck,
  and strengthens its shock-absorber when signals are violent.

  Every adjustment is φ-harmonic:
    - Increases: multiply by φ or φ²   (expand into next Fibonacci scale)
    - Decreases: multiply by φ⁻¹       (contract back one Fibonacci scale)
    - Additive shifts: ±φ⁻² ≈ ±0.382  (the smaller Fibonacci complement)

  The tuner is conservative:
    1. A state must be held for min_dwell steps before tuning fires
    2. After any adjustment, cooldown = ⌈φ²⌉ = 3 steps before next tuning
    3. All parameters are hard-clamped to safe intervals after adjustment

State → adjustment mapping:
  UNCERT   → T_p *= φ⁻¹  and  eta += φ⁻²     (escape: new rhythm + more sensitivity)
  SURPRISE → lambda_r *= φ                     (absorb variance: stronger rubber)
  PRIDE    → base_lr *= φ⁻¹                   (reduce step: don't overfit confidence)
  FOOL     → base_lr *= φ                     (escape low-grad: bigger step)
  INIT     → T_p *= φ                         (slow oscillation: consolidate)
  CURIOUS  → eta -= φ⁻²                       (gentle brake on exploration)
  LEARN    → (no change — warmup is handled by R4)
  BALANCE  → (no change — equilibrium)
  CONF     → (no change — healthy confidence)
  OVER     → base_lr *= φ⁻¹  and  eta *= φ⁻¹  (double brake: overexcited)
"""
import numpy as np

PHI     = 1.61803398875
PHI_INV = 1.0 / PHI
PHI_SQ  = PHI ** 2
PHI_INV2 = PHI_INV ** 2    # ≈ 0.382 — additive shift unit

# Safe parameter intervals
LR_BOUNDS     = (1e-5,   1e-2)
ETA_BOUNDS    = (1e-2,   2.0)
TP_BOUNDS     = (1.0,    1000.0)
LAMBDA_BOUNDS = (0.1,    PHI_SQ)   # [0.1, 2.618]


def _clamp(val, lo, hi):
    return max(lo, min(hi, val))


class MetaAutoTuner:
    """
    Phi-harmonic hyperparameter self-regulator.

    Usage:
        tuner = MetaAutoTuner(init_lr=0.001, init_eta=0.5, init_T_p=100.0)

        # Each call to modulate_gradient, after state is determined:
        adjustments = tuner.step(current_state, grad_norm, loss)
        if adjustments:
            daeg.eta    = adjustments['eta']
            daeg.T_p    = adjustments['T_p']
            optimizer_lr = adjustments['base_lr']
            daeg.lambda_r = adjustments['lambda_r']
    """

    def __init__(self,
                 init_lr:      float = 0.001,
                 init_eta:     float = 0.5,
                 init_T_p:     float = 100.0,
                 init_lambda_r: float = 1.0,
                 min_dwell:    int   = 3,
                 verbose:      bool  = False):

        # Current parameter values
        self.base_lr    = float(init_lr)
        self.eta        = float(init_eta)
        self.T_p        = float(init_T_p)
        self.lambda_r   = float(init_lambda_r)

        # History
        self.min_dwell      = int(min_dwell)
        self._cooldown      = int(np.ceil(PHI_SQ))   # 3 steps
        self._cooldown_left = 0
        self._state_dwell   = 0          # consecutive steps in current state
        self._last_state    = None
        self._tune_history  = []         # list of (step, state, {adjustments})
        self._step          = 0
        self.verbose        = verbose

        # Rolling loss EMA for trend detection
        self._loss_ema     = None
        self._loss_ema_alpha = PHI_INV2  # ≈ 0.382 fast-ish EMA

    # ── Public API ────────────────────────────────────────────────────────────
    def step(self, state: str, grad_norm: float, loss: float) -> dict | None:
        """
        Observe current state and potentially adjust parameters.

        Returns a dict with updated values if an adjustment was made,
        or None if no adjustment fired.

        Caller is responsible for propagating returned values into the optimiser.
        """
        self._step += 1

        # Loss EMA update
        if self._loss_ema is None:
            self._loss_ema = loss
        else:
            self._loss_ema = (self._loss_ema_alpha * loss
                              + (1.0 - self._loss_ema_alpha) * self._loss_ema)

        # State dwell counter
        if state == self._last_state:
            self._state_dwell += 1
        else:
            self._state_dwell = 1
            self._last_state  = state

        # Cooldown tick
        if self._cooldown_left > 0:
            self._cooldown_left -= 1
            return None

        # Dwell gate: state must persist before tuning fires
        if self._state_dwell < self.min_dwell:
            return None

        # Compute adjustment
        adj = self._compute_adjustment(state, grad_norm, loss)
        if adj is None:
            return None

        # Apply and clamp
        self.base_lr  = _clamp(self.base_lr  * adj.get('lr_scale',  1.0),
                                *LR_BOUNDS)
        self.eta      = _clamp(self.eta       + adj.get('eta_delta', 0.0),
                                *ETA_BOUNDS)
        self.T_p      = _clamp(self.T_p      * adj.get('T_p_scale', 1.0),
                                *TP_BOUNDS)
        self.lambda_r = _clamp(self.lambda_r * adj.get('lr_scale_r', 1.0),
                                *LAMBDA_BOUNDS)

        # Start cooldown, reset dwell so we don't re-fire immediately
        self._cooldown_left = self._cooldown
        self._state_dwell   = 0

        result = {
            'base_lr':  self.base_lr,
            'eta':      self.eta,
            'T_p':      self.T_p,
            'lambda_r': self.lambda_r,
            'trigger':  state,
            'step':     self._step,
        }
        self._tune_history.append(result)

        if self.verbose:
            print(f"  [MetaTuner] step={self._step} state={state} "
                  f"lr={self.base_lr:.6f} eta={self.eta:.4f} "
                  f"T_p={self.T_p:.2f} lam_r={self.lambda_r:.4f}")

        return result

    def get_params(self) -> dict:
        """Current parameter values."""
        return {
            'base_lr':  self.base_lr,
            'eta':      self.eta,
            'T_p':      self.T_p,
            'lambda_r': self.lambda_r,
        }

    def get_history(self) -> list:
        """Full tuning event history."""
        return self._tune_history.copy()

    def get_summary(self) -> dict:
        """Summary statistics across the tuning history."""
        if not self._tune_history:
            return {'n_events': 0}
        triggers = [e['trigger'] for e in self._tune_history]
        from collections import Counter
        return {
            'n_events':        len(self._tune_history),
            'trigger_counts':  dict(Counter(triggers)),
            'lr_final':        self.base_lr,
            'eta_final':       self.eta,
            'T_p_final':       self.T_p,
            'lambda_r_final':  self.lambda_r,
        }

    # ── Internal: adjustment logic ─────────────────────────────────────────────
    def _compute_adjustment(self, state: str, grad_norm: float,
                            loss: float) -> dict | None:
        """
        Returns a dict of scale/delta factors, or None if this state
        does not trigger an adjustment.

        All adjustments are φ-harmonic:
          scale ∈ {φ⁻², φ⁻¹, 1, φ, φ²}
          delta ∈ {−φ⁻², 0, +φ⁻²}
        """
        # Loss trend (positive = rising loss)
        loss_trend = (loss - self._loss_ema) if self._loss_ema else 0.0

        if state == 'UNCERT':
            # Stuck in uncertainty: shorten oscillation period + more sensitivity
            return {'T_p_scale': PHI_INV, 'eta_delta': PHI_INV2}

        elif state == 'SURPRISE':
            # High variance signal: strengthen rubber to absorb it
            return {'lr_scale_r': PHI}

        elif state == 'PRIDE':
            # Overconfident: reduce step size
            return {'lr_scale': PHI_INV}

        elif state == 'FOOL':
            # Low gradient / stagnant: increase step size to escape
            return {'lr_scale': PHI}

        elif state == 'INIT' and loss_trend > 0:
            # INIT with rising loss: lengthen period (slower oscillation = consolidate)
            return {'T_p_scale': PHI}

        elif state == 'OVER':
            # Over-extended: double brake — both lr and sensitivity
            return {'lr_scale': PHI_INV, 'eta_delta': -PHI_INV2}

        elif state == 'CURIOUS' and self._state_dwell > self.min_dwell * 2:
            # Prolonged curiosity: gentle sensitivity dampening
            return {'eta_delta': -PHI_INV2}

        # LEARN, BALANCE, CONF — no adjustment
        return None
