"""
daeg/memory.py — Living Memory (M_t^L) with φ-growth law.

Growth law:   |M_t^L| = M_0 · φ^{⌊t / τ_M⌋}
Balance law:  balance_factor = ξ · (|M_t^L| / (C_t · φ))   capped at φ⁻¹  [R1]
"""

import numpy as np
import warnings

PHI     = (1 + np.sqrt(5)) / 2
PHI_INV = 1.0 / PHI


class DAEGMemory:
    """
    Living Memory for DAEG OMNIS.

    The memory volume grows by powers of φ each τ_M steps, modelling the
    biological principle that consolidated experience amplifies future learning.
    The balance factor couples memory volume to current model confidence,
    creating a self-regulating feedback: low confidence → stronger memory
    influence; high confidence → memory influence recedes.

    R1 (validated): balance_factor hard-capped at φ⁻¹ ≈ 0.618.
    Without this cap, persistently low confidence drives balance_factor → ∞
    and causes gradient explosion. The cap preserves the bio-mimetic feedback
    loop while guaranteeing (1 + balance_factor) ≤ φ (Golden Ratio bound).
    """

    def __init__(self, params: dict):
        mr  = params['meta_regulator']
        mem = params['memory_system']

        self.phi = float(mr['phi'])
        self.m_0 = float(mem['m_0'])
        self.xi  = float(mem['xi'])
        self.t_0 = float(mem['t_0'])

        raw_tau = float(mem['tau_m'])
        if raw_tau < 10.0:
            warnings.warn(
                f"DAEGMemory: tau_m={raw_tau} < 10 — clamped to 10 to prevent "
                "φ-exponent explosion (floor(step/tau_m) grows 10× per step).",
                RuntimeWarning,
                stacklevel=2,
            )
        self.tau_m = max(raw_tau, 10.0)

        self.current_step   = 0
        self.memory_volume  = self.m_0

    # ── Growth ────────────────────────────────────────────────────────────────
    def update_growth(self) -> float:
        """
        Advance one step and update memory volume according to φ-growth law.
        Returns the current memory volume.
        """
        self.current_step += 1
        exponent = np.floor(self.current_step / self.tau_m)
        self.memory_volume = self.m_0 * (self.phi ** exponent)
        return self.memory_volume

    # ── Balance ───────────────────────────────────────────────────────────────
    def calculate_balance(self, confidence: float) -> float:
        """
        balance_factor = ξ · (|M_t^L| / C_t) / φ   capped at φ⁻¹

        The division by φ normalises the ratio so that the ideal state
        (|M_t^L| / C_t = φ) yields balance_factor = ξ, a small positive
        modulation that neither amplifies nor suppresses gradients strongly.
        """
        if confidence <= 0.0:
            return PHI_INV   # neutral when confidence is undefined
        ratio  = self.memory_volume / confidence
        factor = self.xi * (ratio / self.phi)
        return min(factor, PHI_INV)   # R1 hard ceiling

    # ── Update detection ──────────────────────────────────────────────────────
    def at_update_point(self) -> bool:
        """True when the current step aligns with a φ-growth boundary."""
        return (self.current_step % int(self.tau_m)) == 0
