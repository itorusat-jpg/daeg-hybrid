"""
daeg/continuum.py — Continuum module for simultaneous active/passive balance.

Maintains both active (structuring, action) and passive (reception, accumulation)
components at all times, varying their depth rather than switching between them.

This avoids the mode-switching delay present in sequential models and provides
continuous context retention across regime changes.

Usage:
    from daeg.continuum import Continuum

    continuum = Continuum()
    alpha, beta = continuum.update(A=0.7, I=0.3)
    # alpha = active depth, beta = passive depth, alpha + beta = 1.0
"""

from __future__ import annotations

import numpy as np


class Continuum:
    """
    Continuous balance between active and passive components.

    Instead of switching between action and reception modes, the system
    holds both simultaneously, adjusting their depth (alpha/beta) based
    on the intensity of the current action vs accumulated context.

    Attributes:
        alpha: Current depth of active component [0, 1]
        beta:  Current depth of passive component [0, 1]
        P:     Accumulated passive context
    """

    def __init__(
        self,
        alpha0: float = 0.5,
        beta0: float = 0.5,
        alpha_th: float = 0.8,
        eps: float = 1e-8,
    ):
        """
        Args:
            alpha0:   Initial active depth (default 0.5 — balanced start)
            beta0:    Initial passive depth (default 0.5)
            alpha_th: Threshold for transition prediction (default 0.8)
            eps:      Guard against division by zero
        """
        if not (0.0 <= alpha0 <= 1.0 and 0.0 <= beta0 <= 1.0):
            raise ValueError("alpha0 and beta0 must be in [0, 1]")
        if abs(alpha0 + beta0 - 1.0) > 1e-6:
            raise ValueError("alpha0 + beta0 must equal 1.0")

        self.alpha = float(alpha0)
        self.beta = float(beta0)
        self.alpha_th = float(alpha_th)
        self.eps = float(eps)
        self.P: float = 0.0  # accumulated passive context

        self._step = 0

    def update(self, A: float, I: float) -> tuple[float, float]:
        """
        Update active/passive balance given current action and new context.

        Args:
            A: Intensity of active action at this step (>= 0)
            I: New context arriving at this step

        Returns:
            (alpha, beta): current depth of active and passive components
        """
        A = float(A)
        I = float(I)

        self.alpha = A / (A + self.P + self.eps)
        self.beta = 1.0 - self.alpha

        # Update accumulated context
        self.P = self.beta * self.P + (1.0 - self.beta) * I

        self._step += 1
        return self.alpha, self.beta

    def predict_transition(self, dalpha_dt: float) -> float:
        """
        Predict steps until alpha reaches the threshold alpha_th.

        Args:
            dalpha_dt: Rate of change of alpha per step

        Returns:
            Estimated steps to threshold, or inf if not converging
        """
        if dalpha_dt <= 0:
            return float("inf")
        return (self.alpha_th - self.alpha) / dalpha_dt

    def is_balanced(self, tolerance: float = 0.1) -> bool:
        """
        Check whether the system is near equilibrium (alpha ≈ 0.5).

        Args:
            tolerance: Acceptable deviation from 0.5

        Returns:
            True if |alpha - 0.5| <= tolerance
        """
        return abs(self.alpha - 0.5) <= tolerance

    def reset(self) -> None:
        """Reset accumulated context to zero."""
        self.P = 0.0
        self.alpha = 0.5
        self.beta = 0.5
        self._step = 0

    def state_dict(self) -> dict:
        """Return serialisable state for checkpointing."""
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "P": self.P,
            "alpha_th": self.alpha_th,
            "step": self._step,
        }

    def load_state_dict(self, d: dict) -> None:
        """Restore state from a dict returned by state_dict()."""
        self.alpha = float(d["alpha"])
        self.beta = float(d["beta"])
        self.P = float(d["P"])
        self.alpha_th = float(d["alpha_th"])
        self._step = int(d["step"])

    def __repr__(self) -> str:
        return (
            f"Continuum(alpha={self.alpha:.3f}, beta={self.beta:.3f}, "
            f"P={self.P:.3f}, step={self._step})"
        )
