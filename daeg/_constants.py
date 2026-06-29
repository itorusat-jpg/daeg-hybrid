"""Shared φ-harmonic constants. Import from here, not from individual modules."""
import numpy as np

PHI      = (1 + np.sqrt(5)) / 2       # ≈ 1.61803398875
PHI_INV  = 1.0 / PHI                  # ≈ 0.61803
PHI_SQ   = PHI ** 2                   # ≈ 2.61803
PHI_INV2 = PHI_INV ** 2               # ≈ 0.38197
