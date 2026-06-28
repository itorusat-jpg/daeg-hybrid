from daeg.core import DAEGOptimizer
from daeg.configs import CONFIG_DEFAULT, CONFIG_MASTER
from daeg._constants import PHI, PHI_INV, PHI_SQ
from daeg.continuum import Continuum
from daeg.hybrid import (
    AdamWithDAEGModulation,
    HybridLRScheduler,
    STATE_DAMPING,
    STATE_LR_MULTIPLIER,
    drop_in_replace,
)
from daeg.telemetry import TelemetryCallback

__version__ = "1.0.0"
__all__ = [
    "DAEGOptimizer",
    "CONFIG_DEFAULT",
    "CONFIG_MASTER",
    "PHI",
    "PHI_INV",
    "PHI_SQ",
    "Continuum",
    "AdamWithDAEGModulation",
    "HybridLRScheduler",
    "STATE_DAMPING",
    "STATE_LR_MULTIPLIER",
    "drop_in_replace",
    "TelemetryCallback",
]
