"""
Copyright (c) 2026 Pavlov Kirill Leonidovich <itorusat@gmail.com>
All rights reserved. Proprietary and confidential.
Unauthorized use, copying or distribution is strictly prohibited.
See LICENSE file for details.

DAEG HYBRID — drop-in замена Adam с φ-модуляцией.
"""
from daeg.hybrid import AdamWithDAEGModulation, HybridLRScheduler, STATE_DAMPING
from daeg.core import DAEGOptimizer
from daeg.configs import CONFIG_DEFAULT, CONFIG_MASTER
from daeg._constants import PHI, PHI_INV, PHI_SQ

__version__ = "1.0.0"
__author__  = "Павлов Кирилл Леонидович"
__all__ = ["AdamWithDAEGModulation", "HybridLRScheduler", "DAEGOptimizer",
           "CONFIG_DEFAULT", "CONFIG_MASTER", "PHI", "PHI_INV", "PHI_SQ"]
