"""Configuration presets for DAEG PURE."""
from daeg._constants import PHI

CONFIG_DEFAULT = {
    'meta_regulator': {'phi': PHI, 'delta_max': 1.0, 'eta': 0.5},
    'model_params': {
        'base_lr':             0.01,      # SGD lr — higher than Adam
        'mu':                  0.9,       # momentum
        'lambda_conf':         0.7,
        'vanishing_threshold': 1e-6,
    },
    'rubber_params': {'beta': 0.95, 'lambda_rubber': 1.0},
    'phi_pi_params': {'T_p': 100.0},
    'states': {'theta_pride': 0.8, 'theta_fool': 0.3, 'epsilon_loss': 0.01},
    'memory_system': {'m_0': 0.1, 'tau_m': 100, 'xi': 0.3, 't_0': 1.0},
    'training': {'total_steps': 0},
}

CONFIG_MASTER = {
    'meta_regulator': {'phi': PHI, 'delta_max': 1.0, 'eta': 0.5},
    'model_params': {
        'base_lr':             0.005,
        'mu':                  0.95,
        'lambda_conf':         0.8,
        'vanishing_threshold': 1e-7,
    },
    'rubber_params': {'beta': 0.98, 'lambda_rubber': 1.0},
    'phi_pi_params': {'T_p': 90.0},
    'states': {'theta_pride': 0.8, 'theta_fool': 0.32, 'epsilon_loss': 0.01},
    'memory_system': {'m_0': 0.12, 'tau_m': 120, 'xi': 0.35, 't_0': 1.0},
    'training': {'total_steps': 0},
}
