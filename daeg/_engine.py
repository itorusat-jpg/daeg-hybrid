"""
benchmarks/numpy_engine.py — Pure-Numpy Mirror of daeg/core.py
DAEG OMNIS Production Release

This module is a 1-to-1 mathematical mirror of the PyTorch core for
independent numerical verification. Every formula is identical; only
the tensor library differs (numpy arrays instead of torch.Tensor).

MLP architecture: arbitrary layer_sizes list
Loss: cross-entropy
Verified against: numpy_engine_v3_final.py benchmarks (Stages 1-5)
"""

import numpy as np

PHI     = (1 + np.sqrt(5)) / 2
PHI_INV = 1.0 / PHI
PHI_SQ  = PHI ** 2

# ── MLP primitives ────────────────────────────────────────────────────────────

def init_mlp(layer_sizes: list[int], seed: int = 42) -> list[dict]:
    """He-initialised weights for ReLU MLP."""
    rng = np.random.default_rng(seed)
    params = []
    for i in range(len(layer_sizes) - 1):
        fan_in = layer_sizes[i]
        W = rng.standard_normal((fan_in, layer_sizes[i + 1])).astype(np.float64) \
            * np.sqrt(2.0 / fan_in)
        b = np.zeros(layer_sizes[i + 1], dtype=np.float64)
        params.append({'W': W, 'b': b})
    return params


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs: np.ndarray, y_onehot: np.ndarray) -> float:
    return float(-np.mean(np.sum(y_onehot * np.log(probs + 1e-9), axis=1)))


def forward(params: list[dict], X: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    cache, h = [], X
    for i, p in enumerate(params):
        z = h @ p['W'] + p['b']
        a = relu(z) if i < len(params) - 1 else softmax(z)
        cache.append({'h_in': h, 'z': z, 'a': a})
        h = a
    return h, cache


def backward(params: list[dict], cache: list[dict],
             y_onehot: np.ndarray) -> list[dict]:
    grads = [None] * len(params)
    n     = y_onehot.shape[0]
    delta = (cache[-1]['a'] - y_onehot) / n
    for i in reversed(range(len(params))):
        dW = cache[i]['h_in'].T @ delta
        db = delta.sum(axis=0)
        grads[i] = {'dW': dW, 'db': db}
        if i > 0:
            delta = (delta @ params[i]['W'].T) * (cache[i - 1]['z'] > 0)
    return grads


def compute_accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.argmax(probs, axis=1) == y))


def compute_grad_norm(grads: list[dict]) -> float:
    sq = sum(float(np.sum(g['dW'] ** 2) + np.sum(g['db'] ** 2)) for g in grads)
    return float(np.sqrt(sq))


# ── Logic Membrane ────────────────────────────────────────────────────────────

class PhiLogicPort:
    """Iterative kappa — identical to daeg/logic.py."""

    def __init__(self, max_depth: int = 3):
        self.max_depth = max_depth

    @staticmethod
    def _fib(n: int) -> int:
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        return a

    def kappa(self, index: int, negated: bool = False, depth: int | None = None) -> float:
        d = depth if depth is not None else self.max_depth
        if negated:
            pos_val = self._fib(2 * index)
            neg_val = self._fib(2 * index - 1)
        else:
            pos_val = self._fib(2 * index - 1)
            neg_val = self._fib(2 * index)
        for _ in range(d):
            pos_val, neg_val = (
                pos_val + neg_val * PHI_INV,
                neg_val + pos_val * PHI_INV,
            )
        return pos_val

    def get_dynamic_compatibility(
        self, loss_delta: float, conf_delta: float, rhythm: float
    ) -> float:
        """R3 dynamic membrane: maps training signal deltas to kappa indices."""
        la = abs(loss_delta)
        p_idx = 1 if la < 0.01 else 2 if la < 0.05 else 3 if la < 0.20 else 4
        ca = abs(conf_delta)
        q_idx = 1 if ca < 0.02 else 2 if ca < 0.08 else 3 if ca < 0.20 else 4
        if rhythm > 0.7 and p_idx > 1:
            p_idx -= 1
        total_p = self.kappa(p_idx)
        total_q = self.kappa(q_idx)
        diff = abs(total_p - PHI * total_q)
        return 1.0 / (1.0 + diff)


# ── Oscillator ────────────────────────────────────────────────────────────────

class PhiOscillatorPort:
    """Cantor-set frequency generator — identical to daeg/oscillators.py."""

    def __init__(self, n_freqs: int = 8):
        self.frequencies = self._cantor(n_freqs)

    @staticmethod
    def _cantor(n: int) -> np.ndarray:
        freqs, intervals = [0.5], [(0.0, 1.0)]
        while len(freqs) < n:
            new_iv = []
            for lo, hi in intervals:
                t = (hi - lo) / 3.0
                lh, rl = lo + t, hi - t
                new_iv += [(lo, lh), (rl, hi)]
                freqs.append((lh + rl) / 2.0)
                if len(freqs) >= n:
                    break
            intervals = new_iv
        return np.array(freqs[:n])

    def get_current_state(self, t: float, signal: float) -> tuple[float, float]:
        scores = [abs(np.cos(2 * np.pi * f * t + signal)) for f in self.frequencies]
        idx = int(np.argmax(scores))
        return float(self.frequencies[idx]), float(scores[idx])


# ── State machine ─────────────────────────────────────────────────────────────

STATE_MAP = {
    "INIT":     0.056,
    "LEARN":    0.167,
    "CONF":     0.222,
    "PRIDE":    0.278,
    "OVER":     0.389,
    "UNCERT":   0.500,
    "FOOL":     0.611,
    "CURIOUS":  0.722,
    "SURPRISE": 0.833,
    "BALANCE":  0.944,
}

STATE_MULT = {
    "INIT": 0.8, "LEARN": 1.2, "CONF": 1.1, "PRIDE": 1.3,
    "OVER": 0.7, "UNCERT": 0.9, "FOOL": 0.5,
    "CURIOUS": 1.4, "SURPRISE": 1.5, "BALANCE": 1.0,
}

RESONANCE_SHADOW = {
    "INIT": "CONF", "PRIDE": "OVER", "UNCERT": "FOOL",
    "LEARN": "CONF", "CURIOUS": "OVER", "BALANCE": "FOOL", "SURPRISE": "OVER",
}
RESONANCE_SHIFT = {"BALANCE": "OVER", "INIT": "LEARN"}


def _nearest_state(freq: float, resonance: float) -> str:
    best  = min(STATE_MAP, key=lambda s: abs(STATE_MAP[s] - freq))
    if resonance < 0.4:
        best = RESONANCE_SHADOW.get(best, best)
    elif resonance < 0.7:
        best = RESONANCE_SHIFT.get(best, best)
    return best


# ── Fisher memory ─────────────────────────────────────────────────────────────

class FisherMemoryPort:
    """Diagonal Fisher accumulator — mirrors daeg/fisher.py FisherMemory."""

    def __init__(self, lambda_r_base: float = 1.0, tau_m: float = 100.0):
        self.lambda_r_base = float(lambda_r_base)
        self.n_consolidate = int(np.floor(max(tau_m, 10.0) * PHI_INV))
        self._accum: dict  = {}
        self._n_accum      = 0
        self.fisher_norm: dict  = {}
        self.theta_A: dict      = {}
        self.has_snapshot       = False

    def accumulate(self, grads: dict) -> None:
        for k, g in grads.items():
            g_flat = np.asarray(g, dtype=np.float64).ravel()
            if k not in self._accum:
                self._accum[k] = np.zeros_like(g_flat)
            self._accum[k] += g_flat ** 2
        self._n_accum += 1

    def finalise(self) -> None:
        if self._n_accum == 0:
            return
        for k in self._accum:
            f_raw = self._accum[k] / self._n_accum
            self.fisher_norm[k] = float(np.sqrt(np.mean(f_raw ** 2)))
        if self.fisher_norm:
            f_max = max(self.fisher_norm.values()) + 1e-9
            for k in self.fisher_norm:
                self.fisher_norm[k] /= f_max

    def snapshot_weights(self, params: dict) -> None:
        self.theta_A      = {k: v.copy() for k, v in params.items()}
        self.has_snapshot = True

    def reset_accumulation(self) -> None:
        self._accum   = {}
        self._n_accum = 0

    def get_lambda(self, key: str) -> float:
        if not self.has_snapshot:
            return self.lambda_r_base
        f = self.fisher_norm.get(key, 0.0)
        return self.lambda_r_base * (1.0 + PHI * f)

    def get_penalty(self, key: str, theta: np.ndarray) -> np.ndarray:
        if not self.has_snapshot or key not in self.theta_A:
            return np.zeros_like(theta)
        f    = self.fisher_norm.get(key, 0.0)
        diff = (theta.ravel() - self.theta_A[key].ravel())
        return (PHI_INV * f * diff).reshape(theta.shape)


class ConsolidationStatePort:
    """Boundary detector — mirrors daeg/fisher.py ConsolidationState."""

    def __init__(self, tau_m: float = 100.0):
        self.n_consolidate    = int(np.floor(max(tau_m, 10.0) * PHI_INV))
        self._active          = False
        self._steps_remaining = 0
        self._rolling_gn      = 0.0
        self._boundary_count  = 0
        self._boundary_thresh = 2

    @property
    def is_active(self) -> bool:
        return self._active

    def update(self, grad_norm: float, state_changed: bool) -> bool:
        self._rolling_gn = PHI_INV * self._rolling_gn + (1.0 - PHI_INV) * grad_norm
        if self._active:
            self._steps_remaining -= 1
            if self._steps_remaining <= 0:
                self._active = False
            return False
        gn_spike = self._rolling_gn > 1e-6 and grad_norm > PHI * self._rolling_gn
        if gn_spike or state_changed:
            self._boundary_count += 1
        else:
            self._boundary_count = max(0, self._boundary_count - 1)
        if self._boundary_count >= self._boundary_thresh:
            self._active          = True
            self._steps_remaining = self.n_consolidate
            self._boundary_count  = 0
            return True
        return False


# ── Meta-Auto-Tuner ───────────────────────────────────────────────────────────

PHI_INV2 = PHI_INV ** 2   # ≈ 0.382

LR_BOUNDS     = (1e-5, 1e-2)
ETA_BOUNDS    = (1e-2, 2.0)
TP_BOUNDS     = (1.0,  1000.0)
LAMBDA_BOUNDS = (0.1,  PHI_SQ)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class MetaTunerPort:
    """Phi-harmonic hyper-parameter tuner — mirrors daeg/meta_tuner.py."""

    def __init__(self, init_lr: float = 1e-3, init_eta: float = 0.5,
                 init_T_p: float = 100.0, init_lambda_r: float = 1.0,
                 min_dwell: int = 3):
        self.base_lr    = float(init_lr)
        self.eta        = float(init_eta)
        self.T_p        = float(init_T_p)
        self.lambda_r   = float(init_lambda_r)
        self.min_dwell  = int(min_dwell)
        self._cooldown  = int(np.ceil(PHI_SQ))   # 3 steps
        self._cd_left   = 0
        self._dwell     = 0
        self._last      = None
        self._loss_ema  = None
        self.history: list[dict] = []

    def step(self, state: str, grad_norm: float, loss: float) -> dict | None:
        if self._loss_ema is None:
            self._loss_ema = loss
        self._loss_ema = PHI_INV2 * loss + (1.0 - PHI_INV2) * self._loss_ema
        if state == self._last:
            self._dwell += 1
        else:
            self._dwell = 1
            self._last  = state
        if self._cd_left > 0:
            self._cd_left -= 1
            return None
        if self._dwell < self.min_dwell:
            return None
        adj = self._adj(state, loss)
        if adj is None:
            return None
        self.base_lr  = _clamp(self.base_lr  * adj.get('lr_scale',   1.0), *LR_BOUNDS)
        self.eta      = _clamp(self.eta       + adj.get('eta_delta',  0.0), *ETA_BOUNDS)
        self.T_p      = _clamp(self.T_p      * adj.get('T_p_scale',  1.0), *TP_BOUNDS)
        self.lambda_r = _clamp(self.lambda_r * adj.get('lr_scale_r', 1.0), *LAMBDA_BOUNDS)
        self._cd_left = self._cooldown
        self._dwell   = 0
        res = {'base_lr': self.base_lr, 'eta': self.eta,
               'T_p': self.T_p, 'lambda_r': self.lambda_r, 'trigger': state}
        self.history.append(res)
        return res

    def _adj(self, state: str, loss: float) -> dict | None:
        trend = (loss - self._loss_ema) if self._loss_ema else 0.0
        if state == 'UNCERT':   return {'T_p_scale': PHI_INV, 'eta_delta': PHI_INV2}
        if state == 'SURPRISE': return {'lr_scale_r': PHI}
        if state == 'PRIDE':    return {'lr_scale': PHI_INV}
        if state == 'FOOL':     return {'lr_scale': PHI}
        if state == 'INIT' and trend > 0: return {'T_p_scale': PHI}
        if state == 'OVER':     return {'lr_scale': PHI_INV, 'eta_delta': -PHI_INV2}
        if state == 'CURIOUS' and self._dwell > self.min_dwell * 2:
            return {'eta_delta': -PHI_INV2}
        return None


# ── Confidence metric ─────────────────────────────────────────────────────────

def _confidence(probs: np.ndarray, grad_norm: float, lam: float = 0.7) -> float:
    """Bayesian confidence: λ·C_ent + (1−λ)·C_marg + 0.1·exp(−‖g‖)."""
    eps = 1e-8
    n   = probs.shape[-1]
    # Mean over batch dimension if present
    p   = probs.mean(axis=0) if probs.ndim > 1 else probs
    H   = -np.sum(p * np.log(p + eps))
    c_ent  = 1.0 - H / (np.log(n) + eps)
    top2   = np.sort(p)[-2:][::-1]
    c_marg = (top2[0] - top2[1]) / (top2[0] + top2[1] + eps)
    base   = lam * c_ent + (1.0 - lam) * c_marg
    corr   = 0.1 * np.exp(-grad_norm)
    return float(np.clip(base + corr, 0.0, 1.0))


# ── DAEG port — numpy mirror of DAEGOptimizer ─────────────────────────────────

class DAEGPort:
    """
    Pure-numpy mirror of daeg/core.py DAEGOptimizer.

    API:
        daeg = DAEGPort(cfg)
        mod_grad = daeg.modulate(flat_grad, probs, loss, rhythm, param_key)

        # Task A Fisher accumulation:
        daeg.accumulate_fisher({key: flat_grad_array, ...})
        daeg.finalise_task({key: flat_weight_array, ...})
    """

    def __init__(self, cfg: dict):
        mr  = cfg['meta_regulator']
        mp  = cfg['model_params']
        rp  = cfg['rubber_params']
        pp  = cfg['phi_pi_params']
        st  = cfg['states']
        mem = cfg['memory_system']
        tr  = cfg.get('training', {})

        self.phi       = float(mr['phi'])
        self.phi_inv   = 1.0 / self.phi
        self.delta_max = float(mr['delta_max'])
        self.eta       = float(mr['eta'])
        self.T_p       = float(pp['T_p'])
        self.base_lr   = float(mp['base_lr'])
        self.v_thresh  = float(mp['vanishing_threshold'])
        self.mu        = float(mp['mu'])
        self.lam_r     = float(rp['lambda_rubber'])
        self.lam_r_base = float(rp['lambda_rubber'])
        self.beta_r    = float(rp['beta'])
        self.lam_conf  = float(mp['lambda_conf'])

        raw = np.array([self.phi, 1.0, self.phi_inv, self.phi_inv**2, self.phi])
        self.weights = raw / raw.sum()

        self.h_rubber   = 0.0
        self._h_ema     = None
        self._h_step    = 0.0
        self._ema_step  = None
        self._lam_step  = 7.0
        self._beta_step = 0.95
        self._prev_eta  = self.eta

        tau_m = max(float(mem['tau_m']), 10.0)
        self.m_0   = float(mem['m_0'])
        self.tau_m = tau_m
        self.xi    = float(mem['xi'])
        self.mem_step = 0
        self.mem_vol  = self.m_0

        total = int(tr.get('total_steps', 0))
        self.warmup_steps = int(np.floor(total * self.phi_inv)) if total > 0 else 0
        self.global_step  = 0

        self.prev_loss      = None
        self.prev_conf      = None
        self.prev_gn        = None
        self.prev_grads: dict = {}
        self.current_state  = 'BALANCE'

        self._dwell_min     = 2
        self._dwell_count   = 0
        self._pending_state = None
        self._prev_state_consol = 'BALANCE'

        self.fisher        = FisherMemoryPort(lambda_r_base=self.lam_r, tau_m=tau_m)
        self.consolidation = ConsolidationStatePort(tau_m=tau_m)
        self.meta_tuner    = MetaTunerPort(
            init_lr=self.base_lr, init_eta=self.eta, init_T_p=self.T_p,
            init_lambda_r=self.lam_r, min_dwell=3,
        )
        self.logic      = PhiLogicPort(max_depth=3)
        self.oscillator = PhiOscillatorPort(n_freqs=8)

        # Observable metrics
        self.auto_lambda    = self.lam_r
        self.gamma_step     = 1.0
        self.balance_factor = 0.0

    # ── Phi-Pi (numpy) ────────────────────────────────────────────────────────
    def _phi_pi(self, g: np.ndarray, t: float) -> np.ndarray:
        gc       = g.astype(np.complex128)
        phi_part = gc + gc / self.phi
        phase    = np.exp(1j * 2 * np.pi * t / self.T_p)
        pi_part  = gc + gc * phase
        return np.abs(phi_part + pi_part)

    # ── Memory ────────────────────────────────────────────────────────────────
    def _update_memory(self, conf: float) -> float:
        self.mem_step += 1
        exp = np.floor(self.mem_step / self.tau_m)
        self.mem_vol = self.m_0 * (self.phi ** exp)
        ratio  = self.mem_vol / (conf + 1e-9)
        factor = self.xi * (ratio / self.phi)
        bf     = min(factor, self.phi_inv)
        self.balance_factor = bf
        return bf

    # ── Meta-regulator ────────────────────────────────────────────────────────
    def _meta_reg(self, conf, delta, loss_d, conf_d, rhythm):
        z = (self.weights[0] * conf + self.weights[1] * delta +
             self.weights[2] * loss_d + self.weights[3] * conf_d +
             self.weights[4] * rhythm)
        return float(1.0 / (1.0 + np.exp(-z)))

    # ── Auto-Rubber ───────────────────────────────────────────────────────────
    def _auto_rubber(self, gn: float, compat: float, key: str) -> float:
        ref  = self.prev_gn if self.prev_gn is not None else gn
        bend = (gn - ref) ** 2
        self.h_rubber = self.beta_r * self.h_rubber + (1.0 - self.beta_r) * bend
        if self._h_ema is None:
            self._h_ema = max(self.h_rubber, 1e-9)
        self._h_ema = 0.95 * self._h_ema + 0.05 * self.h_rubber
        h_rel     = self.h_rubber / (self.h_rubber + self._h_ema + 1e-9)
        lam_auto  = self.lam_r_base * (1.0 + self.phi * h_rel)
        lam_f     = self.fisher.get_lambda(key)
        eff_lam   = max(lam_auto, lam_f) * (2.0 - compat)
        self.auto_lambda = lam_auto
        return 1.0 / (1.0 + eff_lam * self.h_rubber)

    # ── γ_step ────────────────────────────────────────────────────────────────
    def _gamma_step(self) -> float:
        d = (self.eta - self._prev_eta) ** 2
        self._h_step = self._beta_step * self._h_step + (1.0 - self._beta_step) * d
        if self._ema_step is None:
            self._ema_step = max(self._h_step, 1e-9)
        self._ema_step = 0.95 * self._ema_step + 0.05 * self._h_step
        h_rel = self._h_step / (self._h_step + self._ema_step + 1e-9)
        return float(1.0 / (1.0 + self._lam_step * h_rel))

    # ── State update (R4, R6) ─────────────────────────────────────────────────
    def _apply_dwell(self, candidate: str) -> None:
        if candidate != self.current_state:
            self._pending_state = candidate
            self._dwell_count  += 1
            if self._dwell_count >= self._dwell_min:
                self.current_state  = self._pending_state
                self._pending_state = None
                self._dwell_count   = 0
        else:
            self._dwell_count   = 0
            self._pending_state = None

    # ── Main ──────────────────────────────────────────────────────────────────
    def modulate(self, flat_grad: np.ndarray, probs: np.ndarray,
                 loss: float, rhythm: float, param_key: str) -> np.ndarray:
        """
        Modulate a flat gradient array through the full DAEG pipeline.

        Args:
            flat_grad:  1-D numpy array (gradient, flattened)
            probs:      2-D numpy array (batch × classes) or 1-D (classes,)
            loss:       scalar float
            rhythm:     training progress ∈ (0, 1]
            param_key:  string identifier (e.g. "W_0", "b_1")

        Returns:
            Modulated flat gradient (same shape as flat_grad).
        """
        self.global_step += 1

        # 1. Phi-Pi Engine
        wg = self._phi_pi(flat_grad, rhythm)
        gn = float(np.linalg.norm(wg))

        # 2. Logic Membrane (R3 dynamic)
        loss_d_logic = (loss - self.prev_loss) if self.prev_loss is not None else 0.0
        try:
            compat = self.logic.get_dynamic_compatibility(loss_d_logic, 0.0, rhythm)
        except Exception:
            compat = 0.2

        # 3. State selection (R4 warmup, R6 dwell)
        dom_freq, resonance = self.oscillator.get_current_state(rhythm, gn)
        if self.global_step <= self.warmup_steps:
            self.current_state = 'LEARN'
        elif compat < 0.20:
            self.current_state = 'UNCERT'
        else:
            self._apply_dwell(_nearest_state(dom_freq, resonance))

        state_mult = STATE_MULT.get(self.current_state, 1.0)

        # 4. Meta-Auto-Tuner
        adj = self.meta_tuner.step(self.current_state, gn, loss)
        if adj:
            self.eta     = adj['eta']
            self.T_p     = adj['T_p']
            self.lam_r   = adj['lambda_r']
            self.base_lr = adj['base_lr']

        gs             = self._gamma_step()
        self._prev_eta = self.eta
        self.gamma_step = gs
        eta_eff         = self.eta * gs

        # 4b. Consolidation
        sc = (self.current_state != self._prev_state_consol)
        self._prev_state_consol = self.current_state
        self.consolidation.update(gn, sc)

        # 5. Auto-Rubber + Fisher
        gamma_r = self._auto_rubber(gn, compat, param_key)

        # 6. Confidence
        conf  = _confidence(probs, gn, self.lam_conf)
        delta = self.delta_max * (1.0 - conf)

        # 7. Memory balance (R1)
        balance = self._update_memory(conf)

        loss_d = (loss - self.prev_loss) if self.prev_loss is not None else 0.0
        conf_d = (conf - self.prev_conf) if self.prev_conf is not None else 0.0

        # 8. g_total
        m_t    = self._meta_reg(conf, delta, loss_d, conf_d, rhythm)
        m_t_r  = gamma_r * m_t
        d_norm = delta / (self.delta_max + 1e-9)
        g_dl   = 2.0 / (1.0 + np.exp(-3.0 * d_norm)) - 1.0
        g_meta = g_dl * (1.0 + eta_eff * (m_t_r - 0.5))
        g_total = g_meta * (1.0 + balance)

        # 9. Anti-vanishing
        raw_gn = float(np.linalg.norm(flat_grad))
        if raw_gn < self.v_thresh:
            g_total *= self.v_thresh / (raw_gn + 1e-9)

        # 10. Clip (R2)
        g_total = float(np.clip(g_total, -self.phi, self.phi))

        # 11. PRIDE L2 (R5)
        if self.current_state == 'PRIDE':
            flat_grad = flat_grad * (1.0 + self.phi_inv * conf)

        # 12. Consolidation penalty
        if self.consolidation.is_active and self.fisher.has_snapshot:
            flat_grad = flat_grad + self.fisher.get_penalty(param_key, flat_grad)

        # 13. Momentum
        prev       = self.prev_grads.get(param_key, np.zeros_like(flat_grad))
        momentum   = self.mu * prev
        self.prev_grads[param_key] = flat_grad.copy()

        self.prev_loss = loss
        self.prev_conf = conf
        self.prev_gn   = gn

        return flat_grad * g_total * state_mult + momentum

    # ── Fisher helpers ────────────────────────────────────────────────────────
    def accumulate_fisher(self, grads: dict) -> None:
        self.fisher.accumulate(grads)

    def finalise_task(self, weights: dict) -> None:
        self.fisher.finalise()
        self.fisher.snapshot_weights(weights)
        self.fisher.reset_accumulation()
