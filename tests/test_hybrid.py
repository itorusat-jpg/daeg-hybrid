"""Tests for DAEG HYBRID: AdamWithDAEGModulation, drop_in_replace,
HybridLRScheduler, TelemetryCallback, and a benchmark integration smoke test."""

import csv

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from daeg import (
    AdamWithDAEGModulation,
    HybridLRScheduler,
    STATE_DAMPING,
    STATE_LR_MULTIPLIER,
    TelemetryCallback,
    drop_in_replace,
)


def _toy_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))


def _toy_batch(n=16):
    torch.manual_seed(1)
    x = torch.randn(n, 4)
    # linearly separable-ish target
    y = (x[:, 0] + x[:, 1] > 0).long()
    return x, y


def _train(opt, model, steps=40):
    x, y = _toy_batch()
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    return losses


# ── AdamWithDAEGModulation: API compatibility ─────────────────────────────────

def test_constructor_signature_matches_adam():
    m = _toy_model()
    opt = AdamWithDAEGModulation(
        m.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
        weight_decay=0, amsgrad=False,
    )
    assert isinstance(opt, torch.optim.Optimizer)


def test_is_optimizer_subclass():
    assert issubclass(AdamWithDAEGModulation, torch.optim.Optimizer)


def test_default_hyperparameters():
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters())
    g = opt.param_groups[0]
    assert g["lr"] == 1e-3
    assert g["betas"] == (0.9, 0.999)
    assert g["eps"] == 1e-8
    assert g["weight_decay"] == 0
    assert g["amsgrad"] is False


def test_invalid_lr_raises():
    m = _toy_model()
    with pytest.raises(ValueError):
        AdamWithDAEGModulation(m.parameters(), lr=-1.0)


def test_invalid_beta_raises():
    m = _toy_model()
    with pytest.raises(ValueError):
        AdamWithDAEGModulation(m.parameters(), betas=(1.5, 0.999))


def test_zero_grad_and_step_run():
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters(), lr=1e-2)
    x, y = _toy_batch()
    opt.zero_grad()
    loss = F.cross_entropy(m(x), y)
    loss.backward()
    opt.step()  # should not raise


def test_converges_on_toy_problem():
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters(), lr=2e-2)
    losses = _train(opt, m, steps=80)
    assert losses[-1] < losses[0], "loss should decrease"
    assert losses[-1] < 0.6


def test_step_with_closure_returns_loss():
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters(), lr=1e-2)
    x, y = _toy_batch()

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(m(x), y)
        loss.backward()
        return loss

    loss = opt.step(closure)
    assert loss is not None


def test_amsgrad_path_runs():
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters(), lr=1e-2, amsgrad=True)
    _train(opt, m, steps=10)


def test_weight_decay_path_runs():
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters(), lr=1e-2, weight_decay=1e-2)
    _train(opt, m, steps=10)


# ── Telemetry attributes ──────────────────────────────────────────────────────

def test_telemetry_attributes_exist_and_update():
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters(), lr=1e-2)
    _train(opt, m, steps=20)
    assert opt.current_state in STATE_LR_MULTIPLIER
    assert 0.0 <= opt.alpha <= 1.0
    assert abs(opt.alpha + opt.beta - 1.0) < 1e-6
    assert opt.grad_std >= 0.0
    assert 0.0 <= opt.confidence <= 1.0


def test_telemetry_snapshot_keys():
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters(), lr=1e-2)
    _train(opt, m, steps=5)
    snap = opt.telemetry_snapshot()
    for k in ("alpha", "beta", "current_state", "grad_std", "confidence"):
        assert k in snap


# ── drop_in_replace ───────────────────────────────────────────────────────────

def test_drop_in_replace_returns_hybrid():
    m = _toy_model()
    adam = torch.optim.Adam(m.parameters(), lr=3e-3, betas=(0.8, 0.99),
                            eps=1e-7, weight_decay=1e-4, amsgrad=True)
    new = drop_in_replace(adam)
    assert isinstance(new, AdamWithDAEGModulation)
    g = new.param_groups[0]
    assert g["lr"] == 3e-3
    assert g["betas"] == (0.8, 0.99)
    assert g["eps"] == 1e-7
    assert g["weight_decay"] == 1e-4
    assert g["amsgrad"] is True


def test_drop_in_replace_preserves_param_count():
    m = _toy_model()
    adam = torch.optim.Adam(m.parameters(), lr=1e-3)
    new = drop_in_replace(adam)
    n_old = sum(len(g["params"]) for g in adam.param_groups)
    n_new = sum(len(g["params"]) for g in new.param_groups)
    assert n_old == n_new


def test_drop_in_replace_trains():
    m = _toy_model()
    adam = torch.optim.Adam(m.parameters(), lr=2e-2)
    new = drop_in_replace(adam)
    losses = _train(new, m, steps=60)
    assert losses[-1] < losses[0]


# ── HybridLRScheduler ─────────────────────────────────────────────────────────

def test_scheduler_get_last_lr():
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters(), lr=1e-2)
    sch = HybridLRScheduler(opt)
    assert sch.get_last_lr() == [1e-2]


def test_scheduler_scales_lr_by_state():
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters(), lr=1e-2)
    sch = HybridLRScheduler(opt)
    opt.current_state = "PRIDE"  # multiplier 1.3
    sch.step()
    assert abs(sch.get_last_lr()[0] - 1e-2 * 1.3) < 1e-9
    opt.current_state = "FOOL"  # multiplier 0.5
    sch.step()
    assert abs(sch.get_last_lr()[0] - 1e-2 * 0.5) < 1e-9


def test_scheduler_in_training_loop():
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters(), lr=1e-2)
    sch = HybridLRScheduler(opt)
    x, y = _toy_batch()
    for _ in range(15):
        opt.zero_grad()
        F.cross_entropy(m(x), y).backward()
        opt.step()
        sch.step()
    assert sch.get_last_lr()[0] > 0


# ── TelemetryCallback ─────────────────────────────────────────────────────────

def test_telemetry_callback_logs():
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters(), lr=1e-2)
    cb = TelemetryCallback()
    _train_with_cb(opt, m, cb, steps=10)
    assert len(cb.export()) == 10
    rec = cb.latest()
    assert set(("step", "alpha", "beta", "current_state", "grad_std", "confidence")).issubset(rec)


def test_telemetry_callback_csv_export(tmp_path):
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters(), lr=1e-2)
    cb = TelemetryCallback()
    _train_with_cb(opt, m, cb, steps=8)
    path = cb.to_csv(str(tmp_path / "tele.csv"))
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    assert "current_state" in rows[0]


def test_telemetry_callback_jsonl_export(tmp_path):
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters(), lr=1e-2)
    cb = TelemetryCallback()
    _train_with_cb(opt, m, cb, steps=5)
    path = cb.to_jsonl(str(tmp_path / "tele.jsonl"))
    with open(path) as f:
        lines = [ln for ln in f if ln.strip()]
    assert len(lines) == 5


def _train_with_cb(opt, model, cb, steps=10):
    x, y = _toy_batch()
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()
        cb.on_step(opt)


# ── g_daeg contract ────────────────────────────────────────────────────────────

def test_g_daeg_one_equals_pure_adam():
    """With g_daeg forced to 1.0, AdamWithDAEGModulation's updates must be
    numerically identical to plain torch.optim.Adam given identical gradients."""
    torch.manual_seed(42)
    m_ref = _toy_model()
    torch.manual_seed(42)
    m_hyb = _toy_model()

    adam = torch.optim.Adam(m_ref.parameters(), lr=1e-2, betas=(0.9, 0.999),
                             eps=1e-8, weight_decay=1e-3)
    hyb = AdamWithDAEGModulation(m_hyb.parameters(), lr=1e-2, betas=(0.9, 0.999),
                                  eps=1e-8, weight_decay=1e-3)
    hyb._force_g_daeg = 1.0  # bypass the DAEG pipeline deterministically

    x, y = _toy_batch()
    for _ in range(10):
        adam.zero_grad()
        F.cross_entropy(m_ref(x), y).backward()
        adam.step()

        hyb.zero_grad()
        F.cross_entropy(m_hyb(x), y).backward()
        hyb.step()

    for p_ref, p_hyb in zip(m_ref.parameters(), m_hyb.parameters()):
        assert torch.allclose(p_ref, p_hyb, atol=1e-6), "g_daeg=1.0 must equal pure Adam"
    assert hyb.g_daeg == 1.0


def test_g_daeg_range_is_bounded():
    """g_daeg must always stay strictly in (0, 1] across many random gradient
    histories/states -- DAEG can only restrain Adam, never amplify it."""
    for seed in range(8):
        torch.manual_seed(seed)
        m = _toy_model()
        opt = AdamWithDAEGModulation(m.parameters(), lr=1e-2)
        x = torch.randn(16, 4) * (1 + seed)
        yb = torch.randint(0, 2, (16,))
        for _ in range(15):
            opt.zero_grad()
            F.cross_entropy(m(x), yb).backward()
            opt.step()
            assert 0.0 < opt.g_daeg <= 1.0, f"g_daeg out of (0,1] range: {opt.g_daeg}"


def test_g_daeg_present_in_telemetry_snapshot():
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters(), lr=1e-2)
    _train(opt, m, steps=5)
    snap = opt.telemetry_snapshot()
    assert "g_daeg" in snap
    assert 0.0 < snap["g_daeg"] <= 1.0


def test_state_damping_table_is_pure_damping():
    """Every STATE_DAMPING entry must be in (0, 1] and BALANCE must be exactly 1.0."""
    for state, val in STATE_DAMPING.items():
        assert 0.0 < val <= 1.0, f"{state} damping {val} out of (0,1]"
    assert STATE_DAMPING["BALANCE"] == 1.0


def test_step_does_not_expose_state_by_default(capsys):
    """step() must not print or return cognitive-state info by default."""
    m = _toy_model()
    opt = AdamWithDAEGModulation(m.parameters(), lr=1e-2, debug=False)
    x, y = _toy_batch()
    opt.zero_grad()
    loss = F.cross_entropy(m(x), y)
    loss.backward()
    result = opt.step()
    captured = capsys.readouterr()
    assert captured.out == ""
    # step() returns only the loss (or None), never a state dict/string
    assert result is None or isinstance(result, torch.Tensor)


# ── Benchmark integration smoke test ──────────────────────────────────────────

@pytest.mark.parametrize("noise", [0.0, 0.4])
def test_benchmark_runners_smoke(noise):
    import numpy as np
    from benchmarks.hybrid_benchmark import (
        inject_noise, make_model, train_adam, train_hybrid,
    )
    torch.manual_seed(0)
    X = torch.randn(120, 64)
    y = torch.randint(0, 10, (120,)).numpy()
    y_noisy = inject_noise(y, noise)
    X_tr = X[:90]
    y_tr = torch.tensor(y_noisy[:90], dtype=torch.long)
    X_te = X[90:]
    y_te = torch.tensor(y[90:], dtype=torch.long)
    acc_a, std_a = train_adam(X_tr, y_tr, X_te, y_te, epochs=3)
    acc_h, std_h = train_hybrid(X_tr, y_tr, X_te, y_te, epochs=3)
    assert 0.0 <= acc_a <= 1.0
    assert 0.0 <= acc_h <= 1.0
    assert std_h >= 0.0
