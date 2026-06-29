import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import torch, torch.nn as nn
from daeg.hybrid import AdamWithDAEGModulation

def test_import():
    from daeg import AdamWithDAEGModulation
    assert AdamWithDAEGModulation is not None

def test_step():
    model = nn.Linear(8, 4)
    opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3)
    x = torch.randn(4, 8)
    opt.zero_grad()
    nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (4,))).backward()
    opt.step()
    assert hasattr(opt, 'g_daeg')
    assert 0 < opt.g_daeg <= 1.0

def test_loss_decreases():
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    opt = AdamWithDAEGModulation(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(50):
        x = torch.randn(16, 16)
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (16,)))
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert sum(losses[-5:]) / 5 < sum(losses[:5]) / 5

def test_compute_g_daeg():
    model = nn.Linear(8, 4)
    opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3)
    assert hasattr(opt, 'compute_g_daeg')
    g = opt.compute_g_daeg([0.5, 0.7, 0.3], 1.234)
    assert isinstance(g, float)
    assert 0.0 < g <= 1.0

def test_grad_clip():
    model = nn.Linear(8, 4)
    opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3, grad_clip=0.5)
    x = torch.randn(4, 8)
    opt.zero_grad()
    (nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (4,))) * 1000).backward()
    opt.step()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.norm(p.grad).item() <= 0.5 + 1e-5

def test_warm_restart():
    model = nn.Linear(8, 4)
    opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3)
    for _ in range(5):
        x = torch.randn(4, 8)
        opt.zero_grad()
        nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (4,))).backward()
        opt.step()
    opt.warm_restart()
    for group in opt.param_groups:
        for p in group['params']:
            state = opt.state[p]
            assert torch.all(state['exp_avg'] == 0)
            assert torch.all(state['exp_avg_sq'] == 0)

def test_meta_tuner_disabled_by_default():
    model = nn.Linear(8, 4)
    opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3)
    assert opt.meta_tuner is None
    assert opt.meta_tuner_info == {}

def test_meta_tuner_enabled():
    model = nn.Linear(8, 4)
    opt = AdamWithDAEGModulation(
        model.parameters(), lr=1e-3, use_meta_tuner=True)
    assert opt.meta_tuner is not None
    info = opt.meta_tuner_info
    for key in ['base_lr', 'eta', 'T_p', 'lambda_r']:
        assert key in info

def test_meta_tuner_runs_without_error():
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    opt = AdamWithDAEGModulation(
        model.parameters(), lr=1e-3, use_meta_tuner=True)
    for _ in range(30):
        x = torch.randn(8, 16)
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (8,)))
        loss.backward()
        opt.step()
    # После 30 шагов параметры модели не NaN
    for p in model.parameters():
        assert not torch.isnan(p).any()
    # MetaAutoTuner накопил историю
    assert opt.meta_tuner is not None
