# DAEG HYBRID
© 2026 Pavlov Kirill Leonidovich. Proprietary.
Contact: itorusat@gmail.com

## What is it
Adam optimizer with DAEG gradient modulation.
Drop-in replacement — one line change, no
architecture modifications required.
"Adam that thinks about its own state."

## Integration

```python
# Before
optimizer = torch.optim.Adam(model.parameters())

# After
optimizer = AdamWithDAEGModulation(
    model.parameters(), lr=1e-3
)
```

## Key Results

Three-way comparison, label noise sweep (from `results/hybrid_benchmark.csv`):

| Noise | Adam acc | DAEG_HYBRID acc | Adam grad_std | DAEG_HYBRID grad_std |
|---|---|---|---|---|
| 0.0 | 0.976 | 0.971 | 0.005 | 0.098 |
| 0.2 | 0.842 | 0.902 | 0.350 | 0.248 |
| 0.4 | 0.789 | 0.878 | 0.585 | 0.273 |
| 0.6 | 0.578 | 0.722 | 1.084 | 0.753 |

DAEG_HYBRID beats plain Adam at every noise level above 0.0, with the gap
widening as noise increases (+14.4pp accuracy at noise=0.6), at the cost of
slightly higher gradient variance than Adam on clean data (noise=0.0).

## Why it works

`g_daeg ∈ (0,1]` — DAEG only restrains Adam, never amplifies. At g_daeg=1.0,
numerically identical to pure Adam (verified, max diff < 1e-6).

## Access
Proprietary software. API access coming soon.
Licensing: itorusat@gmail.com

## Status
✓ Validated: 28/28 tests passing
✓ Adam equivalence: confirmed numerically
⏳ Large-scale benchmarks: in progress
⏳ Public API: coming soon

---

## HYBRID vs PURE

| | DAEG PURE | DAEG HYBRID |
|---|---|---|
| What it is | A standalone gradient modulator (`DAEGOptimizer`) you call per-parameter | A drop-in `torch.optim.Adam` subclass |
| Integration | Custom training loop: call `modulate_gradient()` on each `.grad`, then `optimizer.step()` | Replace `Adam(...)` with `AdamWithDAEGModulation(...)` — loop unchanged |
| Internals | Full pipeline: Fisher, meta-tuner, memory, consolidation | Trimmed pipeline: Phi-Pi + states + Continuum + rubber |
| Use when | You want maximum control / the full research stack | You want stability + interpretability with zero refactoring |

PURE modulates gradients standalone for a custom loop; HYBRID *is* Adam.

## API surface

- **`AdamWithDAEGModulation(params, lr=1e-3, betas=(0.9,0.999), eps=1e-8, weight_decay=0, amsgrad=False)`**
  — Adam-compatible optimizer. After each `step()` it exposes live telemetry:
  `alpha`, `beta` (Continuum active/passive depth, sum to 1), `current_state`
  (one of the 10 DAEG states), `grad_std`, `confidence`, `state_multiplier`.
  `telemetry_snapshot()` returns these as a dict.
- **`drop_in_replace(adam)`** — takes an existing `torch.optim.Adam` and returns a
  new `AdamWithDAEGModulation` with the same param groups and hyperparameters
  (lr, betas, eps, weight_decay, amsgrad).
- **`HybridLRScheduler(optimizer)`** — `lr_scheduler`-style (`step()`, `get_last_lr()`);
  scales base LR by a per-state multiplier each step (PRIDE 1.3, FOOL 0.5,
  BALANCE 1.0, …).
- **`TelemetryCallback`** — framework-agnostic `on_step(optimizer)` hook for manual
  loops; logs telemetry to an in-memory list and exports via `to_csv()` /
  `to_jsonl()` / `export()`.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows PowerShell
pip install -e ".[dev,server]"
```

## Run the benchmark

Three-way comparison (Pure Adam vs DAEG PURE vs DAEG HYBRID) across label-noise
levels `[0.0, 0.2, 0.4, 0.6]`, writing `results/hybrid_benchmark.csv`:

```bash
python -m benchmarks.hybrid_benchmark --epochs 20
```

> The benchmark imports DAEG PURE from the sibling project via
> `sys.path.insert(0, r"D:\Daeg projects\daeg-pure")`.

A single-file Colab/Kaggle-ready variant that clones both `daeg-pure` and
`daeg-hybrid` from GitHub and runs CIFAR-10/CIFAR-100/tabular sweeps is in
`benchmark.py` (`python benchmark.py`).

## Run the API

Simplified standalone FastAPI app (no DB/auth; one in-process demo optimizer):

```bash
uvicorn api.main:app --port 8000
```

- `GET /hybrid/status` — current alpha/beta/state/confidence/grad_std snapshot
- `GET /hybrid/telemetry` — the `TelemetryCallback` log as a JSON list
- `POST /hybrid/train?steps=N` — advance the demo optimizer

## Run the Observatory

```bash
uvicorn web.observatory:app --port 8080
```

Open <http://localhost:8080/hybrid> for the live dashboard (alpha/beta balance bar,
cognitive state, grad_std), which polls the API's `/hybrid/telemetry`.

## Tests

```bash
pytest -v
```
