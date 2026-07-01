# DAEG HYBRID

Adam optimizer with DAEG gradient modulation — a drop-in replacement, one line change, no architecture modifications required.

Copyright (c) 2026 Pavlov Kirill Leonidovich <itorusat@gmail.com>
All rights reserved. See LICENSE.

## Install

```bash
pip install -e .
```

## Usage

Real example, adapted from the training loop in `tests/test_hybrid.py`:

```python
import torch
import torch.nn.functional as F
from daeg import AdamWithDAEGModulation

model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
optimizer = AdamWithDAEGModulation(model.parameters(), lr=1e-3)

for x, y in dataloader:
    optimizer.zero_grad()
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()
```

`AdamWithDAEGModulation` is a `torch.optim.Adam` subclass — the constructor
signature and `step()` behavior match Adam exactly. `drop_in_replace(adam)`
converts an existing `torch.optim.Adam` instance in place. After each
`step()`, `telemetry_snapshot()` exposes `alpha`/`beta` (Continuum
active/passive depth), `current_state` (one of 10 DAEG states),
`grad_std`, and `confidence`.

## Tests

```bash
pip install pytest torch
python -m pytest tests/ -v
```

26/26 passing — covers Adam API compatibility, `drop_in_replace`,
`HybridLRScheduler`, `TelemetryCallback` (in-memory log + CSV/JSONL
export), and the `g_daeg` bound that keeps DAEG_HYBRID numerically
identical to plain Adam when `g_daeg=1.0`.

## Status

Experimental / research-stage. Gradient-modulation math and Adam-API
compatibility are covered by the test suite above. No production API or
web dashboard ships in this repo (removed as unused scaffolding); no
benchmark numbers are published here — they depend on a sibling
`daeg-pure` checkout path that no longer exists in this repo's history.

## Contact

itorusat@gmail.com
