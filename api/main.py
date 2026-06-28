"""
api/main.py — DAEG HYBRID FastAPI gateway (simplified).

SIMPLIFICATION vs daeg-pure: this is a standalone, single-process app with no
database, no API-key auth, and no persistent sessions. It hosts ONE in-process
demo `AdamWithDAEGModulation` instance running a tiny background-trainable model
so the Observatory has live telemetry to show. Endpoints:

  GET /health            — liveness
  GET /hybrid/status     — PUBLIC snapshot: alpha/beta/confidence/g_daeg only.
                           Cognitive state (current_state) is intentionally
                           NOT exposed here -- see VISIBILITY CONTRACT in
                           daeg/hybrid.py. State detail lives in /hybrid/telemetry.
  GET /hybrid/telemetry  — the TelemetryCallback log as a JSON list (includes
                           current_state -- this is the sanctioned full-detail
                           / debug-trust-level endpoint)
  POST /hybrid/train     — run N optimizer steps on the demo model (advances telemetry)

Run:  uvicorn api.main:app --port 8000
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from daeg import AdamWithDAEGModulation, TelemetryCallback

app = FastAPI(title="DAEG HYBRID API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class _Demo:
    """A tiny live model + DAEG-hybrid optimizer + telemetry log."""

    def __init__(self):
        torch.manual_seed(0)
        self.model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
        self.opt = AdamWithDAEGModulation(self.model.parameters(), lr=1e-2)
        self.cb = TelemetryCallback()

    def train(self, steps: int = 1) -> None:
        for _ in range(steps):
            x = torch.randn(32, 8)
            y = torch.randint(0, 3, (32,))
            self.opt.zero_grad()
            loss = F.cross_entropy(self.model(x), y)
            loss.backward()
            self.opt.step()
            self.cb.on_step(self.opt)


demo = _Demo()
# Seed a few steps so the dashboard isn't empty on first load.
demo.train(steps=5)


@app.get("/health")
def health():
    return {"status": "ok", "version": "1.0.0", "steps": demo.opt._step_count}


@app.get("/hybrid/status")
def hybrid_status():
    """Public, lean snapshot. Intentionally omits `current_state` -- the raw
    cognitive state name is a telemetry/debug-trust-level detail, not part of
    the public surface. See /hybrid/telemetry for full detail."""
    snap = demo.opt.telemetry_snapshot()
    return {
        "step": snap["step"],
        "alpha": snap["alpha"],
        "beta": snap["beta"],
        "confidence": snap["confidence"],
        "g_daeg": snap["g_daeg"],
    }


@app.get("/hybrid/telemetry")
def hybrid_telemetry():
    return demo.cb.export()


@app.post("/hybrid/train")
def hybrid_train(steps: int = 10):
    demo.train(steps=steps)
    return {"trained_steps": steps, "total_steps": demo.opt._step_count,
            "latest": demo.cb.latest()}
