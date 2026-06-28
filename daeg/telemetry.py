"""
daeg/telemetry.py — TelemetryCallback for DAEG HYBRID.

Framework-agnostic logging hook for manual PyTorch training loops. Call
``callback.on_step(optimizer)`` after each ``optimizer.step()`` to capture the
optimizer's live DAEG telemetry attributes (alpha, beta, current_state,
grad_std, confidence) into an in-memory list, with optional CSV / JSONL export.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


class TelemetryCallback:
    """Collects DAEG telemetry from an ``AdamWithDAEGModulation`` each step.

    Usage:
        cb = TelemetryCallback()
        for batch in loader:
            ...
            optimizer.step()
            cb.on_step(optimizer)
        cb.to_csv("telemetry.csv")
    """

    FIELDS = ("step", "alpha", "beta", "current_state", "grad_std", "confidence", "g_daeg")

    def __init__(self, csv_path: str | None = None, jsonl_path: str | None = None):
        self.records: list[dict] = []
        self.csv_path = csv_path
        self.jsonl_path = jsonl_path
        self._step = 0

    def on_step(self, optimizer) -> dict:
        """Capture one telemetry record from the optimizer. Returns the record."""
        self._step += 1
        record = {
            "step": getattr(optimizer, "_step_count", self._step),
            "alpha": float(getattr(optimizer, "alpha", 0.0)),
            "beta": float(getattr(optimizer, "beta", 0.0)),
            "current_state": getattr(optimizer, "current_state", "BALANCE"),
            "grad_std": float(getattr(optimizer, "grad_std", 0.0)),
            "confidence": float(getattr(optimizer, "confidence", 0.0)),
            "g_daeg": float(getattr(optimizer, "g_daeg", 1.0)),
        }
        self.records.append(record)

        if self.jsonl_path is not None:
            with open(self.jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        return record

    def latest(self) -> dict | None:
        return self.records[-1] if self.records else None

    def export(self) -> list[dict]:
        """Return the full in-memory log (list of dicts)."""
        return list(self.records)

    def to_csv(self, path: str | None = None) -> str:
        path = path or self.csv_path
        if path is None:
            raise ValueError("No CSV path provided.")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.FIELDS))
            writer.writeheader()
            for r in self.records:
                writer.writerow({k: r.get(k) for k in self.FIELDS})
        return path

    def to_jsonl(self, path: str) -> str:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(r) + "\n")
        return path

    def clear(self) -> None:
        self.records.clear()
        self._step = 0
