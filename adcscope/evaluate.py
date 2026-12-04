"""정답(ground_truth.json) 대비 탐지 성능 평가."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .glitch import GlitchEvent


def load_truth(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["events"]


def evaluate(events: list[GlitchEvent], truth: list[dict], tol: int = 64) -> dict:
    """구간이 tol 샘플 이내로 겹치면 같은 이벤트로 본다."""
    ts = np.array([t["start"] for t in truth])
    te = np.array([t["end"] for t in truth])
    hit_truth = np.zeros(len(truth), dtype=bool)
    tp = 0
    kind_ok = 0
    for ev in events:
        ov = np.flatnonzero((ts - tol < ev.end) & (te + tol > ev.start))
        if ov.size:
            tp += 1
            hit_truth[ov] = True
            if any(truth[i]["kind"] == ev.kind for i in ov):
                kind_ok += 1
    fp = len(events) - tp
    fn = int((~hit_truth).sum())
    prec = tp / len(events) if events else 0.0
    rec = hit_truth.mean() if truth else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    missed = [truth[i] for i in np.flatnonzero(~hit_truth)]
    return {
        "truth_events": len(truth),
        "detected_events": len(events),
        "true_positive": tp,
        "false_positive": fp,
        "missed": fn,
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "kind_accuracy": round(kind_ok / tp, 4) if tp else 0.0,
        "missed_examples": missed[:5],
    }
