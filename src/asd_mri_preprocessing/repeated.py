"""Optional repeated-run cortical FC view, separate from primary surface FC."""

from __future__ import annotations

from collections.abc import Sequence
import numpy as np


def repeat_connectivity(
    runs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, Sequence[str]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate eligible runs for one participant in one Schaefer node order.

    Each tuple contains cleaned regional signals (frames x 400), the retained
    frame mask, a 400-element coverage array, and ordered region names.
    Caller has already selected runs using the acquisition-specific checks.
    Returns a Fisher-z matrix and per-edge run counts. Missing edges remain NaN.
    """
    if not runs:
        raise ValueError("At least one qualified run is required")
    names = tuple(runs[0][3])
    if len(names) != 400 or len(set(names)) != 400:
        raise ValueError("Expected 400 unique region labels")
    total = np.zeros((400, 400))
    count = np.zeros((400, 400), dtype=np.int32)
    frame_count = 0
    for signals, mask, coverage, regions in runs:
        signals = np.asarray(signals, dtype=float)
        mask = np.asarray(mask)
        coverage = np.asarray(coverage, dtype=float)
        if names != tuple(regions):
            raise ValueError("Region order differs between runs")
        if signals.ndim != 2 or signals.shape[1] != 400 or mask.shape != (signals.shape[0],):
            raise ValueError("Expected a time-by-400 matrix and a mask on the same time axis")
        if mask.dtype != bool or coverage.shape != (400,):
            raise ValueError("Expected a boolean mask and coverage for each region")
        if mask.sum() < 2:
            continue
        x = signals[mask]
        x = x - x.mean(axis=0)
        size = np.linalg.norm(x, axis=0)
        ok = (coverage >= 0.5) & (size > 1e-8) & np.isfinite(x).all(axis=0)
        if ok.sum() < 380:
            continue
        frame_count += len(x)
        q = x[:, ok] / size[ok]
        corr = np.clip(q.T @ q, -0.995, 0.995)
        total[np.ix_(ok, ok)] += np.arctanh(corr).astype(np.float32)
        count[np.ix_(ok, ok)] += 1
    if frame_count < 45:
        raise ValueError("Fewer than 45 retained frames in usable runs")
    mean = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
    np.fill_diagonal(count, 0)
    np.fill_diagonal(mean, 0.0)
    return mean.astype(np.float32), count
