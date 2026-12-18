"""Explicit time-axis and jointly filtered nuisance regression contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.interpolate import CubicSpline
from scipy.signal import butter, detrend, sosfiltfilt

PROTOCOL = "surface-fc-nss-joint-filter-ols/2.0"


def recipe_fingerprint(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def implementation_identity() -> dict[str, str]:
    return {
        "protocol": PROTOCOL,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "temporal_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def align_nss(
    signals: np.ndarray, design: np.ndarray, outliers: np.ndarray, nss: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Accept full-length or already NSS-trimmed confounds; never infer other offsets."""
    signals = np.asarray(signals, dtype=float)
    nss = np.asarray(nss, dtype=bool)
    if nss.shape != (len(signals),):
        raise ValueError("NSS mask must use original BOLD time axis")
    indices = np.flatnonzero(nss)
    if not np.array_equal(indices, np.arange(len(indices))):
        raise ValueError("non-contiguous NSS: cannot infer a prefix time mapping")
    start = len(indices)
    if len(design) != len(outliers):
        raise ValueError("design and censor mask must have the same time axis")
    if len(design) == len(signals):
        design, outliers = design[start:], outliers[start:]
    elif len(design) != len(signals) - start:
        raise ValueError("confound time axis is neither original nor NSS-trimmed")
    return (
        signals[start:],
        np.asarray(design, dtype=float),
        np.asarray(outliers, dtype=bool),
        np.arange(start, len(signals)),
    )


def interpolate_censored(values: np.ndarray, retained: np.ndarray, tr: float) -> np.ndarray:
    """Cubic spline internally; closest retained value at censored run boundaries."""
    if retained.all():
        return values.copy()
    t = np.arange(len(values)) * tr
    idx = np.flatnonzero(retained)
    if len(idx) < 2:
        raise ValueError("at least two retained frames required")
    result = CubicSpline(t[retained], values[retained], axis=0)(t)
    result[: idx[0]] = result[idx[0]]
    result[idx[-1] + 1 :] = result[idx[-1]]
    return result


def joint_denoise(
    signals: np.ndarray,
    design: np.ndarray,
    outliers: np.ndarray,
    *,
    repetition_time: float,
    high_pass_hz: float = 0.01,
    low_pass_hz: float = 0.08,
    filter_order: int = 2,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], np.ndarray]:
    """XCP-D 26.1.1 operation order, applied to ROI series after NSS alignment.

    SVD projection removes the filtered design span with a declared numerical
    tolerance. Unlike unscaled lstsq it safely handles constants/redundancies.
    """
    y = np.asarray(signals, dtype=float)
    x = np.asarray(design, dtype=float)
    retained = ~np.asarray(outliers, dtype=bool)
    if y.ndim != 2 or x.ndim != 2 or len(x) != len(y) or retained.shape != (len(y),):
        raise ValueError("signals/design/mask time axes differ")
    if not np.isfinite(x).all():
        raise ValueError("confounds contain nonfinite values")
    if (
        repetition_time <= 0
        or not 0 < high_pass_hz < low_pass_hz < 0.5 / repetition_time
        or filter_order < 1
    ):
        raise ValueError("invalid temporal filter")
    if retained.sum() <= x.shape[1] + 2:
        raise ValueError("insufficient retained frames for nuisance regression")
    valid = np.isfinite(y).all(axis=0)
    if valid.sum() < 2:
        raise ValueError("fewer than two finite nodes")
    y = interpolate_censored(y[:, valid], retained, repetition_time)
    x = interpolate_censored(x, retained, repetition_time)
    y = detrend(y, axis=0, type="linear")
    x = detrend(x, axis=0, type="linear")
    sos = butter(
        filter_order,
        [high_pass_hz, low_pass_hz],
        btype="bandpass",
        fs=1 / repetition_time,
        output="sos",
    )
    y = sosfiltfilt(sos, y, axis=0, padtype="constant", padlen=len(y) - 1)
    x = sosfiltfilt(sos, x, axis=0, padtype="constant", padlen=len(x) - 1)
    # Explicit intercept keeps retained residuals centered for Pearson FC.
    fit_x = np.column_stack([np.ones(retained.sum()), x[retained]])
    norms = np.linalg.norm(fit_x, axis=0)
    active = norms > np.finfo(float).eps * max(1.0, float(norms.max()))
    u, singular, _ = np.linalg.svd(fit_x[:, active] / norms[active], full_matrices=False)
    rank = int(np.sum(singular > singular[0] * 1e-8))
    basis = u[:, :rank]
    clean = y[retained] - basis @ (basis.T @ y[retained])
    denominator = float(np.sum(clean**2))
    projection = float(np.sum((basis.T @ clean) ** 2) / max(denominator, np.finfo(float).tiny))
    output = np.full(signals.shape, np.nan)
    output[np.ix_(retained, valid)] = clean
    diagnostics = {
        "filtered_design_rank_with_intercept": rank,
        "nominal_regression_dof": int(retained.sum()) - rank,
        "filtered_nuisance_projection_energy_fraction": projection,
        "svd_relative_tolerance": 1e-8,
    }
    return output, retained, diagnostics, x
