"""Construct model-ready MSN and FC derivatives from regional measurements."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _finite_matrix(values: ArrayLike, name: str) -> NDArray[np.float64]:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def standardize_morphometry_across_regions(
    morphometry: ArrayLike,
) -> NDArray[np.float64]:
    """Z-score each morphometric feature across regions within one subject."""

    matrix = _finite_matrix(morphometry, "morphometry")
    if matrix.shape[0] < 3 or matrix.shape[1] < 2:
        raise ValueError("morphometry requires at least 3 regions and 2 features")
    means = matrix.mean(axis=0, keepdims=True)
    scales = matrix.std(axis=0, ddof=0, keepdims=True)
    if np.any(scales <= np.finfo(float).eps):
        raise ValueError("each morphometric feature must vary across regions")
    return (matrix - means) / scales


def build_morphometric_similarity(morphometry: ArrayLike) -> NDArray[np.float64]:
    """Build a weighted, signed individual MSN from regional feature profiles."""

    standardized = standardize_morphometry_across_regions(morphometry)
    row_scales = standardized.std(axis=1, ddof=0)
    if np.any(row_scales <= np.finfo(float).eps):
        raise ValueError("each region must vary across morphometric features")
    network = np.corrcoef(standardized)
    if not np.all(np.isfinite(network)):
        raise ValueError("MSN construction produced non-finite correlations")
    network = np.clip((network + network.T) / 2.0, -1.0, 1.0)
    np.fill_diagonal(network, 0.0)
    return network


def build_functional_connectivity(
    timeseries: ArrayLike,
    *,
    valid_frames: ArrayLike | None = None,
    minimum_frames: int = 30,
) -> NDArray[np.float64]:
    """Build a Fisher-z FC matrix from denoised ROI time series."""

    signals = _finite_matrix(timeseries, "timeseries")
    if signals.shape[1] < 2:
        raise ValueError("timeseries requires at least two regions")
    if valid_frames is not None:
        mask = np.asarray(valid_frames, dtype=bool)
        if mask.ndim != 1 or mask.shape[0] != signals.shape[0]:
            raise ValueError("valid_frames must match the number of time points")
        signals = signals[mask]
    if signals.shape[0] < minimum_frames:
        raise ValueError(f"only {signals.shape[0]} valid frames; minimum_frames={minimum_frames}")
    if np.any(signals.std(axis=0, ddof=0) <= np.finfo(float).eps):
        raise ValueError("each ROI time series must have non-zero variance")

    correlation = np.corrcoef(signals, rowvar=False)
    correlation = np.clip(correlation, -1.0 + 1e-7, 1.0 - 1e-7)
    fisher = np.arctanh(correlation)
    fisher = (fisher + fisher.T) / 2.0
    np.fill_diagonal(fisher, 0.0)
    return fisher


def mean_node_connectivity(adjacency: ArrayLike) -> NDArray[np.float64]:
    """Mean signed edge weight per node, excluding the diagonal."""

    matrix = _finite_matrix(adjacency, "adjacency")
    if matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 2:
        raise ValueError("adjacency must be a square matrix with at least two nodes")
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    return off_diagonal.sum(axis=1) / (matrix.shape[0] - 1)


def summarize_network_connectivity(
    adjacency: ArrayLike,
    network_labels: Sequence[str],
) -> dict[str, float]:
    """Compute within- and between-network mean edge weights."""

    matrix = _finite_matrix(adjacency, "adjacency")
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be square")
    labels = np.asarray(network_labels, dtype=str)
    if labels.ndim != 1 or labels.shape[0] != matrix.shape[0]:
        raise ValueError("network_labels must match adjacency nodes")

    unique = list(dict.fromkeys(labels.tolist()))
    result: dict[str, float] = {}
    for index, first in enumerate(unique):
        first_nodes = np.flatnonzero(labels == first)
        if first_nodes.size >= 2:
            block = matrix[np.ix_(first_nodes, first_nodes)]
            triangle = block[np.triu_indices(first_nodes.size, k=1)]
            result[f"within:{first}"] = float(triangle.mean())
        for second in unique[index + 1 :]:
            second_nodes = np.flatnonzero(labels == second)
            block = matrix[np.ix_(first_nodes, second_nodes)]
            result[f"between:{first}|{second}"] = float(block.mean())
    return result
