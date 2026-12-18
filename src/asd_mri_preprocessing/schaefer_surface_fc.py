"""Generate MSN-aligned Schaefer cortical FC from retained fsaverage BOLD."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import nibabel as nib
import numpy as np
from nibabel.freesurfer.io import read_annot
from numpy.typing import NDArray
from .temporal import (
    PROTOCOL,
    align_nss,
    joint_denoise,
    implementation_identity,
    recipe_fingerprint,
)
from .surface_qc import assess_surface_qc


SUBJECT_SCHEMA = "schaefer400-cortical-fc-subject/1.0"
DATASET_SCHEMA = "schaefer400-cortical-fc-dataset/1.0"


@dataclass(frozen=True)
class SurfaceAtlas:
    names: tuple[str, ...]
    network_labels: tuple[str, ...]
    hemispheres: tuple[str, ...]
    lh_vertices: tuple[NDArray[np.int64], ...]
    rh_vertices: tuple[NDArray[np.int64], ...]
    node_order_sha256: str
    lh_vertex_count: int
    rh_vertex_count: int

    @property
    def node_count(self) -> int:
        return len(self.names)

    def validate(self) -> None:
        count = self.node_count
        if count < 2 or len(set(self.names)) != count:
            raise ValueError("surface atlas names must be non-empty and unique")
        if len(self.network_labels) != count or len(self.hemispheres) != count:
            raise ValueError("surface atlas metadata does not match node count")
        if len(self.lh_vertices) + len(self.rh_vertices) != count:
            raise ValueError("surface atlas vertex groups do not match node count")
        if any(item.size == 0 for item in (*self.lh_vertices, *self.rh_vertices)):
            raise ValueError("surface atlas contains an empty parcel")
        if order_sha256(self.names) != self.node_order_sha256:
            raise ValueError("surface atlas node order digest is inconsistent")


def sha256_file(path: str | Path) -> str:
    source = Path(path).resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"not a regular file: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def order_sha256(names: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def _source(path: Path, role: str) -> dict[str, Any]:
    source = path.resolve(strict=True)
    return {
        "path": str(source),
        "role": role,
        "sha256": sha256_file(source),
        "size_bytes": source.stat().st_size,
    }


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".json", dir=path.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        Path(name).replace(path)
    except Exception:
        Path(name).unlink(missing_ok=True)
        raise


def _atomic_npz(path: Path, **arrays: NDArray[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _publish_directory(
    temporary: Path,
    destination: Path,
    *,
    attempts: int = 6,
    delay_seconds: float = 0.5,
) -> None:
    """Retry a Windows atomic directory publish when scanners hold a brief lock."""

    if attempts < 1 or delay_seconds < 0:
        raise ValueError("invalid directory publish retry policy")
    for attempt in range(1, attempts + 1):
        try:
            temporary.replace(destination)
            return
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(delay_seconds)


def _read_tsv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if reader.fieldnames is None:
                raise ValueError(f"TSV has no header: {path}")
            return [dict(row) for row in reader]
    except (OSError, UnicodeError, csv.Error) as error:
        raise ValueError(f"cannot read TSV: {path}") from error


def _annotation_parcels(
    annotation_path: Path,
    expected_names: Sequence[str],
) -> tuple[tuple[NDArray[np.int64], ...], int]:
    labels, _, raw_names = read_annot(annotation_path, orig_ids=False)
    decoded = [item.decode("utf-8") for item in raw_names]
    by_name = {name: index for index, name in enumerate(decoded)}
    if len(by_name) != len(decoded):
        raise ValueError("Duplicate labels in surface annotation")
    missing = [name for name in expected_names if name not in by_name]
    if missing:
        raise ValueError(f"annotation lacks expected parcels: {missing[:5]}")
    return tuple(
        np.flatnonzero(labels == by_name[name]).astype(np.int64) for name in expected_names
    ), len(labels)


def load_surface_atlas(
    lh_annotation: str | Path,
    rh_annotation: str | Path,
    node_table: str | Path,
) -> SurfaceAtlas:
    """Load the exact surface order already used by the seven-feature MSN."""

    left = Path(lh_annotation).resolve(strict=True)
    right = Path(rh_annotation).resolve(strict=True)
    table = Path(node_table).resolve(strict=True)
    rows = _read_tsv(table)
    if not rows:
        raise ValueError("node table is empty")
    indices = [int(row["index"]) for row in rows]
    if indices != list(range(1, len(rows) + 1)):
        raise ValueError("node table indices must be ordered and one-based")
    names = tuple(row["name"] for row in rows)
    networks = tuple(row["network_label"] for row in rows)
    hemispheres = tuple(row["hemisphere"] for row in rows)
    left_names = [name for name, hemi in zip(names, hemispheres) if hemi == "lh"]
    right_names = [name for name, hemi in zip(names, hemispheres) if hemi == "rh"]
    if len(left_names) + len(right_names) != len(names):
        raise ValueError("node table contains a non-cortical hemisphere label")
    if tuple(left_names + right_names) != names:
        raise ValueError("Use left-then-right node order")
    lnodes, nl = _annotation_parcels(left, left_names)
    rnodes, nr = _annotation_parcels(right, right_names)
    atlas = SurfaceAtlas(
        names=names,
        network_labels=networks,
        hemispheres=hemispheres,
        lh_vertices=lnodes,
        lh_vertex_count=nl,
        rh_vertices=rnodes,
        rh_vertex_count=nr,
        node_order_sha256=order_sha256(names),
    )
    atlas.validate()
    return atlas


def _gifti_matrix(path: Path, expected_vertices: int) -> NDArray[np.float32]:
    image = nib.load(path)
    data = np.asarray(image.agg_data(), dtype=np.float32)
    if data.ndim != 2:
        raise ValueError(f"surface BOLD must be two-dimensional: {path}")
    if data.shape[0] == expected_vertices:
        return data
    if data.shape[1] == expected_vertices:
        return data.T
    raise ValueError(f"surface BOLD vertex count differs from annotation: {path}, {data.shape}")


def _hemisphere_means(
    path: Path,
    parcels: Sequence[NDArray[np.int64]],
    expected_vertices: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int32]]:
    # The final vertices may belong to the medial wall.
    data = _gifti_matrix(path, expected_vertices)
    timepoints = data.shape[1]
    timeseries = np.full((timepoints, len(parcels)), np.nan, dtype=np.float64)
    coverage = np.zeros(len(parcels), dtype=np.float64)
    covered_vertices = np.zeros(len(parcels), dtype=np.int32)
    for index, vertices in enumerate(parcels):
        values = data[vertices]
        finite = np.all(np.isfinite(values), axis=1)
        if timepoints >= 2:
            finite &= np.std(values, axis=1, ddof=0) > np.finfo(np.float32).eps
        covered_vertices[index] = int(finite.sum())
        coverage[index] = covered_vertices[index] / vertices.size
        if np.any(finite):
            timeseries[:, index] = np.mean(values[finite], axis=0, dtype=np.float64)
    return timeseries, coverage, covered_vertices


def extract_surface_roi_timeseries(
    left_path: str | Path,
    right_path: str | Path,
    atlas: SurfaceAtlas,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int32]]:
    left, left_coverage, left_counts = _hemisphere_means(
        Path(left_path).resolve(strict=True), atlas.lh_vertices, atlas.lh_vertex_count
    )
    right, right_coverage, right_counts = _hemisphere_means(
        Path(right_path).resolve(strict=True), atlas.rh_vertices, atlas.rh_vertex_count
    )
    if left.shape[0] != right.shape[0]:
        raise ValueError("left and right surface BOLD have different timepoints")
    return (
        np.column_stack([left, right]),
        np.concatenate([left_coverage, right_coverage]),
        np.concatenate([left_counts, right_counts]),
    )


def _numeric_table(path: Path) -> tuple[tuple[str, ...], NDArray[np.float64]]:
    rows = _read_tsv(path)
    if not rows:
        raise ValueError(f"numeric TSV contains no rows: {path}")
    columns = tuple(rows[0])
    values = np.empty((len(rows), len(columns)), dtype=np.float64)
    for row_index, row in enumerate(rows):
        for column_index, column in enumerate(columns):
            token = str(row[column]).strip()
            if token in {"", "n/a", "NaN", "nan"}:
                raise ValueError(
                    f"missing numeric value in {path}: row {row_index}, column {column}"
                )
            else:
                values[row_index, column_index] = float(token)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"numeric TSV contains non-finite values: {path}")
    return columns, values


def _outlier_mask(path: Path, timepoints: int) -> NDArray[np.bool_]:
    _, values = _numeric_table(path)
    if values.shape[0] != timepoints:
        raise ValueError("outlier mask length differs from surface BOLD")
    return np.any(values > 0, axis=1)


def denoise_roi_timeseries(
    timeseries: NDArray[np.float64],
    design: NDArray[np.float64],
    outliers: NDArray[np.bool_],
    *,
    repetition_time: float,
    high_pass_hz: float = 0.01,
    low_pass_hz: float = 0.08,
    filter_order: int = 2,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Jointly interpolate/filter signals and confounds, then regress retained frames.

    Callers must remove NSS and align time indices before this function.
    """
    output, retained, _, _ = joint_denoise(
        timeseries,
        design,
        outliers,
        repetition_time=repetition_time,
        high_pass_hz=high_pass_hz,
        low_pass_hz=low_pass_hz,
        filter_order=filter_order,
    )
    return output, retained


def connectivity_from_timeseries(
    timeseries: NDArray[np.float64],
    retained_frames: NDArray[np.bool_],
    node_mask: NDArray[np.bool_],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
    signals = np.asarray(timeseries, dtype=np.float64)
    retained = np.asarray(retained_frames, dtype=bool)
    valid = np.asarray(node_mask, dtype=bool).copy()
    if signals.ndim != 2 or retained.shape != (signals.shape[0],):
        raise ValueError("timeseries and retained frame mask do not align")
    if valid.shape != (signals.shape[1],):
        raise ValueError("node mask does not align with timeseries")
    valid &= np.all(np.isfinite(signals[retained]), axis=0)
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size:
        scales = np.std(signals[retained][:, valid_indices], axis=0, ddof=0)
        valid[valid_indices] &= scales > np.finfo(np.float64).eps
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size < 2:
        raise ValueError("fewer than two nodes remain for FC")
    pearson = np.full((valid.size, valid.size), np.nan, dtype=np.float64)
    block = np.corrcoef(signals[retained][:, valid_indices], rowvar=False)
    block = np.clip(0.5 * (block + block.T), -1.0, 1.0)
    np.fill_diagonal(block, 0.0)
    pearson[np.ix_(valid_indices, valid_indices)] = block
    fisher = np.full_like(pearson, np.nan)
    transformed = np.arctanh(np.clip(block, -1.0 + 1e-7, 1.0 - 1e-7))
    np.fill_diagonal(transformed, 0.0)
    fisher[np.ix_(valid_indices, valid_indices)] = transformed
    return pearson.astype(np.float32), fisher.astype(np.float32), valid


def _one(root: Path, pattern: str, *, role: str) -> Path:
    matches = sorted(path for path in root.glob(pattern) if path.is_file())
    if len(matches) != 1:
        raise ValueError(
            f"expected one {role} matching {pattern!r} under {root}; found {len(matches)}"
        )
    return matches[0]


def discover_subject_inputs(
    derivatives_root: str | Path,
    site_id: str,
    subject_id: str,
) -> dict[str, Path]:
    root = Path(derivatives_root).resolve(strict=True)
    fmriprep = root / "fmriprep" / site_id / subject_id / "func"
    xcp = root / "xcp_d_nogsr" / site_id / subject_id / "func"
    return {
        "fmriprep_confounds": _one(
            fmriprep, "*_desc-confounds_timeseries.tsv", role="fMRIPrep confounds"
        ),
        "motion": _one(xcp, "*_motion.tsv", role="XCP-D motion"),
        "left_surface_bold": _one(
            fmriprep,
            "*_hemi-L_space-fsaverage_bold.func.gii",
            role="left fsaverage BOLD",
        ),
        "right_surface_bold": _one(
            fmriprep,
            "*_hemi-R_space-fsaverage_bold.func.gii",
            role="right fsaverage BOLD",
        ),
        "design": _one(xcp, "*_desc-preproc_design.tsv", role="XCP-D design"),
        "outliers": _one(xcp, "*_outliers.tsv", role="XCP-D outliers"),
        "denoised_sidecar": _one(
            xcp,
            "*_space-MNI152NLin2009cAsym_res-2_desc-denoised_bold.json",
            role="XCP-D denoised BOLD sidecar",
        ),
        "linc_qc": _one(
            xcp,
            "*_space-MNI152NLin2009cAsym_desc-linc_qc.tsv",
            role="LINC QC",
        ),
    }


def _linc_qc(path: Path) -> dict[str, float | int]:
    rows = _read_tsv(path)
    if len(rows) != 1:
        raise ValueError("LINC QC table must contain one row")
    row = rows[0]
    return {
        "mean_fd_mm": float(row["mean_fd"]),
        "num_censored_volumes": int(float(row["num_censored_volumes"])),
        "num_retained_volumes": int(float(row["num_retained_volumes"])),
    }


def generate_subject_artifact(
    *,
    derivatives_root: str | Path,
    site_id: str,
    subject_id: str,
    atlas: SurfaceAtlas,
    atlas_sources: Sequence[dict[str, Any]],
    output_directory: str | Path,
    coverage_threshold: float = 0.95,
    minimum_valid_node_fraction: float = 0.95,
    maximum_mean_fd_mm: float = 0.2,
    minimum_retained_volumes: int = 100,
    minimum_retained_fraction: float = 0.8,
) -> dict[str, Any]:
    for value in (site_id, subject_id):
        if not value or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            for c in value
        ):
            raise ValueError(
                "Use simple alphanumeric site/subject labels, with underscores or hyphens."
            )
    destination = Path(output_directory).resolve()
    policy_path = Path(__file__).with_name("surface_fc_auto_qc_v2.json")
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    for atlas_source in atlas_sources:
        if sha256_file(atlas_source["path"]) != atlas_source["sha256"]:
            raise ValueError("atlas source hash differs from supplied provenance")
    files = discover_subject_inputs(derivatives_root, site_id, subject_id)
    request = {
        **implementation_identity(),
        "surface_code_sha256": sha256_file(__file__),
        "inputs": {role: sha256_file(path) for role, path in files.items()},
        "atlas_order": atlas.node_order_sha256,
        "atlas_sources": list(atlas_sources),
        "auto_qc_policy_sha256": sha256_file(policy_path),
        "auto_qc_code_sha256": sha256_file(Path(__file__).with_name("surface_qc.py")),
        "qc": [
            coverage_threshold,
            minimum_valid_node_fraction,
            maximum_mean_fd_mm,
            minimum_retained_volumes,
            minimum_retained_fraction,
        ],
    }
    fingerprint = recipe_fingerprint(request)
    if destination.exists():
        existing = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        if existing.get("processing_fingerprint") != fingerprint:
            raise ValueError("existing FC recipe differs or is legacy; use a new output directory")
        result = verify_subject_artifact(destination, verify_sources=False)
        result["generation_status"] = "reused"
        return result
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        raw_timeseries, coverage, covered_vertices = extract_surface_roi_timeseries(
            files["left_surface_bold"], files["right_surface_bold"], atlas
        )
        design_columns, design = _numeric_table(files["design"])
        outliers = _outlier_mask(files["outliers"], design.shape[0])
        original_outliers = outliers.copy()
        confound_rows = _read_tsv(files["fmriprep_confounds"])
        nss_columns = [c for c in confound_rows[0] if c.startswith("non_steady_state_outlier")]
        nss = np.asarray([any(float(row[c]) > 0 for c in nss_columns) for row in confound_rows])
        original_timepoints = len(raw_timeseries)
        raw_timeseries, design, outliers, original_frame_index = align_nss(
            raw_timeseries, design, outliers, nss
        )
        sidecar = json.loads(files["denoised_sidecar"].read_text(encoding="utf-8"))
        repetition_time = float(sidecar["RepetitionTime"])
        filter_metadata = sidecar.get("SoftwareFilters", {}).get("Bandpass filter", {})
        high_pass = float(filter_metadata.get("High-pass cutoff (Hz)", 0.01))
        low_pass = float(filter_metadata.get("Low-pass cutoff (Hz)", 0.08))
        filter_order = int(filter_metadata.get("Filter order", 2))
        node_mask = coverage >= coverage_threshold
        raw_for_denoising = raw_timeseries.copy()
        raw_for_denoising[:, ~node_mask] = np.nan
        denoised, retained, diagnostics, filtered_design = joint_denoise(
            raw_for_denoising,
            design,
            outliers,
            repetition_time=repetition_time,
            high_pass_hz=high_pass,
            low_pass_hz=low_pass,
            filter_order=filter_order,
        )
        pearson, fisher, final_mask = connectivity_from_timeseries(denoised, retained, node_mask)
        denoised[:, ~final_mask] = np.nan
        raw_timeseries[:, ~final_mask] = np.nan
        arrays_path = temporary / "connectomes.npz"
        _atomic_npz(
            arrays_path,
            fc_pearson=pearson,
            fc_fisher_z=fisher,
            fc_node_mask=final_mask,
            fc_coverage=coverage.astype(np.float32),
            fc_covered_vertices=covered_vertices,
            roi_timeseries_preprocessed=raw_timeseries.astype(np.float32),
            roi_timeseries_denoised=denoised.astype(np.float32),
            retained_frame_mask=retained,
            original_frame_index=original_frame_index,
            original_nss_mask=nss,
            filtered_nuisance_design=filtered_design,
        )
        qc = _linc_qc(files["linc_qc"])
        if qc["num_censored_volumes"] != int(original_outliers.sum()):
            raise ValueError("LINC QC and outlier mask censor counts differ")
        if qc["num_retained_volumes"] != int((~original_outliers).sum()):
            raise ValueError("LINC QC and retained frame counts differ")
        qc["num_censored_volumes"] = int(outliers.sum())
        qc["num_retained_volumes"] = int(retained.sum())
        qc["original_timepoints"] = original_timepoints
        qc["nss_removed"] = int(nss.sum())
        qc["nss_retained"] = 0
        motion_rows = _read_tsv(files["motion"])
        fd = np.asarray([float(row["framewise_displacement"]) for row in motion_rows])
        if len(fd) == original_timepoints:
            fd = fd[original_frame_index]
        elif len(fd) != len(retained):
            raise ValueError("motion frame indices do not align after NSS removal")
        qc["mean_fd_mm"] = float(fd.mean())
        valid_fraction = float(final_mask.mean())
        retained_fraction = float(retained.mean())
        reasons: list[str] = []
        if valid_fraction < minimum_valid_node_fraction:
            reasons.append("valid_node_fraction_below_threshold")
        if float(qc["mean_fd_mm"]) > maximum_mean_fd_mm:
            reasons.append("mean_fd_above_threshold")
        if int(qc["num_retained_volumes"]) < minimum_retained_volumes:
            reasons.append("retained_volumes_below_threshold")
        if retained_fraction < minimum_retained_fraction:
            reasons.append("retained_fraction_below_threshold")
        edges = pearson[np.ix_(final_mask, final_mask)][np.triu_indices(int(final_mask.sum()), 1)]
        eigenvalues = np.linalg.eigvalsh(
            pearson[np.ix_(final_mask, final_mask)].astype(float) + np.eye(int(final_mask.sum()))
        )
        run = longest = 0
        for censored in outliers:
            run = run + 1 if censored else 0
            longest = max(longest, run)
        metrics = {
            **diagnostics,
            "mean_fd_mm": qc["mean_fd_mm"],
            "retained_frames": int(retained.sum()),
            "retained_fraction": retained_fraction,
            "valid_node_fraction": valid_fraction,
            "nss_retained": 0,
            "longest_censor_gap_seconds": longest * repetition_time,
            "mean_fc": float(edges.mean()),
            "top_mode_energy_fraction": float(eigenvalues[-1] ** 2 / np.sum(eigenvalues**2)),
        }
        linc = _read_tsv(files["linc_qc"])[0]
        for name in ("coreg_dice", "coreg_overlap", "norm_dice", "norm_overlap"):
            metrics[name] = float(linc[name]) if linc.get(name) else None
        auto_qc = assess_surface_qc(metrics, policy)
        sources = [
            *atlas_sources,
            *(_source(path, role) for role, path in files.items()),
        ]
        manifest = {
            "schema_version": SUBJECT_SCHEMA,
            "processing_protocol": PROTOCOL,
            "processing_fingerprint": fingerprint,
            "processing_recipe": request,
            "subject_id": subject_id,
            "site_id": site_id,
            "diagnosis_label_read": False,
            "arrays": {
                "path": "connectomes.npz",
                "sha256": sha256_file(arrays_path),
                "fc_shape": list(pearson.shape),
                "timeseries_shape": list(denoised.shape),
            },
            "atlas": {
                "name": "Schaefer2018_400Parcels_7Networks_order",
                "space": "fsaverage",
                "node_count": atlas.node_count,
                "node_order_sha256": atlas.node_order_sha256,
                "node_names": list(atlas.names),
                "network_labels": list(atlas.network_labels),
            },
            "method": {
                "surface_source": "fMRIPrep preprocessed fsaverage GIFTI BOLD",
                "parcel_estimator": "mean_across_finite_nonconstant_annotated_vertices",
                "nuisance_design": list(design_columns),
                "nss_policy": "fmriprep_prefix_removed_before_denoising",
                "nuisance_fit": "jointly_filtered_design_SVD_projection_with_intercept",
                "censor_interpolation": "BOLD_and_design_cubic_spline_boundary_nearest_before_joint_filter",
                "temporal_filter": {
                    "type": "Butterworth bandpass sosfiltfilt",
                    "order": filter_order,
                    "high_pass_hz": high_pass,
                    "low_pass_hz": low_pass,
                    "repetition_time_seconds": repetition_time,
                },
                "connectivity": "Pearson correlation on uncensored filtered ROI time series",
                "compatibility": (
                    "reuses retained XCP-D design/outlier/filter parameters; "
                    "surface ROI reconstruction is not an XCP-D native Schaefer output"
                ),
            },
            "qc": {
                **qc,
                "timepoints": int(raw_timeseries.shape[0]),
                "retained_fraction": retained_fraction,
                "coverage_threshold": coverage_threshold,
                "valid_nodes": int(final_mask.sum()),
                "total_nodes": atlas.node_count,
                "valid_node_fraction": valid_fraction,
                "minimum_valid_node_fraction": minimum_valid_node_fraction,
                "maximum_mean_fd_mm": maximum_mean_fd_mm,
                "minimum_retained_volumes": minimum_retained_volumes,
                "minimum_retained_fraction": minimum_retained_fraction,
                "readiness_scope": (
                    "fsaverage_surface_vertex_coverage_plus_linc_temporal_qc; "
                    "not interchangeable with MNI volume-atlas coverage"
                ),
                **metrics,
                **auto_qc,
                "surface_model_ready": not reasons and auto_qc["surface_model_ready"],
                "surface_failure_reasons": reasons,
            },
            "sources": sources,
            "scientific_boundary": (
                "Subject-level cortical FC only. Coverage failure remains a mask; "
                "this artifact does not establish abnormality or diagnosis."
            ),
        }
        _atomic_json(temporary / "manifest.json", manifest)
        _publish_directory(temporary, destination)
    except Exception:
        failure_root = destination.parent / "failures"
        failure_root.mkdir(parents=True, exist_ok=True)
        temporary.replace(failure_root / f"run-{uuid.uuid4().hex[:8]}")
        raise
    result = verify_subject_artifact(destination, verify_sources=False)
    result["generation_status"] = "generated"
    return result


def _invalid_rows_are_nan(matrix: NDArray[np.float32], mask: NDArray[np.bool_]) -> bool:
    invalid = ~mask
    return bool(np.all(np.isnan(matrix[invalid])) and np.all(np.isnan(matrix[:, invalid])))


def verify_subject_artifact(
    directory: str | Path,
    *,
    verify_sources: bool = False,
) -> dict[str, Any]:
    root = Path(directory).resolve(strict=True)
    manifest_path = root / "manifest.json"
    arrays_path = root / "connectomes.npz"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SUBJECT_SCHEMA:
        raise ValueError(f"unexpected subject schema: {root}")
    if sha256_file(arrays_path) != manifest["arrays"]["sha256"]:
        raise ValueError(f"array hash mismatch: {root}")
    if manifest.get("processing_protocol") == PROTOCOL:
        if recipe_fingerprint(manifest["processing_recipe"]) != manifest["processing_fingerprint"]:
            raise ValueError("processing recipe fingerprint mismatch")
        with np.load(arrays_path, allow_pickle=False) as temporal_arrays:
            original = temporal_arrays["original_frame_index"]
            nss = temporal_arrays["original_nss_mask"]
            if original.ndim != 1 or not np.issubdtype(original.dtype, np.integer):
                raise ValueError("invalid original frame mapping")
            if not np.array_equal(original, np.arange(int(nss.sum()), len(nss))):
                raise ValueError("non-contiguous or incorrect NSS frame mapping")
            if np.any(nss[original]):
                raise ValueError("NSS remains in corrected time axis")
    with np.load(arrays_path, allow_pickle=False) as arrays:
        pearson = np.asarray(arrays["fc_pearson"], dtype=np.float32)
        fisher = np.asarray(arrays["fc_fisher_z"], dtype=np.float32)
        mask = np.asarray(arrays["fc_node_mask"], dtype=bool)
        coverage = np.asarray(arrays["fc_coverage"], dtype=np.float32)
        denoised = np.asarray(arrays["roi_timeseries_denoised"], dtype=np.float32)
        retained = np.asarray(arrays["retained_frame_mask"], dtype=bool)
    node_count = int(manifest["atlas"]["node_count"])
    if pearson.shape != (node_count, node_count) or fisher.shape != pearson.shape:
        raise ValueError(f"unexpected FC shape: {root}")
    if mask.shape != (node_count,) or coverage.shape != (node_count,):
        raise ValueError(f"unexpected mask/coverage shape: {root}")
    if denoised.shape[1] != node_count or retained.shape != (denoised.shape[0],):
        raise ValueError(f"unexpected time-series shape: {root}")
    valid = np.flatnonzero(mask)
    if valid.size < 2:
        raise ValueError(f"fewer than two valid nodes: {root}")
    pearson_block = pearson[np.ix_(valid, valid)]
    fisher_block = fisher[np.ix_(valid, valid)]
    if not np.all(np.isfinite(pearson_block)) or not np.all(np.isfinite(fisher_block)):
        raise ValueError(f"valid FC contains non-finite values: {root}")
    if not np.allclose(pearson_block, pearson_block.T, rtol=0, atol=1e-6):
        raise ValueError(f"Pearson FC is asymmetric: {root}")
    if not np.allclose(fisher_block, fisher_block.T, rtol=0, atol=1e-6):
        raise ValueError(f"Fisher-z FC is asymmetric: {root}")
    if np.max(np.abs(pearson_block)) > 1.0 + 1e-6:
        raise ValueError(f"Pearson FC exceeds correlation bounds: {root}")
    if not np.allclose(np.diag(pearson_block), 0.0, atol=1e-7):
        raise ValueError(f"Pearson diagonal is not zero: {root}")
    if not np.allclose(np.diag(fisher_block), 0.0, atol=1e-7):
        raise ValueError(f"Fisher diagonal is not zero: {root}")
    if not _invalid_rows_are_nan(pearson, mask) or not _invalid_rows_are_nan(fisher, mask):
        raise ValueError(f"invalid FC nodes are not NaN-masked: {root}")
    if np.any((coverage < 0) | (coverage > 1)):
        raise ValueError(f"coverage lies outside [0,1]: {root}")
    if not np.all(np.isnan(denoised[~retained])):
        raise ValueError(f"censored frames are not NaN in denoised series: {root}")
    if manifest.get("processing_protocol") == PROTOCOL:
        recomputed, transformed, _ = connectivity_from_timeseries(denoised, retained, mask)
        if not np.allclose(recomputed, pearson, atol=1e-6, equal_nan=True):
            raise ValueError("stored FC differs from retained time-series correlation")
        if not np.allclose(transformed, fisher, atol=1e-5, equal_nan=True):
            raise ValueError("stored Fisher FC differs from retained time-series correlation")
    names = tuple(manifest["atlas"]["node_names"])
    if len(names) != node_count or order_sha256(names) != manifest["atlas"]["node_order_sha256"]:
        raise ValueError(f"node order digest mismatch: {root}")
    source_files_verified = 0
    if verify_sources:
        for source in manifest["sources"]:
            if sha256_file(source["path"]) != source["sha256"]:
                raise ValueError(f"source hash changed: {source['path']}")
            source_files_verified += 1
    return {
        "valid": True,
        "subject_id": manifest["subject_id"],
        "site_id": manifest["site_id"],
        "node_count": node_count,
        "valid_node_count": int(mask.sum()),
        "retained_frames": int(retained.sum()),
        "node_order_sha256": manifest["atlas"]["node_order_sha256"],
        "surface_model_ready": bool(
            manifest["qc"].get(
                "surface_model_ready",
                manifest["qc"].get("strict_model_ready", False),
            )
        ),
        "source_files_verified": source_files_verified,
    }
