from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np
from nibabel.freesurfer.io import write_annot

from asd_mri_preprocessing import schaefer_surface_fc
from asd_mri_preprocessing.schaefer_surface_fc import (
    connectivity_from_timeseries,
    denoise_roi_timeseries,
    generate_subject_artifact,
    load_surface_atlas,
    verify_subject_artifact,
)


def _write_tsv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _write_gifti(path: Path, data: np.ndarray) -> None:
    image = nib.gifti.GiftiImage()
    for timepoint in range(data.shape[1]):
        image.add_gifti_data_array(nib.gifti.GiftiDataArray(data[:, timepoint].astype(np.float32)))
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, path)


def _write_annotation(path: Path, names: list[str]) -> None:
    labels = np.asarray([1, 1, 2, 2, 0, 0, 1, 2], dtype=np.int32)
    ctab = np.asarray(
        [
            [0, 0, 0, 0],
            [25, 50, 75, 0],
            [100, 125, 150, 0],
        ],
        dtype=np.int32,
    )
    write_annot(
        path,
        labels,
        ctab,
        [
            b"Background+FreeSurfer_Defined_Medial_Wall",
            names[0].encode("utf-8"),
            names[1].encode("utf-8"),
        ],
        fill_ctab=True,
    )


def test_denoising_and_masked_connectivity() -> None:
    rng = np.random.default_rng(5)
    timepoints = 120
    base = rng.normal(size=timepoints)
    signals = np.column_stack(
        [base, base + rng.normal(0, 0.05, timepoints), rng.normal(size=timepoints)]
    )
    design = np.column_stack(
        [np.linspace(-1, 1, timepoints), np.sin(np.linspace(0, 2 * np.pi, timepoints))]
    )
    outliers = np.zeros(timepoints, dtype=bool)
    outliers[[10, 60]] = True
    denoised, retained = denoise_roi_timeseries(
        signals,
        design,
        outliers,
        repetition_time=2.0,
    )
    assert np.all(np.isnan(denoised[~retained]))
    pearson, fisher, mask = connectivity_from_timeseries(
        denoised,
        retained,
        np.asarray([True, True, False]),
    )
    assert mask.tolist() == [True, True, False]
    assert pearson[0, 1] > 0.8
    assert np.allclose(np.diag(pearson[:2, :2]), 0)
    assert np.all(np.isnan(pearson[2]))
    assert np.isfinite(fisher[0, 1])


def test_directory_publish_retries_transient_permission_error() -> None:
    temporary = mock.Mock()
    temporary.replace.side_effect = [PermissionError("locked"), None]
    with mock.patch.object(schaefer_surface_fc.time, "sleep") as sleep:
        schaefer_surface_fc._publish_directory(
            temporary,
            Path("destination"),
            attempts=3,
            delay_seconds=0.1,
        )
    assert temporary.replace.call_count == 2
    sleep.assert_called_once_with(0.1)


def test_surface_subject_round_trip_and_reuse() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        derivatives = root / "derivatives"
        site = "site-a"
        subject = "sub-01"
        ffunc = derivatives / "fmriprep" / site / subject / "func"
        xfunc = derivatives / "xcp_d_nogsr" / site / subject / "func"
        atlas_root = root / "atlas"
        atlas_root.mkdir()
        left_names = ["7Networks_LH_Vis_1", "7Networks_LH_Default_1"]
        right_names = ["7Networks_RH_Vis_1", "7Networks_RH_Default_1"]
        left_annotation = atlas_root / "lh.annot"
        right_annotation = atlas_root / "rh.annot"
        _write_annotation(left_annotation, left_names)
        _write_annotation(right_annotation, right_names)
        nodes = atlas_root / "nodes.tsv"
        _write_tsv(
            nodes,
            ["index", "name", "network_label", "hemisphere", "structure_class"],
            [
                [1, left_names[0], "Vis", "lh", "cortex"],
                [2, left_names[1], "Default", "lh", "cortex"],
                [3, right_names[0], "Vis", "rh", "cortex"],
                [4, right_names[1], "Default", "rh", "cortex"],
            ],
        )
        atlas = load_surface_atlas(left_annotation, right_annotation, nodes)
        assert atlas.names == tuple([*left_names, *right_names])

        rng = np.random.default_rng(6)
        timepoints = 120
        common = rng.normal(size=timepoints)
        left = rng.normal(size=(8, timepoints))
        right = rng.normal(size=(8, timepoints))
        left[0:2] = common + rng.normal(0, 0.05, (2, timepoints))
        right[0:2] = common + rng.normal(0, 0.05, (2, timepoints))
        _write_gifti(
            ffunc / f"{subject}_task-rest_hemi-L_space-fsaverage_bold.func.gii",
            left,
        )
        _write_gifti(
            ffunc / f"{subject}_task-rest_hemi-R_space-fsaverage_bold.func.gii",
            right,
        )
        _write_tsv(
            xfunc / f"{subject}_task-rest_desc-preproc_design.tsv",
            ["motion", "cosine00"],
            [[0.0, np.cos(index / 20)] for index in range(timepoints)],
        )
        _write_tsv(
            ffunc / f"{subject}_task-rest_desc-confounds_timeseries.tsv",
            ["non_steady_state_outlier00"],
            [[int(i < 2)] for i in range(timepoints)],
        )
        _write_tsv(
            xfunc / f"{subject}_task-rest_motion.tsv",
            ["framewise_displacement"],
            [[0.6 if i in {20, 50} else 0.1] for i in range(timepoints)],
        )
        _write_tsv(
            xfunc / f"{subject}_task-rest_outliers.tsv",
            ["framewise_displacement"],
            [[1 if index in {20, 50} else 0] for index in range(timepoints)],
        )
        sidecar = xfunc / (
            f"{subject}_task-rest_space-MNI152NLin2009cAsym_res-2_" "desc-denoised_bold.json"
        )
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text(
            json.dumps(
                {
                    "RepetitionTime": 2.0,
                    "SoftwareFilters": {
                        "Bandpass filter": {
                            "Filter order": 2,
                            "High-pass cutoff (Hz)": 0.01,
                            "Low-pass cutoff (Hz)": 0.08,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        _write_tsv(
            xfunc / f"{subject}_task-rest_space-MNI152NLin2009cAsym_desc-linc_qc.tsv",
            ["mean_fd", "num_censored_volumes", "num_retained_volumes"],
            [[0.1, 2, 118]],
        )
        destination = root / "output" / "subjects" / site / subject
        sources = [
            {
                "path": str(nodes.resolve()),
                "role": "node_table",
                "sha256": __import__("hashlib").sha256(nodes.read_bytes()).hexdigest(),
                "size_bytes": nodes.stat().st_size,
            }
        ]
        generated = generate_subject_artifact(
            derivatives_root=derivatives,
            site_id=site,
            subject_id=subject,
            atlas=atlas,
            atlas_sources=sources,
            output_directory=destination,
            coverage_threshold=0.5,
            minimum_valid_node_fraction=0.5,
        )
        assert generated["generation_status"] == "generated"
        assert generated["node_count"] == 4
        checked = verify_subject_artifact(destination, verify_sources=True)
        assert checked["valid"]
        reused = generate_subject_artifact(
            derivatives_root=derivatives,
            site_id=site,
            subject_id=subject,
            atlas=atlas,
            atlas_sources=sources,
            output_directory=destination,
            coverage_threshold=0.5,
            minimum_valid_node_fraction=0.5,
        )
        assert reused["generation_status"] == "reused"
        import pytest

        with pytest.raises(ValueError, match="recipe differs"):
            generate_subject_artifact(
                derivatives_root=derivatives,
                site_id=site,
                subject_id=subject,
                atlas=atlas,
                atlas_sources=sources,
                output_directory=destination,
                coverage_threshold=0.9,
            )
