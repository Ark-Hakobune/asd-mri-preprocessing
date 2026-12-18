"""No downloaded or real data. These tests construct every input in a temporary directory."""

from pathlib import Path
import json
import numpy as np
import pytest
from nibabel.freesurfer.io import write_annot
from asd_mri_preprocessing.cli import main, synthetic_example
from asd_mri_preprocessing.morphometry import (
    load_schaefer_morphometric_network,
    DerivativeValidationError,
    MSN_FEATURES,
)
from asd_mri_preprocessing.schaefer_surface_fc import verify_subject_artifact
from test_schaefer_surface_fc import _write_gifti, _write_tsv

PARCELLATION = "Schaefer2018_400Parcels_7Networks_order"


def stats_file(root: Path, hemi: str, values: np.ndarray) -> list[str]:
    pairs = list(
        zip(
            ["StructName", "NumVert", *MSN_FEATURES],
            ["NA", "unitless", "mm^2", "mm^3", "mm", "mm^-1", "mm^-2", "unitless", "unitless"],
            strict=True,
        )
    )
    names = [f"7Networks_{hemi.upper()}_Vis_{i+1}" for i in range(len(values))]
    text = [f"# hemi {hemi}"]
    for j, (key, unit) in enumerate(pairs, 1):
        text.extend([f"# TableCol {j} ColHeader {key}", f"# TableCol {j} Units {unit}"])
    text.append("# ColHeaders " + " ".join(q[0] for q in pairs))
    text.append("Background+FreeSurfer_Defined_Medial_Wall10160 0 0 0 0 0 0 0")
    for name, row in zip(names, values, strict=True):
        text.append(" ".join([name, "2", *map(str, row)]))
    (root / f"{hemi}.{PARCELLATION}.stats").write_text("\n".join(text) + "\n", encoding="utf8")
    return names


def test_numeric_demo(tmp_path: Path) -> None:
    output = tmp_path / "demo"
    synthetic_example(output)
    with np.load(output / "paired.npz", allow_pickle=False) as a:
        assert a["msn"].shape == a["fc_pearson"].shape == (400, 400)
        assert a["retained_frame_mask"].sum() == 173
        assert np.array_equal(a["original_frame_index"], np.arange(3, 180))
        m = a["morphometry"]
        z = (m - m.mean(0)) / m.std(0)
        assert np.isclose(np.corrcoef(z[0], z[6])[0, 1], a["msn"][0, 6])
        assert np.allclose(np.tanh(a["fc_fisher_z"]), a["fc_pearson"], atol=2e-6)
    with pytest.raises(FileExistsError):
        synthetic_example(output)


def test_invalid_stats_unit_rejected(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    for hemi in ("lh", "rh"):
        stats_file(tmp_path, hemi, rng.lognormal(size=(200, 7)))
    p = tmp_path / f"lh.{PARCELLATION}.stats"
    p.write_text(p.read_text().replace("mm^2", "mm^3"))
    with pytest.raises(DerivativeValidationError, match="unit"):
        load_schaefer_morphometric_network(tmp_path)


def test_schaefer_pair_end_to_end(tmp_path_factory: pytest.TempPathFactory) -> None:
    tmp_path = tmp_path_factory.mktemp("p")
    rng = np.random.default_rng(7)
    n = 154
    x = rng.lognormal(size=(400, 7))
    site = "s"
    subject = "sub-A"
    fun = tmp_path / "fmriprep" / site / subject / "func"
    xp = tmp_path / "xcp_d_nogsr" / site / subject / "func"
    base = subject + "_task-rest"
    names = []
    for h, hemi in enumerate(("lh", "rh")):
        node_names = stats_file(tmp_path, hemi, x[h * 200 : (h + 1) * 200])
        names += node_names
        ctab = np.zeros((201, 4), np.int32)
        ctab[:, 0] = np.arange(201)
        labels = np.r_[np.repeat(np.arange(1, 201, dtype=np.int32), 2), np.int32(0)]
        write_annot(
            tmp_path / f"{hemi}.annot",
            labels,
            ctab,
            [b"Background"] + [s.encode() for s in node_names],
            fill_ctab=True,
        )
        _write_gifti(
            fun / f"{base}_hemi-{hemi[0].upper()}_space-fsaverage_bold.func.gii",
            rng.normal(size=(401, n)),
        )
    _write_tsv(
        fun / f"{base}_desc-confounds_timeseries.tsv",
        ["non_steady_state_outlier00"],
        [[int(i < 2)] for i in range(n)],
    )
    _write_tsv(
        xp / f"{base}_desc-preproc_design.tsv",
        ["signal1", "signal2"],
        rng.normal(size=(n - 2, 2)).tolist(),
    )
    _write_tsv(
        xp / f"{base}_motion.tsv",
        ["framewise_displacement"],
        [[0.65 if i == 16 else 0.10] for i in range(n - 2)],
    )
    _write_tsv(
        xp / f"{base}_outliers.tsv",
        ["framewise_displacement"],
        [[int(i == 16)] for i in range(n - 2)],
    )
    _write_tsv(
        xp / f"{base}_space-MNI152NLin2009cAsym_desc-linc_qc.tsv",
        [
            "mean_fd",
            "num_censored_volumes",
            "num_retained_volumes",
            "coreg_dice",
            "coreg_overlap",
            "norm_dice",
            "norm_overlap",
        ],
        [[0.1, 1, n - 3, 0.97, 0.97, 0.97, 0.97]],
    )
    (xp / f"{base}_space-MNI152NLin2009cAsym_res-2_desc-denoised_bold.json").write_text(
        json.dumps({"RepetitionTime": 2.0}), encoding="utf8"
    )
    dest = tmp_path / "output"
    main(
        [
            "pair",
            "--subject",
            subject,
            "--site",
            site,
            "--stats",
            str(tmp_path),
            "--lh-annotation",
            str(tmp_path / "lh.annot"),
            "--rh-annotation",
            str(tmp_path / "rh.annot"),
            "--output",
            str(dest),
            "--derivatives-root",
            str(tmp_path),
        ]
    )
    summary = json.loads((dest / "pair.json").read_text(encoding="utf8"))
    assert summary["nodes"] == summary["valid_fc_nodes"] == 400
    assert summary["surface_qc"] == "PASS" and summary["complete_cortical_pair"]
    assert summary["retained_frames"] == n - 3
    with np.load(dest / "paired.npz", allow_pickle=False) as pair:
        np.testing.assert_array_equal(pair["regions"], names)
        np.testing.assert_allclose(pair["morphometry"], x)
        assert pair["original_frame_index"][0] == 2 and not pair["retained_frame_mask"][16]
        assert pair["fc_pearson"].shape == pair["msn"].shape == (400, 400)
        with np.load(dest / "surface/connectomes.npz", allow_pickle=False) as run:
            residual = run["roi_timeseries_denoised"][pair["retained_frame_mask"]]
            assert np.allclose(np.corrcoef(residual.T)[0, 32], pair["fc_pearson"][0, 32], atol=1e-6)
    assert verify_subject_artifact(dest / "surface", verify_sources=True)["valid"]
