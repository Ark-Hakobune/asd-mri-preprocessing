import numpy as np
import pytest
from asd_mri_preprocessing.temporal import align_nss, joint_denoise, interpolate_censored


def test_alignment_full_and_trimmed_and_fail_closed():
    y = np.arange(40).reshape(10, 4)
    x = np.arange(20).reshape(10, 2)
    nss = np.arange(10) < 3
    censor = np.arange(10) == 6
    a = align_nss(y, x, censor, nss)
    b = align_nss(y, x[3:], censor[3:], nss)
    for left, right in zip(a, b):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(a[3], np.arange(3, 10))
    with pytest.raises(ValueError, match="prefix"):
        align_nss(y, x, censor, np.arange(10) == 2)
    with pytest.raises(ValueError, match="time axis"):
        align_nss(y, x[:5], censor[:5], nss)


def test_boundary_censoring_ignores_extreme_values():
    rng = np.random.default_rng(5)
    y = rng.normal(size=(120, 3))
    x = rng.normal(size=(120, 4))
    censor = np.zeros(120, bool)
    censor[[0, 1, 45, 46, 119]] = True
    a = joint_denoise(y, x, censor, repetition_time=2)
    y[censor] = 1e10
    x[censor] = -1e12
    b = joint_denoise(y, x, censor, repetition_time=2)
    np.testing.assert_allclose(a[0], b[0], equal_nan=True)
    assert np.isnan(a[0][censor]).all()
    assert a[2]["filtered_nuisance_projection_energy_fraction"] < 1e-12


def test_known_nuisance_is_removed_and_redundancies_safe():
    rng = np.random.default_rng(18)
    x = rng.normal(size=(180, 3))
    signal = rng.normal(size=(180, 4))
    censor = np.zeros(180, bool)
    a = joint_denoise(signal, x, censor, repetition_time=2)
    b = joint_denoise(signal + x @ rng.normal(size=(3, 4)) * 500, x, censor, repetition_time=2)
    np.testing.assert_allclose(a[0], b[0], atol=1e-9)
    c = joint_denoise(
        signal, np.column_stack([x, x[:, 0], np.ones(180)]), censor, repetition_time=2
    )
    np.testing.assert_allclose(a[0], c[0], atol=1e-10)


def test_extreme_nss_does_not_propagate():
    rng = np.random.default_rng(21)
    y = rng.normal(size=(180, 5))
    x = rng.normal(size=(180, 4))
    nss = np.arange(180) < 4
    mask = np.zeros(180, bool)
    a = align_nss(y, x, mask, nss)
    y[nss] = 1e12
    b = align_nss(y, x, mask, nss)
    np.testing.assert_allclose(
        joint_denoise(*a[:3], repetition_time=2)[0], joint_denoise(*b[:3], repetition_time=2)[0]
    )


def test_automatic_qc_missing_or_failed_does_not_pass():
    import json
    from pathlib import Path
    from asd_mri_preprocessing.surface_qc import assess_surface_qc

    p = json.loads(
        (
            Path(__file__).parents[1] / "src/asd_mri_preprocessing/surface_fc_auto_qc_v2.json"
        ).read_text()
    )
    m = dict(
        mean_fd_mm=0.1,
        retained_frames=170,
        retained_fraction=0.95,
        valid_node_fraction=1.0,
        nominal_regression_dof=140,
        filtered_nuisance_projection_energy_fraction=1e-20,
        nss_retained=0,
        coreg_dice=0.9,
        coreg_overlap=0.9,
        norm_dice=0.9,
        norm_overlap=0.9,
        longest_censor_gap_seconds=2,
        mean_fc=0.1,
        top_mode_energy_fraction=0.4,
    )
    assert assess_surface_qc(m, p)["auto_qc_status"] == "PASS"
    assert assess_surface_qc({**m, "norm_dice": None}, p)["auto_qc_status"] == "UNCERTAIN"
    assert assess_surface_qc({**m, "nss_retained": 1}, p)["auto_qc_status"] == "FAIL"
    assert assess_surface_qc({**m, "mean_fd_mm": 0.3}, p)["auto_qc_status"] == "FAIL"
