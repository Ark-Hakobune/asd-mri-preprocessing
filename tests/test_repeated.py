import numpy as np
import pytest
from asd_mri_preprocessing.repeated import repeat_connectivity


def test_equal_run_weight_and_missing_edges() -> None:
    rng = np.random.default_rng(32)
    names = [f"ROI{i}" for i in range(400)]
    runs = [(rng.normal(size=(n, 400)), np.ones(n, bool), np.ones(400), names) for n in (71, 128)]
    runs[0][2][0] = 0.2
    runs[1][1][2] = False
    result, count = repeat_connectivity(runs)
    z = [np.arctanh(np.clip(np.corrcoef(x[m].T), -0.995, 0.995)) for x, m, _, _ in runs]
    assert count[2, 3] == 2 and count[0, 3] == 1
    assert np.isclose(result[2, 3], (z[0][2, 3] + z[1][2, 3]) / 2)
    assert np.isclose(result[0, 3], z[1][0, 3])
    assert np.allclose(result, result.T)
    assert not np.any(result.diagonal())
    with pytest.raises(ValueError, match="Region order"):
        repeat_connectivity([runs[0], (*runs[1][:3], names[::-1])])
    runs[1][2][0] = 0.0
    result2, count2 = repeat_connectivity(runs)
    assert count2[0, 3] == 0 and np.isnan(result2[0, 3])


def test_inadequate_runs() -> None:
    with pytest.raises(ValueError, match="qualified run"):
        repeat_connectivity([])
    with pytest.raises(ValueError, match="45 retained"):
        repeat_connectivity(
            [(np.ones((80, 400)), np.ones(80, bool), np.ones(400), [f"ROI{i}" for i in range(400)])]
        )
