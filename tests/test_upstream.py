from pathlib import Path
from unittest.mock import patch
import pytest
from asd_mri_preprocessing.upstream import plan, main


def test_dry_run_is_read_only(tmp_path: Path) -> None:
    raw = tmp_path / "bids"
    (raw / "sub-A").mkdir(parents=True)
    (raw / "dataset_description.json").write_text("{}")
    key = tmp_path / "test-license"
    key.touch()
    root = tmp_path / "out"
    f, x = plan(raw, root, key, "A", "sub-A")
    assert "nipreps/fmriprep:25.2.5" in f and "pennlinc/xcp_d:26.1.1" in x
    assert f"type=bind,source={raw.resolve()},target=/data,readonly" in f
    assert x[x.index("--nuisance-regressors") + 1] == "acompcor"
    assert x[x.index("--fd-thresh") + 1] == "0.5"
    assert x[x.index("--dummy-scans") + 1] == "auto"
    with patch("subprocess.run") as run:
        main(
            [
                "--bids",
                str(raw),
                "--derivatives-root",
                str(root),
                "--fs-license",
                str(key),
                "--site",
                "A",
                "--subject",
                "sub-A",
            ]
        )
        run.assert_not_called()
    assert not root.exists()
    with pytest.raises(ValueError):
        plan(raw, root, key, "../site", "sub-A")
    with pytest.raises(ValueError):
        plan(raw, raw / "derivatives", key, "A", "sub-A")
