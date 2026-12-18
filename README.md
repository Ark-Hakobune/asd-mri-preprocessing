# Structural and resting-state MRI preprocessing

This package builds a signed morphometric similarity network (MSN) and cortical functional connectivity (FC) in the same Schaefer-400 surface parcel order. It processes one participant at a time and does not require a diagnosis. The primary outputs are a 400 × 7 morphometry matrix and two 400 × 400 networks.

## Run without imaging data

Use Python 3.11 or later in an isolated environment. From the repository root, run

```bash
python -m pip install ".[test]"
python -m asd_mri_preprocessing demo --output outputs/demo
python -m pytest -q
```

The example generates synthetic arrays with a fixed seed. It removes three leading non-steady-state frames from 180 frames and censors four additional frames, leaving **173**. It writes `paired.npz` and `pair.json` to a new directory. Choose another directory to repeat the run. The tests also construct synthetic FreeSurfer tables, annotations, surface GIFTI files, nuisance regressors and quality-control records to exercise the file adapters.

## Process structural and functional derivatives

See [the input contract and upstream preparation](docs/preparation.md) for the container commands, required filenames, surface atlas and quality checks. Prepare parcellation-specific FreeSurfer statistics, fMRIPrep surface data and the corresponding XCP-D derivatives for one run. The following uses fictional names.

```bash
python -m asd_mri_preprocessing pair \
  --site example --subject sub-demo \
  --derivatives-root derivatives \
  --stats derivatives/stats/example/sub-demo \
  --lh-annotation atlas/lh.Schaefer2018_400Parcels_7Networks_order.annot \
  --rh-annotation atlas/rh.Schaefer2018_400Parcels_7Networks_order.annot \
  --output outputs/demo-pair
```

The command checks every parcel against the annotation names and uses the same left-then-right order for both scans. It rejects ambiguous runs and existing output directories. For multiple runs, process each run separately. The optional [repeated-run function](src/asd_mri_preprocessing/repeated.py) computes an additional edge-wise mean on the Fisher scale.

## Inspect the result

```python
import json
from pathlib import Path
import numpy as np

out = Path("outputs/demo")
print(json.loads((out / "pair.json").read_text(encoding="utf-8")))
with np.load(out / "paired.npz", allow_pickle=False) as data:
    for key in ("morphometry", "msn", "fc_pearson", "fc_fisher_z"):
        print(key, data[key].shape)
    print("Usable frames", data["retained_frame_mask"].sum())
```

| Field | Meaning |
| --- | --- |
| `regions`, `morphometry_columns` | Ordered anatomical names and seven measurement columns |
| `morphometry`, `msn` | Regional measurements and correlations of within-subject standardized profiles |
| `fc_pearson`, `fc_fisher_z` | Correlations of residual time series on retained frames and their Fisher transforms |
| `fc_node_mask` | Valid cortical nodes. Edges involving an invalid node are missing, not imputed |
| `original_frame_index`, `retained_frame_mask` | Mapping back to the BOLD acquisition and the retained frames after removing initial transients |

Inspect `pair.json` before using a pair. A completed file can still have an uncertain or failed QC status. The real-data path also writes `surface/manifest.json`, including file provenance, filtering settings and QC diagnostics. These are participant-level outputs. Keep them local, outside the source checkout.

## Scope

This release covers the primary cortical preprocessing described in the MRI methods. The upstream launcher records the study's main fMRIPrep and XCP-D settings. Running those containers requires a local BIDS dataset, a valid FreeSurfer license and the relevant third-party tools. The repository contains no images, individual results, clinical labels, reports, atlas binaries or credentials. Use authorized data and obtain the atlas and software from their respective providers.

The package does not reproduce the entire classifier. In particular, additional subcortical, C-PAC, foundation-model and language features, hospital-level training, batch adaptation, fusion and classification are outside its scope. Automated QC does not establish clinical eligibility. The synthetic tests check implementation behavior and make no claim about predictive performance.
