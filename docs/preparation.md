# Input preparation and quality control

## 1. Container settings

Start with one quality-checked, site-specific BIDS root containing T1-weighted MRI and resting-state BOLD. Use one run per input folder for the cortical surface adapter. Keep licenses and outputs outside the source checkout. With Docker available, the following command **prints** both container argument lists without launching a container.

```bash
python -m asd_mri_preprocessing.upstream \
  --bids /data/bids/example --site example --subject sub-demo \
  --derivatives-root /analysis/derivatives --fs-license /licenses/license.txt
```

Review the commands, then add `--execute` to run them on local data. The launcher uses read-only input and license mounts and separate working directories. It expects an unused output target for that participant. Docker and the neuroimaging tools may require additional local configuration and access to their own software and template registries. The synthetic tests check command construction and run the derivative adapters. They do not execute these external containers.

| Stage | Primary settings |
| --- | --- |
| fMRIPrep 25.2.5 | Rest task, full outputs, fsaverage and MNI152NLin2009cAsym at 2 mm |
| XCP-D 26.1.1 | aCompCor without global signal regression, no smoothing or despiking, automatic initial-frame handling, 0.5 mm FD censor threshold, 0.01–0.08 Hz filter, runs kept separate |
| Cortical time series | fMRIPrep fsaverage surface time series, XCP-D design and outlier mask, Schaefer-400 7-network surface annotations |

The XCP-D container requests the 4S456 volume atlas for the upstream workflow. Its volumetric node order is distinct from the cortical surface order. The surface adapter reconstructs the Schaefer-400 time series from GIFTI files and applies the aligned XCP-D design and censor mask. The primary transform is identified as `surface-fc-nss-joint-filter-ols/2.0`.

## 2. FreeSurfer parcellation

Use the fsaverage annotations from the [Schaefer 2018 release in CBIG](https://github.com/ThomasYeoLab/CBIG/tree/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/fsaverage/label). For reproducibility, compare the SHA-256 values of the two input files.

| Annotation | SHA-256 |
| --- | --- |
| lh.Schaefer2018_400Parcels_7Networks_order.annot | `351848da486c2b178ef825640c076fcbcf054095bed0c91d5854d2c593e5c1ee` |
| rh.Schaefer2018_400Parcels_7Networks_order.annot | `595444aecc3b59a8a6838b2e5c7f2052e88e25b1c5f833c5a6bdb984e3fa978f` |

Run the following in a configured FreeSurfer shell. `SUBJECTS_DIR` must contain the participant's reconstruction and fsaverage. Use the original fsaverage annotations for extracting BOLD. Use the transferred annotations only for the participant's cortical statistics.

```bash
set -eu
subject=sub-demo
atlas=/data/atlas
stats=/analysis/derivatives/stats/example/sub-demo
parcel=Schaefer2018_400Parcels_7Networks_order
mkdir -p "$stats"
for hemi in lh rh; do
  mri_surf2surf --srcsubject fsaverage --trgsubject "$subject" --hemi "$hemi" \
    --sval-annot "$atlas/$hemi.$parcel.annot" --tval "$stats/$hemi.$parcel.annot"
  mris_anatomical_stats -th3 -mgz -noglobal \
    -cortex "$SUBJECTS_DIR/$subject/label/$hemi.cortex.label" \
    -f "$stats/$hemi.$parcel.stats" -b -a "$stats/$hemi.$parcel.annot" \
    "$subject" "$hemi" white
done
```

The seven columns are surface area, gray matter volume, mean thickness, mean curvature, Gaussian curvature, folding index and intrinsic curvature index. Standardize each column across the participant's 400 regions using the population standard deviation. For each pair of regions, take the Pearson correlation between their standardized seven-value profiles. The signed matrix has a zero diagonal. Each edge measures similarity, not a tract or a physical connection.

## 3. Files for one participant

The `pair` command requires the following file groups, with one match for each pattern. Check the run identity before combining derivatives. If there are multiple acquisitions, supply a separate input tree for each run with the matching files. Pass the directory containing the two statistics files to `--stats`.

```text
stats/
  lh.Schaefer2018_400Parcels_7Networks_order.stats
  rh.Schaefer2018_400Parcels_7Networks_order.stats
derivatives/fmriprep/<site>/<subject>/func/
  *_hemi-L_space-fsaverage_bold.func.gii
  *_hemi-R_space-fsaverage_bold.func.gii
  *_desc-confounds_timeseries.tsv
derivatives/xcp_d_nogsr/<site>/<subject>/func/
  *_desc-preproc_design.tsv
  *_motion.tsv
  *_outliers.tsv
  *_space-MNI152NLin2009cAsym_res-2_desc-denoised_bold.json
  *_space-MNI152NLin2009cAsym_desc-linc_qc.tsv
```

Remove the initial frames flagged as non-steady-state by fMRIPrep. Accept a full-length or already trimmed nuisance design only if its time axis agrees with the outlier mask. Use the repetition time and filter settings from the sidecar. Interpolate censored time points to permit filtering, detrend and filter the signals and nuisance regressors together, and regress the filtered design with an intercept on retained frames. The projection uses an SVD rank tolerance of 1e-8 relative to the largest singular value. Only retained residuals enter the Pearson correlations. Clip off-diagonal correlations to ±(1 − 1e-7) before the Fisher transform. Invalid nodes remain masked.

## 4. Automatic QC and repeated runs

The [QC file](../src/asd_mri_preprocessing/surface_fc_auto_qc_v2.json) specifies the thresholds used by the surface workflow. Checks include mean FD at most 0.20 mm after the initial frame removal, at least 100 retained volumes, at least 80% retention, at least 95% valid nodes, and the nuisance projection and registration checks. The 0.20 mm limit applies to the **mean** FD. It is distinct from the framewise censoring threshold. Review the actual outlier mask and sidecar for each run. The paired output flag also requires all 400 nodes. Study membership and manual review are separate decisions.

For an additional repeated-run FC view, pass a list of qualified runs for one participant to `repeat_connectivity` in `asd_mri_preprocessing.repeated`. Each tuple holds a time-by-400 array of cleaned signals, its retained-frame mask, vertex coverage and the region labels. The function verifies a common node order. It uses a coverage threshold of 0.5 and a minimum of 380 valid parcels per usable run and requires at least 45 retained frames in total. It clips run-level correlations to ±0.995 for this feature, then averages Fisher-transformed edges with equal weight over the runs where each edge is valid. These settings are specific to this additional view. Do not substitute them for the primary surface QC policy.

## 5. Local output handling

The participant-level output contains file paths, QC information, image-derived arrays and input checksums. Never share it with a public code release. The demo has no participant files, and the tests generate temporary synthetic data. No clinical endpoint, hospital-level normalization or classification threshold is estimated by this package.
