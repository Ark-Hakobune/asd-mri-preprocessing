"""Render or run the two container commands for a single BIDS participant.

This script never downloads scans, edits BIDS inputs or reads diagnosis labels.
It prints the commands by default. Execute only against your own local inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from typing import Sequence


def _mount(source: Path, dest: str, *, readonly: bool) -> list[str]:
    if "," in str(source):
        raise ValueError("Docker mount paths may not contain commas")
    return [
        "--mount",
        f"type=bind,source={source},target={dest}" + (",readonly" if readonly else ""),
    ]


def plan(bids: Path, root: Path, license_file: Path, site: str, subject: str) -> list[list[str]]:
    """Return Docker argument vectors; no subprocesses and no file writes."""
    if not re.fullmatch(r"sub-[A-Za-z0-9]+", subject) or not re.fullmatch(r"[A-Za-z0-9_-]+", site):
        raise ValueError("Invalid site or BIDS subject label")
    raw = bids.resolve(strict=True)
    dest = root.resolve()
    key = license_file.resolve(strict=True)
    if not (raw / "dataset_description.json").is_file() or not (raw / subject).is_dir():
        raise ValueError("Missing BIDS description or subject directory")
    if dest == raw or dest.is_relative_to(raw) or raw.is_relative_to(dest):
        raise ValueError("Keep BIDS data and analysis outputs in separate directory trees")
    if not key.is_file() or key.is_relative_to(dest):
        raise ValueError("Supply a separate, user-owned FreeSurfer license")
    common = ["docker", "run", "--rm", "--cpus=6", "--memory=10g"]
    label = ["--participant-label", subject[4:]]
    lic = "/opt/freesurfer/license.txt"
    tail = ["--fs-license-file", lic, "-w", "/work", "--stop-on-first-crash", "--notrack"]
    fdir = dest / "fmriprep" / site
    xdir = dest / "xcp_d_nogsr" / site

    def mounts(source: Path, tag: str, output: Path, stage: str) -> list[str]:
        return (
            _mount(source, tag, readonly=True)
            + _mount(output, "/out", readonly=False)
            + _mount(dest / "work" / stage / site / subject, "/work", readonly=False)
            + _mount(key, lic, readonly=True)
        )

    fmriprep = (
        common
        + mounts(raw, "/data", fdir, "fmriprep")
        + [
            "nipreps/fmriprep:25.2.5",
            "/data",
            "/out",
            "participant",
            *label,
            "--task-id",
            "rest",
            "--output-spaces",
            "MNI152NLin2009cAsym:res-2",
            "fsaverage",
            "--nprocs",
            "6",
            "--omp-nthreads",
            "2",
            "--mem-mb",
            "8500",
            "--level",
            "full",
            *tail,
        ]
    )
    xcp = (
        common
        + mounts(fdir, "/fmriprep", xdir, "xcp_d")
        + [
            "pennlinc/xcp_d:26.1.1",
            "/fmriprep",
            "/out",
            "participant",
            "--mode",
            "none",
            *label,
            "--input-type",
            "fmriprep",
            "--file-format",
            "nifti",
            "--nuisance-regressors",
            "acompcor",
            "--despike",
            "n",
            "--smoothing",
            "0",
            "--dummy-scans",
            "auto",
            "--combine-runs",
            "n",
            "--motion-filter-type",
            "none",
            "--fd-thresh",
            "0.5",
            "--min-time",
            "0",
            "--output-type",
            "censored",
            "--lower-bpf",
            "0.01",
            "--upper-bpf",
            "0.08",
            "--atlases",
            "4S456Parcels",
            "--min-coverage",
            "0.95",
            "--output-run-wise-correlations",
            "y",
            "--linc-qc",
            "y",
            "--abcc-qc",
            "y",
            "--warp-surfaces-native2std",
            "n",
            "--nprocs",
            "3",
            "--omp-nthreads",
            "2",
            "--mem-mb",
            "8000",
            *tail,
        ]
    )
    return [fmriprep, xcp]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bids", "derivatives-root", "fs-license"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--site", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument(
        "--execute", action="store_true", help="Actually start both local containers"
    )
    a = parser.parse_args(argv)
    vectors = plan(a.bids, a.derivatives_root, a.fs_license, a.site, a.subject)
    print(json.dumps(vectors, indent=2))
    if not a.execute:
        return
    root = a.derivatives_root.resolve()
    for stage in ("fmriprep", "xcp_d_nogsr"):
        if (root / stage / a.site / a.subject).exists():
            parser.error("An output for this subject already exists; provide a fresh output root.")
    for args, stage, work in zip(
        vectors, ("fmriprep", "xcp_d_nogsr"), ("fmriprep", "xcp_d"), strict=True
    ):
        (root / stage / a.site).mkdir(parents=True, exist_ok=True)
        (root / "work" / work / a.site / a.subject).mkdir(parents=True, exist_ok=False)
        subprocess.run(args, check=True)


if __name__ == "__main__":
    main()
