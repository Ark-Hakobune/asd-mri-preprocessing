"""Create a paired single-participant feature file, or run an offline example."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .connectomes import build_morphometric_similarity
from .morphometry import MSN_FEATURES, load_schaefer_morphometric_network
from .schaefer_surface_fc import (
    connectivity_from_timeseries,
    generate_subject_artifact,
    load_surface_atlas,
    sha256_file,
    verify_subject_artifact,
)
from .temporal import PROTOCOL, align_nss, joint_denoise


def save_bundle(destination: Path, fields: dict[str, np.ndarray], metadata: dict) -> None:
    """Save only in a new output directory. Existing results are never replaced."""
    n = len(fields["regions"])
    if n != 400 or len(set(fields["regions"])) != n:
        raise ValueError("Expected 400 unique nodes in matching atlas order")
    if fields["morphometry"].shape != (n, 7) or not np.isfinite(fields["morphometry"]).all():
        raise ValueError("Expected seven finite measures per parcel")
    if not np.isfinite(fields["msn"]).all():
        raise ValueError("MSN must be finite")
    mask = fields["fc_node_mask"]
    if mask.dtype != bool or mask.shape != (n,):
        raise ValueError("Bad FC mask")
    for k in ("msn", "fc_pearson", "fc_fisher_z"):
        a = fields[k]
        if a.shape != (n, n) or not np.allclose(a, a.T, atol=1e-6, equal_nan=True):
            raise ValueError(f"Invalid symmetric matrix: {k}")
        use = mask if k != "msn" else np.ones(n, bool)
        if not np.array_equal(np.isfinite(a), np.outer(use, use)):
            raise ValueError(f"Unexpected non-finite pattern: {k}")
        if not np.allclose(a.diagonal()[use], 0):
            raise ValueError(f"Expected zero diagonal: {k}")
    fields["morphometry_columns"] = np.asarray(MSN_FEATURES)
    path = destination / "paired.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **fields)
    report = dict(
        metadata,
        protocol=PROTOCOL,
        sha256=sha256_file(path),
        nodes=n,
        valid_fc_nodes=int(mask.sum()),
    )
    with (destination / "pair.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


def synthetic_example(destination: Path) -> None:
    """Exercise the numerical path without using or downloading any participant data."""
    rng = np.random.default_rng(37)
    morph = rng.lognormal(size=(400, 7))
    bold = rng.normal(size=(180, 400))
    design = rng.normal(size=(180, 6))
    bad = np.zeros(180, bool)
    bad[[26, 47, 48, 109]] = True
    nss = np.arange(180) < 3
    y, x, excluded, frame_index = align_nss(bold, design, bad, nss)
    residuals, retained, diag, _ = joint_denoise(y, x, excluded, repetition_time=2.0)
    pearson, fisher, mask = connectivity_from_timeseries(residuals, retained, np.ones(400, bool))
    destination.mkdir(parents=True, exist_ok=False)
    save_bundle(
        destination,
        dict(
            regions=np.asarray([f"synthetic-{i:03d}" for i in range(400)]),
            morphometry=morph,
            msn=build_morphometric_similarity(morph),
            fc_pearson=pearson,
            fc_fisher_z=fisher,
            fc_node_mask=mask,
            retained_frame_mask=retained,
            original_frame_index=frame_index,
        ),
        dict(synthetic=True, retained_frames=int(retained.sum()), diagnostics=diag),
    )


def process_subject(
    *,
    derivatives_root: Path,
    stats: Path,
    site: str,
    subject: str,
    lh_annotation: Path,
    rh_annotation: Path,
    output: Path,
) -> None:
    """Process one subject from Freesurfer tables and aligned run derivatives."""
    if not subject.startswith("sub-") or not subject[4:].isascii() or not subject[4:].isalnum():
        raise ValueError("Expected a BIDS label such as sub-demo")
    if not site or any(
        ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in site
    ):
        raise ValueError("Invalid site label")
    structural = load_schaefer_morphometric_network(stats)
    labels = [node.name for node in structural.nodes]
    if [node.hemisphere for node in structural.nodes] != ["lh"] * 200 + ["rh"] * 200:
        raise ValueError("Expected left then right Schaefer cortical parcels")
    output.mkdir(parents=True, exist_ok=False)
    table = output / "nodes.tsv"
    with table.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["index", "name", "network_label", "hemisphere"])
        for node in structural.nodes:
            writer.writerow([node.index, node.name, node.network_label, node.hemisphere])
    atlas = load_surface_atlas(lh_annotation, rh_annotation, table)
    if tuple(labels) != atlas.names:
        raise ValueError("Surface atlas and morphometry are not aligned")
    sources = [
        {"role": key, "path": str(p.resolve()), "sha256": sha256_file(p)}
        for key, p in [
            ("lh_annotation", lh_annotation),
            ("rh_annotation", rh_annotation),
            ("node_table", table),
        ]
    ]
    fc_dir = output / "surface"
    generate_subject_artifact(
        derivatives_root=derivatives_root,
        site_id=site,
        subject_id=subject,
        atlas=atlas,
        atlas_sources=sources,
        output_directory=fc_dir,
    )
    record = verify_subject_artifact(fc_dir, verify_sources=True)
    with np.load(fc_dir / "connectomes.npz", allow_pickle=False) as z:
        keys = [
            "fc_pearson",
            "fc_fisher_z",
            "fc_node_mask",
            "retained_frame_mask",
            "original_frame_index",
        ]
        fields = {k: z[k] for k in keys}
    fields.update(
        regions=np.asarray(labels), morphometry=structural.morphometry, msn=structural.msn
    )
    qc = json.loads((fc_dir / "manifest.json").read_text(encoding="utf-8"))["qc"]
    save_bundle(
        output,
        fields,
        {
            "synthetic": False,
            "surface_qc": qc["auto_qc_status"],
            "complete_cortical_pair": bool(
                record["surface_model_ready"] and fields["fc_node_mask"].all()
            ),
            "retained_frames": record["retained_frames"],
            "structural_sources": structural.sources,
            "node_order_sha256": atlas.node_order_sha256,
        },
    )


def main(argv: Sequence[str] | None = None) -> None:
    cmd = argparse.ArgumentParser(description=__doc__)
    sub = cmd.add_subparsers(dest="mode", required=True)
    example = sub.add_parser("demo", help="Generate deterministic in-memory numerical fixtures")
    example.add_argument("--output", type=Path, required=True)
    process = sub.add_parser("pair", help="Process one aligned pair from local derivatives")
    for name in ("derivatives-root", "stats", "lh-annotation", "rh-annotation", "output"):
        process.add_argument("--" + name, type=Path, required=True)
    process.add_argument("--site", required=True)
    process.add_argument("--subject", required=True)
    args = vars(cmd.parse_args(argv))
    mode = args.pop("mode")
    try:
        if mode == "demo":
            synthetic_example(args["output"])
        else:
            process_subject(**args)
    except (ValueError, OSError, KeyError) as err:
        cmd.error(str(err))
    record = json.loads((args["output"] / "pair.json").read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                k: record[k]
                for k in (
                    "synthetic",
                    "nodes",
                    "valid_fc_nodes",
                    "retained_frames",
                    "surface_qc",
                    "complete_cortical_pair",
                )
                if k in record
            }
        )
    )


if __name__ == "__main__":
    main()
