"""Read Schaefer FreeSurfer tables, check names and units, and build a signed MSN."""

from __future__ import annotations

import csv
import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import NDArray
from .connectomes import build_morphometric_similarity


class DerivativeDiscoveryError(ValueError):
    """An expected source is missing."""


class DerivativeValidationError(ValueError):
    """An input does not meet the declared atlas contract."""


_TABLE_COLUMN = re.compile(r"^# TableCol\s+(\d+)\s+(ColHeader|Units)\s+(.+?)\s*$")


_MEDIAL_WALL = "Background+FreeSurfer_Defined_Medial_Wall"


@dataclass(frozen=True)
class _AparcTable:
    headers: tuple[str, ...]
    units: dict[str, str]
    regions: tuple[str, ...]
    values: tuple[dict[str, float], ...]


def _directory(path: str | Path, *, name: str) -> Path:
    candidate = Path(path).expanduser().resolve(strict=True)
    if not candidate.is_dir():
        raise DerivativeDiscoveryError(f"{name} is not a directory: {candidate}")
    return candidate


def _lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as error:
        raise DerivativeValidationError(
            f"cannot read FreeSurfer stats file {path}: {error}"
        ) from error


def _finite_float(token: str, *, context: str) -> float:
    try:
        value = float(token)
    except ValueError as error:
        raise DerivativeValidationError(f"{context} is not numeric: {token!r}") from error
    if not math.isfinite(value):
        raise DerivativeValidationError(f"{context} is not finite")
    return value


def _aparc(path: Path, *, hemisphere: str) -> _AparcTable:
    lines = _lines(path)
    declared_hemisphere: str | None = None
    headers: tuple[str, ...] | None = None
    column_headers: dict[int, str] = {}
    column_units: dict[int, str] = {}
    data: list[tuple[str, ...]] = []
    for line in lines:
        if line.startswith("# hemi "):
            declared_hemisphere = line.split(maxsplit=2)[2].strip()
        match = _TABLE_COLUMN.fullmatch(line)
        if match:
            number = int(match.group(1))
            if match.group(2) == "ColHeader":
                column_headers[number] = match.group(3).strip()
            else:
                column_units[number] = match.group(3).strip()
        elif line.startswith("# ColHeaders "):
            headers = tuple(line[len("# ColHeaders ") :].split())
        elif line.strip() and not line.startswith("#"):
            # mris_anatomical_stats uses a fixed-width StructName field. The
            # long Schaefer medial-wall label can touch a five-digit NumVert
            # value (for example ``...Wall10160``), so recover that one known
            # non-parcel row without weakening validation of cortical rows.
            if line.startswith(_MEDIAL_WALL):
                suffix = line[len(_MEDIAL_WALL) :].strip()
                data.append((_MEDIAL_WALL, *suffix.split()))
            else:
                data.append(tuple(line.split()))
    if declared_hemisphere != hemisphere:
        raise DerivativeValidationError(
            f"{path.name} declares hemisphere {declared_hemisphere!r}, " f"expected {hemisphere!r}"
        )
    if headers is None:
        raise DerivativeValidationError(f"{path} is missing # ColHeaders")
    expected_headers = tuple(column_headers[index] for index in sorted(column_headers))
    if expected_headers != headers:
        raise DerivativeValidationError(
            f"{path.name} TableCol declarations do not match ColHeaders"
        )
    required = {"StructName", "SurfArea", "GrayVol", "ThickAvg", "MeanCurv"}
    missing = required - set(headers)
    if missing:
        raise DerivativeValidationError(
            f"{path.name} is missing columns: " + ", ".join(sorted(missing))
        )
    units = {column_headers[index]: column_units.get(index, "") for index in column_headers}
    expected_units = {
        "SurfArea": "mm^2",
        "GrayVol": "mm^3",
        "ThickAvg": "mm",
        "MeanCurv": "mm^-1",
    }
    for name, expected in expected_units.items():
        if units.get(name) != expected:
            raise DerivativeValidationError(
                f"{path.name} column {name} unit is {units.get(name)!r}; " f"expected {expected!r}"
            )
    if not data:
        raise DerivativeValidationError(f"{path.name} has no cortical rows")
    name_index = headers.index("StructName")
    numeric_headers = tuple(name for name in headers if name != "StructName")
    regions: list[str] = []
    values: list[dict[str, float]] = []
    for row_number, row in enumerate(data, start=1):
        if len(row) != len(headers):
            raise DerivativeValidationError(
                f"{path.name} data row {row_number} has {len(row)} columns; "
                f"expected {len(headers)}"
            )
        region = row[name_index]
        if not region:
            raise DerivativeValidationError(f"{path.name} data row {row_number} has no StructName")
        record = {
            name: _finite_float(
                row[headers.index(name)],
                context=f"{path.name} {region} {name}",
            )
            for name in numeric_headers
        }
        regions.append(region)
        values.append(record)
    if len(regions) != len(set(regions)):
        raise DerivativeValidationError(f"{path.name} StructName values must be unique")
    return _AparcTable(headers, units, tuple(regions), tuple(values))


MSN_FEATURES = (
    "SurfArea",
    "GrayVol",
    "ThickAvg",
    "MeanCurv",
    "GausCurv",
    "FoldInd",
    "CurvInd",
)


MSN_FEATURE_METADATA = (
    ("surface_area", "mm^2"),
    ("gray_matter_volume", "mm^3"),
    ("cortical_thickness", "mm"),
    ("mean_curvature", "mm^-1"),
    ("gaussian_curvature", "mm^-2"),
    ("folding_index", "unitless"),
    ("intrinsic_curvature_index", "unitless"),
)


_EXPECTED_MSN_UNITS = dict(
    zip(
        MSN_FEATURES,
        (
            "mm^2",
            "mm^3",
            "mm",
            "mm^-1",
            "mm^-2",
            "unitless",
            "unitless",
        ),
        strict=True,
    )
)


@dataclass(frozen=True)
class AtlasNode:
    """One fixed node in a modality-specific atlas order."""

    index: int
    name: str
    network_label: str | None
    hemisphere: str | None
    structure_class: str


@dataclass(frozen=True)
class MorphometricNetwork:
    """Seven-feature regional morphometry and signed MSN for one subject."""

    nodes: tuple[AtlasNode, ...]
    morphometry: NDArray[np.float64]
    msn: NDArray[np.float64]
    node_mask: NDArray[np.bool_]
    sources: tuple[dict[str, Any], ...]


def sha256_file(path: str | Path) -> str:
    """Return the SHA256 digest for a regular file."""

    source = Path(path).resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"not a regular file: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def order_sha256(names: Sequence[str]) -> str:
    """Hash an atlas order without depending on a platform newline."""

    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def _source(path: Path, role: str) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise DerivativeDiscoveryError(f"missing source file: {resolved}")
    return {
        "path": str(resolved),
        "role": role,
        "sha256": sha256_file(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def _read_label_table(path: str | Path) -> tuple[AtlasNode, ...]:
    source = Path(path).resolve(strict=True)
    try:
        with source.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
    except (OSError, UnicodeError, csv.Error) as error:
        raise DerivativeValidationError(
            f"cannot read atlas label table {source}: {error}"
        ) from error
    if not rows or not {"index", "name"}.issubset(rows[0]):
        raise DerivativeValidationError(
            f"atlas label table requires index and name columns: {source}"
        )
    nodes: list[AtlasNode] = []
    for expected, row in enumerate(rows, start=1):
        try:
            index = int(row["index"])
        except (TypeError, ValueError) as error:
            raise DerivativeValidationError(
                f"atlas row {expected} has a non-integer index"
            ) from error
        if index != expected:
            raise DerivativeValidationError("atlas indices must be unique, ordered, and one-based")
        name = str(row["name"]).strip().strip('"')
        if not name:
            raise DerivativeValidationError(f"atlas row {expected} has no name")
        node = _atlas_node_from_name(index, name)
        network = node.network_label
        if row.get("network_label"):
            network = str(row["network_label"]).strip() or network
        nodes.append(
            AtlasNode(
                index=index,
                name=name,
                network_label=network,
                hemisphere=node.hemisphere,
                structure_class="cortex",
            )
        )
    names = [node.name for node in nodes]
    if len(names) != len(set(names)):
        raise DerivativeValidationError("atlas node names must be unique")
    return tuple(nodes)


def _atlas_node_from_name(index: int, name: str) -> AtlasNode:
    parts = name.split("_")
    hemisphere = None
    network = None
    if len(parts) >= 4 and parts[0] == "7Networks":
        hemisphere = {"LH": "lh", "RH": "rh"}.get(parts[1])
        network = parts[2]
    if hemisphere is None or network is None:
        raise DerivativeValidationError(f"cannot derive Schaefer hemisphere/network from {name!r}")
    return AtlasNode(
        index=index,
        name=name,
        network_label=network,
        hemisphere=hemisphere,
        structure_class="cortex",
    )


def load_schaefer_morphometric_network(
    stats_directory: str | Path,
    *,
    label_table: str | Path | None = None,
    parcellation: str = "Schaefer2018_400Parcels_7Networks_order",
) -> MorphometricNetwork:
    """Load paired FreeSurfer statistics and construct a signed MSN.

    The expected statistics are produced by ``mris_anatomical_stats`` after
    transferring the official fsaverage Schaefer annotation to a subject.
    The explicit label table controls the final node order.
    """

    root = _directory(stats_directory, name="stats_directory")
    left_path = (root / f"lh.{parcellation}.stats").resolve(strict=True)
    right_path = (root / f"rh.{parcellation}.stats").resolve(strict=True)
    left = _aparc(left_path, hemisphere="lh")
    right = _aparc(right_path, hemisphere="rh")

    for table in (left, right):
        missing = set(MSN_FEATURES) - set(table.headers)
        if missing:
            raise DerivativeValidationError(
                "morphometry statistics are missing columns: " + ", ".join(sorted(missing))
            )
        for feature, expected_unit in _EXPECTED_MSN_UNITS.items():
            if table.units.get(feature) != expected_unit:
                raise DerivativeValidationError(
                    f"{feature} unit is {table.units.get(feature)!r}; "
                    f"expected {expected_unit!r}"
                )

    records: dict[str, dict[str, float]] = {}
    stats_order: list[str] = []
    for table in (left, right):
        for name, record in zip(table.regions, table.values, strict=True):
            if name == "Background+FreeSurfer_Defined_Medial_Wall":
                continue
            if name in records:
                raise DerivativeValidationError(
                    f"duplicate morphometry parcel across hemispheres: {name}"
                )
            records[name] = record

            stats_order.append(name)

    if label_table is None:
        nodes = tuple(
            _atlas_node_from_name(index, name) for index, name in enumerate(stats_order, start=1)
        )
        left_count = sum(node.hemisphere == "lh" for node in nodes)
        right_count = sum(node.hemisphere == "rh" for node in nodes)
        if (left_count, right_count) != (200, 200):
            raise DerivativeValidationError(
                "Schaefer-400 statistics must contain 200 non-background "
                f"parcels per hemisphere; found lh={left_count}, rh={right_count}"
            )
    else:
        nodes = _read_label_table(label_table)

    node_names = tuple(node.name for node in nodes)
    missing_nodes = sorted(set(node_names) - set(records))
    unexpected_nodes = sorted(set(records) - set(node_names))
    if missing_nodes or unexpected_nodes:
        raise DerivativeValidationError(
            "morphometry parcel order does not match the fixed atlas; "
            f"missing={missing_nodes[:5]}, unexpected={unexpected_nodes[:5]}"
        )

    morphometry = np.asarray(
        [[records[name][feature] for feature in MSN_FEATURES] for name in node_names],
        dtype=float,
    )
    if morphometry.shape != (len(nodes), len(MSN_FEATURES)):
        raise DerivativeValidationError("unexpected morphometry matrix shape")
    if not np.all(np.isfinite(morphometry)):
        raise DerivativeValidationError("morphometry contains non-finite values")
    if np.any(morphometry[:, :3] <= 0) or np.any(morphometry[:, 3:] < 0):
        raise DerivativeValidationError(
            "morphometry contains non-positive size/thickness or negative curvature indices"
        )
    msn = build_morphometric_similarity(morphometry)
    sources = [
        _source(left_path, "freesurfer_schaefer_lh_stats"),
        _source(right_path, "freesurfer_schaefer_rh_stats"),
    ]
    if label_table is not None:
        sources.append(_source(Path(label_table), "schaefer400_label_table"))
    return MorphometricNetwork(
        nodes=nodes,
        morphometry=morphometry,
        msn=msn,
        node_mask=np.ones(len(nodes), dtype=bool),
        sources=tuple(sources),
    )
