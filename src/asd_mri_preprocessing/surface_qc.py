"""Label-independent automatic screening for repaired surface FC."""

from __future__ import annotations
from typing import Any
import numpy as np


def assess_surface_qc(metrics: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    failures: list[str] = []
    uncertain: list[str] = []
    checks = [
        ("mean_fd_mm", "maximum_mean_fd_mm", "max"),
        ("retained_frames", "minimum_retained_volumes", "min"),
        ("retained_fraction", "minimum_retained_fraction_after_nss", "min"),
        ("valid_node_fraction", "minimum_valid_node_fraction", "min"),
        ("nominal_regression_dof", "minimum_nominal_regression_dof", "min"),
        (
            "filtered_nuisance_projection_energy_fraction",
            "maximum_nuisance_projection_fraction",
            "max",
        ),
    ]
    for name, key, direction in checks:
        value = metrics.get(name)
        if value is None or not np.isfinite(value):
            uncertain.append(name + "_missing")
        elif (direction == "min" and value < policy[key]) or (
            direction == "max" and value > policy[key]
        ):
            failures.append(name + "_outside_policy")
    if metrics.get("nss_retained") != 0:
        failures.append("NSS_not_removed_or_unverified")
    for name in ("coreg_dice", "coreg_overlap", "norm_dice", "norm_overlap"):
        value = metrics.get(name)
        if value is None or not np.isfinite(value):
            uncertain.append(name + "_missing")
        elif value < policy["minimum_registration_overlap"]:
            failures.append(name + "_below_threshold")
    for name, key in [
        ("longest_censor_gap_seconds", "uncertain_if_censor_gap_seconds_above"),
        ("mean_fc", "uncertain_if_mean_fc_above"),
        ("top_mode_energy_fraction", "uncertain_if_top_mode_energy_above"),
    ]:
        if metrics[name] > policy[key]:
            uncertain.append(name + "_requires_review")
    status = "FAIL" if failures else "UNCERTAIN" if uncertain else "PASS"
    return {
        "auto_qc_status": status,
        "failure_reasons": failures,
        "uncertain_reasons": uncertain,
        "surface_model_ready": status == "PASS",
        "manual_visual_qc": "not_performed",
        "readiness_scope": policy["scope"],
        "policy_version": policy["schema_version"],
    }
