from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image


EXPECTED_ROWS = {
    "validation_effects.parquet": 80_507,
    "holdout_effects.parquet": 79_556,
}

EXPECTED_ARTIFACTS = {
    "causal_training_lineage.json",
    "treatment_support.json",
    "group_support.csv",
    "local_upc_store_support.csv",
    "validation_effect_summary.csv",
    "holdout_effect_summary.csv",
    "category_effects.csv",
    "store_segment_effects.csv",
    "price_band_effects.csv",
    "weekly_effects.csv",
    "robustness_comparison.csv",
    "robustness_full_validation.csv",
    "robustness_common_restricted_validation.csv",
    "optimizer_readiness.json",
    "causal_validation_report.md",
    "validation_effects.parquet",
    "holdout_effects.parquet",
    "experimental_linear_dml.joblib",
    "experimental_modifier_encoder.joblib",
    "treatment_distributions.png",
    "elasticity_distribution_validation.png",
    "elasticity_distribution_holdout.png",
    "weekly_elasticity_validation.png",
    "audited_output_manifest.json",
    "audited_output_manifest.csv",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_effect_frame(path: Path, frame: pd.DataFrame) -> None:
    required = {
        "time_period_index",
        "period_partition",
        "current_log_price",
        "effect_1pct",
        "effect_5pct",
        "elasticity_1pct",
        "elasticity_5pct",
        "finite_demand_response_1pct",
        "finite_demand_response_5pct",
        "elasticity_1pct_lower",
        "elasticity_1pct_upper",
        "elasticity_5pct_lower",
        "elasticity_5pct_upper",
        "UPC__current_price_in_support",
        "UPC__1pct_supported",
        "UPC__5pct_supported",
        "STORE_NUM__current_price_in_support",
        "STORE_NUM__1pct_supported",
        "STORE_NUM__5pct_supported",
        "UPC_STORE_KEY__current_price_in_support",
        "UPC_STORE_KEY__1pct_supported",
        "UPC_STORE_KEY__5pct_supported",
        "UPC",
        "STORE_NUM",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path.name} missing required columns: {missing}")
    expected_partition = "validation" if "validation" in path.name else "holdout"
    partitions = set(frame["period_partition"].dropna().astype(str).unique())
    if partitions != {expected_partition}:
        raise ValueError(f"Unexpected {path.name} partition values: {sorted(partitions)}")
    minimum, maximum = (109, 131) if expected_partition == "validation" else (132, 155)
    periods = pd.to_numeric(frame["time_period_index"], errors="coerce")
    if periods.isna().any() or not periods.between(minimum, maximum).all():
        raise ValueError(f"{path.name} contains periods outside {minimum}-{maximum}")
    numeric_columns = [
        "effect_1pct", "effect_5pct", "elasticity_1pct", "elasticity_5pct",
        "finite_demand_response_1pct", "finite_demand_response_5pct",
    ]
    for column in numeric_columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{path.name}.{column} contains non-finite values")
    current_log_price = pd.to_numeric(frame["current_log_price"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(current_log_price).all():
        raise ValueError(f"{path.name}.current_log_price contains non-finite values")
    for percentage in (1, 5):
        delta = float(np.log1p(percentage / 100.0))
        effect = pd.to_numeric(frame[f"effect_{percentage}pct"], errors="coerce").to_numpy(dtype=float)
        elasticity = pd.to_numeric(frame[f"elasticity_{percentage}pct"], errors="coerce").to_numpy(dtype=float)
        response = pd.to_numeric(frame[f"finite_demand_response_{percentage}pct"], errors="coerce").to_numpy(dtype=float)
        expected_elasticity = effect / delta
        expected_response = 100.0 * (np.exp(effect) - 1.0)
        if not np.allclose(elasticity, expected_elasticity, rtol=1e-7, atol=1e-8):
            raise ValueError(f"{path.name}: elasticity_{percentage}pct does not equal log effect / log price change")
        if not np.allclose(response, expected_response, rtol=1e-7, atol=1e-8):
            raise ValueError(f"{path.name}: finite_demand_response_{percentage}pct formula mismatch")
        lower = pd.to_numeric(frame[f"elasticity_{percentage}pct_lower"], errors="coerce").to_numpy(dtype=float)
        upper = pd.to_numeric(frame[f"elasticity_{percentage}pct_upper"], errors="coerce").to_numpy(dtype=float)
        available = np.isfinite(lower) & np.isfinite(upper)
        if np.any(lower[available] > upper[available]):
            raise ValueError(f"{path.name}: reversed {percentage}% row-level CATE interval bounds")
        for prefix in ("UPC", "STORE_NUM", "UPC_STORE_KEY"):
            for suffix in ("current_price_in_support", f"{percentage}pct_supported"):
                column = f"{prefix}__{suffix}"
                if frame[column].isna().any():
                    raise ValueError(f"{path.name}.{column} contains missing support flags")
                values = frame[column]
                if not values.map(lambda value: isinstance(value, (bool, np.bool_))).all():
                    raise ValueError(f"{path.name}.{column} must contain boolean flags")


def _validate_json(path: Path, payload: Any) -> None:
    if path.name == "audited_output_manifest.json":
        if not isinstance(payload, list):
            raise ValueError("Internal output manifest must be a JSON list")
        names = [entry.get("file_name") for entry in payload if isinstance(entry, dict)]
        if len(names) != len(payload) or len(names) != len(set(names)):
            raise ValueError("Internal output manifest contains malformed or duplicate entries")
        if "audited_output_manifest.json" in names or "audited_output_manifest.csv" in names:
            raise ValueError("Internal manifest must not hash itself or its CSV companion")
        expected_payloads = EXPECTED_ARTIFACTS - {"audited_output_manifest.json", "audited_output_manifest.csv"}
        if set(names) != expected_payloads:
            raise ValueError(f"Internal JSON manifest payload set differs from contract: missing={sorted(expected_payloads-set(names))}, extra={sorted(set(names)-expected_payloads)}")
        for entry in payload:
            artifact_path = path.parent / entry["file_name"]
            if entry.get("verification_result") != "PASS":
                raise ValueError(f"Internal JSON manifest records a failed payload: {entry['file_name']}")
            if not artifact_path.is_file():
                raise ValueError(f"Internal JSON manifest lists missing file: {entry['file_name']}")
            if int(entry.get("size_bytes", -1)) != artifact_path.stat().st_size:
                raise ValueError(f"Internal JSON manifest size mismatch for {entry['file_name']}")
            if str(entry.get("sha256", "")).lower() != file_sha256(artifact_path):
                raise ValueError(f"Internal JSON manifest SHA256 mismatch for {entry['file_name']}")
        return
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    if path.name == "causal_training_lineage.json":
        required = {"treatment", "outcome", "positive_sales_filter", "diagnostics", "split_audit", "complete_partition_audit"}
        missing = sorted(required - set(payload))
        if missing:
            raise ValueError(f"Lineage JSON missing keys: {missing}")
        split = payload["split_audit"]
        if split.get("train_periods", [None, None])[0] != 0 or split.get("train_periods", [None, None])[-1] != 108:
            raise ValueError("Lineage training periods are not 0-108")
        if split.get("validation_periods", [None, None])[0] != 109 or split.get("validation_periods", [None, None])[-1] != 131:
            raise ValueError("Lineage validation periods are not 109-131")
        if split.get("holdout_periods", [None, None])[0] != 132 or split.get("holdout_periods", [None, None])[-1] != 155:
            raise ValueError("Lineage holdout periods are not 132-155")
        coverage = payload["complete_partition_audit"]
        if coverage.get("total_rows") != 524_926 or coverage.get("assigned_rows") != 524_926 or coverage.get("coverage_fraction") != 1.0:
            raise ValueError("Lineage complete partition counts/coverage do not match")
        ate = payload.get("aggregate_ate_inference")
        if not isinstance(ate, dict):
            raise ValueError("Lineage is missing aggregate ate()/ate_interval() results")
        for partition in ("validation", "holdout"):
            if not isinstance(ate.get(partition), dict):
                raise ValueError(f"Aggregate ATE results missing {partition} partition")
            for contrast in ("1pct", "5pct"):
                result = ate[partition].get(contrast)
                if not isinstance(result, dict):
                    raise ValueError(f"Aggregate ATE results missing {partition}/{contrast}")
                status = result.get("inference_available")
                if status not in {"AVAILABLE", "NOT_AVAILABLE"}:
                    raise ValueError(f"Invalid aggregate ATE inference status: {status!r}")
                interval = result.get("ate_elasticity_interval")
                if status == "AVAILABLE":
                    bounds = np.asarray(interval, dtype=float).reshape(-1)
                    if bounds.size != 2 or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
                        raise ValueError(f"Invalid aggregate ATE elasticity interval for {partition}/{contrast}")
                elif interval is not None:
                    raise ValueError(f"Unavailable aggregate ATE interval must be null for {partition}/{contrast}")
    elif path.name == "treatment_support.json":
        required = {"distribution_shift", "1pct_support", "5pct_support"}
        if not required.issubset(payload):
            raise ValueError(f"Treatment support JSON missing keys: {sorted(required-set(payload))}")
        for key in ("1pct_support", "5pct_support"):
            support = payload[key]
            observations = int(support["observation_count"])
            supported = int(support["supported_count"])
            unsupported = int(support["unsupported_count"])
            fraction = float(support["supported_fraction"])
            if supported + unsupported != observations or not 0 <= fraction <= 1:
                raise ValueError(f"Inconsistent global support counts/fraction in {key}")
            if not np.isclose(fraction, supported / observations if observations else 0.0):
                raise ValueError(f"Global support fraction does not reconcile in {key}")
    elif path.name == "optimizer_readiness.json":
        if payload.get("profit_recommendation_ready") is not False:
            raise ValueError("profit_recommendation_ready must remain false")


def _validate_csv_manifest(path: Path, frame: pd.DataFrame) -> None:
    required = {
        "file_name", "size_bytes", "sha256", "file_type",
        "verification_result", "row_count",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Internal CSV manifest missing columns: {missing}")

    names = frame["file_name"].astype(str).tolist()
    expected_payloads = EXPECTED_ARTIFACTS - {
        "audited_output_manifest.json", "audited_output_manifest.csv",
    }
    if len(names) != len(set(names)) or set(names) != expected_payloads:
        raise ValueError("Internal CSV manifest payload names differ from the 23-file contract")

    json_path = path.parent / "audited_output_manifest.json"
    if not json_path.is_file():
        raise ValueError("Internal JSON manifest is required to validate the CSV companion")
    json_entries = json.loads(json_path.read_text(encoding="utf-8-sig"))
    _validate_json(json_path, json_entries)
    entries_by_name = {entry["file_name"]: entry for entry in json_entries}

    for row in frame.to_dict(orient="records"):
        name = row["file_name"]
        expected = entries_by_name[name]
        for column in ("size_bytes", "sha256", "file_type", "verification_result", "row_count"):
            actual_value = row[column]
            expected_value = expected.get(column)
            if pd.isna(actual_value):
                actual_value = None
            elif column in {"size_bytes", "row_count"}:
                actual_value = int(actual_value)
            elif column != "sha256":
                actual_value = str(actual_value)
            if column in {"size_bytes", "row_count"} and expected_value is not None:
                expected_value = int(expected_value)
            if column not in {"size_bytes", "row_count"} and expected_value is not None:
                expected_value = str(expected_value)
            if actual_value != expected_value:
                raise ValueError(
                    f"Internal CSV manifest {column} differs from JSON for {name}"
                )

        artifact_path = path.parent / name
        if row["verification_result"] != "PASS":
            raise ValueError(f"Internal CSV manifest records a failed payload: {name}")
        if not artifact_path.is_file():
            raise ValueError(f"Internal CSV manifest lists missing file: {name}")
        if int(row["size_bytes"]) != artifact_path.stat().st_size:
            raise ValueError(f"Internal CSV manifest size mismatch for {name}")
        if str(row["sha256"]).lower() != file_sha256(artifact_path):
            raise ValueError(f"Internal CSV manifest SHA256 mismatch for {name}")


def _one_hot_encoder(transformer: Any) -> Any | None:
    if hasattr(transformer, "categories_"):
        return transformer
    for step in getattr(transformer, "named_steps", {}).values():
        if hasattr(step, "categories_"):
            return step
    return None


def _known_category_probe(encoder: Any) -> tuple[pd.DataFrame, np.ndarray]:
    feature_names = list(getattr(encoder, "feature_names_in_", []))
    if not feature_names:
        raise ValueError("Fitted modifier encoder has no feature_names_in_")

    probe_values: dict[str, Any] = {name: 0.0 for name in feature_names}
    categorical_columns: set[str] = set()
    for _, transformer, columns in getattr(encoder, "transformers_", []):
        fitted_ohe = _one_hot_encoder(transformer)
        if fitted_ohe is None:
            continue
        if isinstance(columns, str):
            selected_columns = [columns]
        elif isinstance(columns, slice):
            selected_columns = feature_names[columns]
        else:
            selected_columns = list(columns)
            if selected_columns and all(isinstance(item, (int, np.integer)) for item in selected_columns):
                selected_columns = [feature_names[int(item)] for item in selected_columns]
        categories = getattr(fitted_ohe, "categories_", [])
        if len(selected_columns) != len(categories):
            raise ValueError("Fitted OneHotEncoder categories do not match selected input columns")
        for column, values in zip(selected_columns, categories):
            known_values = [value for value in values if not pd.isna(value)]
            if not known_values:
                raise ValueError(f"Fitted OneHotEncoder has no known category for {column}")
            probe_values[str(column)] = known_values[0]
            categorical_columns.add(str(column))

    if not categorical_columns:
        raise ValueError("Modifier encoder contains no fitted OneHotEncoder categories")

    probe = pd.DataFrame([probe_values], columns=feature_names)
    transformed = encoder.transform(probe)
    transformed = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    if transformed.ndim != 2 or transformed.shape[0] != 1 or transformed.shape[1] < 1:
        raise ValueError("Modifier encoder transform probe returned an invalid shape")
    if not np.isfinite(transformed).all():
        raise ValueError("Modifier encoder transform probe returned non-finite values")
    get_feature_names_out = getattr(encoder, "get_feature_names_out", None)
    if callable(get_feature_names_out):
        expected_width = len(get_feature_names_out())
        if transformed.shape[1] != expected_width:
            raise ValueError(
                f"Modifier encoder output width {transformed.shape[1]} "
                f"does not match fitted feature width {expected_width}"
            )
    return probe, transformed


def verify_file(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "relative_path": path.name,
        "file_name": path.name,
        "file_type": path.suffix.lower().lstrip(".") or "unknown",
        "file_size_bytes": path.stat().st_size if path.is_file() else 0,
        "size_bytes": path.stat().st_size if path.is_file() else 0,
        "sha256": file_sha256(path) if path.is_file() else None,
        "verification_result": "FAIL",
        "row_count": None,
        "error": None,
    }
    if not path.is_file():
        result["error"] = "File does not exist"
        return result
    try:
        suffix = path.suffix.lower()
        if suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            _validate_json(path, payload)
            result["file_type"] = "json"
        elif suffix == ".csv":
            frame = pd.read_csv(path)
            result.update(file_type="csv", row_count=int(len(frame)))
            if path.name == "audited_output_manifest.csv":
                _validate_csv_manifest(path, frame)
            if path.name == "local_upc_store_support.csv":
                required = {"evaluation_partition", "support_level", "group_value", "evaluation_observation_count", "1pct_supported_count", "1pct_unsupported_count", "1pct_supported_fraction", "5pct_supported_count", "5pct_unsupported_count", "5pct_supported_fraction"}
                missing = sorted(required - set(frame.columns))
                if missing:
                    raise ValueError(f"Local-support CSV missing columns: {missing}")
                for percentage in (1, 5):
                    supported = pd.to_numeric(frame[f"{percentage}pct_supported_count"], errors="coerce")
                    unsupported = pd.to_numeric(frame[f"{percentage}pct_unsupported_count"], errors="coerce")
                    fraction = pd.to_numeric(frame[f"{percentage}pct_supported_fraction"], errors="coerce")
                    observations = pd.to_numeric(frame["evaluation_observation_count"], errors="coerce")
                    if not np.isfinite(supported).all() or not np.isfinite(unsupported).all() or not np.isfinite(fraction).all() or not np.isfinite(observations).all():
                        raise ValueError(f"Local-support CSV has non-finite {percentage}% counts/fractions")
                    if (supported < 0).any() or (unsupported < 0).any() or (observations < 0).any():
                        raise ValueError(f"Local-support CSV has negative {percentage}% counts")
                    if not np.array_equal((supported + unsupported).to_numpy(dtype=int), observations.to_numpy(dtype=int)):
                        raise ValueError(f"Local-support CSV {percentage}% supported/unsupported counts do not sum to evaluation rows")
                    expected_fraction = np.divide(supported, observations, out=np.zeros(len(frame), dtype=float), where=observations.to_numpy(dtype=float) > 0)
                    if not np.allclose(fraction, expected_fraction, rtol=1e-8, atol=1e-10):
                        raise ValueError(f"Local-support CSV {percentage}% support fractions do not reconcile")
                required_partitions = {"validation_upc_store", "holdout_upc_store"}
                if not required_partitions.issubset(set(frame["evaluation_partition"].astype(str))):
                    raise ValueError("Local-support CSV is missing validation/holdout UPC-store groups")
            elif path.name.startswith("robustness_"):
                if path.name == "robustness_comparison.csv":
                    required = {"specification", "mean_elasticity", "median_elasticity", "standard_deviation", "n_finite_estimates"}
                else:
                    required = {"comparison_population", "evaluation_observations", "specification", "n_finite_estimates", "mean_elasticity"}
                missing = sorted(required - set(frame.columns))
                if missing:
                    raise ValueError(f"{path.name} missing robustness columns: {missing}")
                if path.name == "robustness_full_validation.csv" and not frame["comparison_population"].eq("full_validation").all():
                    raise ValueError("Full robustness table has an unexpected evaluation population")
                if path.name == "robustness_common_restricted_validation.csv" and not frame["comparison_population"].eq("common_restricted_validation").all():
                    raise ValueError("Restricted robustness table has an unexpected evaluation population")
        elif suffix == ".parquet":
            frame = pd.read_parquet(path)
            result.update(file_type="parquet", row_count=int(len(frame)))
            expected = EXPECTED_ROWS.get(path.name)
            if expected is not None and len(frame) != expected:
                raise ValueError(f"Expected {expected} rows, found {len(frame)}")
            _validate_effect_frame(path, frame)
        elif suffix == ".joblib":
            artifact = joblib.load(path)
            if path.name == "experimental_linear_dml.joblib":
                required_methods = ("effect", "effect_interval", "ate", "ate_interval")
                missing_methods = [name for name in required_methods if not callable(getattr(artifact, name, None))]
                if type(artifact).__name__ != "LinearDML" or missing_methods:
                    raise TypeError(f"Expected EconML LinearDML with required APIs; missing={missing_methods}, type={type(artifact).__name__}")
                result["loaded_type"] = f"{type(artifact).__module__}.{type(artifact).__name__}"
            elif path.name == "experimental_modifier_encoder.joblib":
                if type(artifact).__name__ != "ColumnTransformer" or not callable(getattr(artifact, "transform", None)):
                    raise TypeError(f"Expected sklearn ColumnTransformer with transform(); got {type(artifact).__name__}")
                _known_category_probe(artifact)
                result["loaded_type"] = f"{type(artifact).__module__}.{type(artifact).__name__}"
            result["file_type"] = "joblib"
        elif suffix == ".png":
            with Image.open(path) as image:
                image.verify()
            result["file_type"] = "png"
        elif suffix == ".md":
            if not path.read_text(encoding="utf-8").strip():
                raise ValueError("Markdown file is empty")
            result["file_type"] = "markdown"
        else:
            raise ValueError(f"Unsupported artifact type: {suffix}")
        result["verification_result"] = "PASS"
    except Exception as exc:  # preserve an auditable per-file failure record
        result["verification_result"] = "FAIL"
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def format_readback_summary(
    actual_count: int,
    expected_count: int,
    manifest: list[dict[str, Any]],
    missing: list[str],
    unexpected: list[str],
) -> str:
    passed = sum(row.get("verification_result") == "PASS" for row in manifest)
    failed = [row for row in manifest if row.get("verification_result") != "PASS"]
    lines = [
        "AUDITED-V2 READ-BACK SUMMARY",
        f"Expected artifacts: {expected_count}",
        f"Actual files: {actual_count}",
        f"Verified: {passed} PASS, {len(failed)} FAIL",
        f"Missing: {missing}",
        f"Unexpected: {unexpected}",
        "Failure details:",
    ]
    if failed:
        for row in failed:
            name = row.get("file_name", "<unknown>")
            error = row.get("error") or "No error detail recorded"
            lines.append(f"- {name}: {error}")
    else:
        lines.append("- none")
    lines.append(
        "FINAL STATUS: FAIL"
        if failed or missing or unexpected or actual_count != expected_count
        else "FINAL STATUS: PASS"
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Read back and manifest audited-v2 causal artifacts.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest-prefix", type=Path, default=None,
                        help="Prefix for CSV/JSON manifests; defaults beside the artifact directory.")
    args = parser.parse_args()
    directory = args.directory
    if not directory.is_dir():
        raise SystemExit(f"Audited-v2 directory not found: {directory}")

    entries = sorted(directory.iterdir())
    paths = [path for path in entries if path.is_file()]
    actual_names = {path.name for path in paths}
    missing = sorted(EXPECTED_ARTIFACTS - actual_names)
    unexpected = sorted(
        [*actual_names - EXPECTED_ARTIFACTS]
        + [path.name + "/" for path in entries if not path.is_file()]
    )
    manifest = [verify_file(path) for path in paths]
    for name in missing:
        manifest.append({
            "relative_path": name, "file_name": name,
            "file_type": Path(name).suffix.lower().lstrip("."),
            "file_size_bytes": 0, "sha256": None,
            "verification_result": "FAIL", "row_count": None,
            "error": "Expected artifact is missing",
        })
    failures = [row for row in manifest if row["verification_result"] != "PASS"]
    if unexpected:
        failures.append({"file_name": "<directory>", "verification_result": "FAIL",
                         "error": f"Unexpected files: {unexpected}"})

    prefix = args.manifest_prefix or (directory.parent / "audited_v2_verified_manifest")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = prefix.with_suffix(".csv")
    json_path = prefix.with_suffix(".json")
    frame = pd.DataFrame(manifest)
    frame.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")

    print(format_readback_summary(
        actual_count=len(paths),
        expected_count=len(EXPECTED_ARTIFACTS),
        manifest=manifest,
        missing=missing,
        unexpected=unexpected,
    ))
    print(f"CSV manifest: {csv_path}")
    print(f"JSON manifest: {json_path}")
    print(f"CSV manifest SHA256: {file_sha256(csv_path)}")
    print(f"JSON manifest SHA256: {file_sha256(json_path)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()