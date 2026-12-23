from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import csv
from pathlib import Path
from typing import Any

import joblib
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED = {
    "lightgbm_demand.joblib": {"role": "demand_forecasting", "size": None, "sha256": None, "roots": ("artifacts/demand_model", "models")},
    "linear_dml.joblib": {"role": "original_dml", "size": None, "sha256": None, "roots": ("artifacts/causal_model",)},
    "dml_effect_modifier_encoder.joblib": {"role": "original_modifier_encoder", "size": None, "sha256": None, "roots": ("artifacts/causal_model",)},
    "experimental_linear_dml.joblib": {"role": "experimental_dml", "size": 6128849, "sha256": None, "roots": ("reports/causal_validation/audited_v2",)},
    "experimental_modifier_encoder.joblib": {"role": "experimental_modifier_encoder", "size": 2562, "sha256": None, "roots": ("reports/causal_validation/audited_v2",)},
}

REQUIRED_SUPPORT_COLUMNS = [
    "UPC__current_price_in_support",
    "UPC__1pct_supported",
    "UPC__5pct_supported",
    "STORE_NUM__current_price_in_support",
    "STORE_NUM__1pct_supported",
    "STORE_NUM__5pct_supported",
    "UPC_STORE_KEY__current_price_in_support",
    "UPC_STORE_KEY__1pct_supported",
    "UPC_STORE_KEY__5pct_supported",
]

REQUIRED_LOCAL_SUPPORT_COLUMNS = [
    "group_value",
    "training_observation_count",
    "training_unique_price_count",
    "sparse_group",
    "insufficient_observations",
    "insufficient_price_variation",
    "missing_training_group",
    "training_observed_min",
    "training_observed_max",
    "training_p05",
    "training_p95",
    "1pct_supported_count",
    "5pct_supported_count",
]

EXTERNAL_MANIFEST_HASHES = {
    "audited_v2_verified_phase6_6_final.json": "ba3e1d2c2088fe05650e298c91b7cc1381a56489eba89b5a40db012c5aaf6573",
    "audited_v2_verified_phase6_6_final.csv": "c910c087eacc2fe6d80940505f8535a0260f6e9c64616cf3a97e662905f19000",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_roots() -> dict[str, Path | None]:
    artifact = Path(os.environ["DP_ARTIFACT_ROOT"]).expanduser() if os.environ.get("DP_ARTIFACT_ROOT") else None
    data = Path(os.environ["DP_DATA_ROOT"]).expanduser() if os.environ.get("DP_DATA_ROOT") else None
    support = Path(os.environ["DP_SUPPORT_ROOT"]).expanduser() if os.environ.get("DP_SUPPORT_ROOT") else None
    manifest = Path(os.environ["DP_MANIFEST_ROOT"]).expanduser() if os.environ.get("DP_MANIFEST_ROOT") else None
    return {"artifact": artifact, "data": data, "support": support, "manifest": manifest}


def find_artifact(root: Path | None, name: str, registered_roots: tuple[str, ...]) -> Path | None:
    if root is None:
        return None
    candidates = [root / relative / name for relative in registered_roots]
    matches = [path for path in candidates if path.is_file()]
    return matches[0] if len(matches) == 1 else None


def inspect_parquet(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"status": "missing", "columns": [], "rows": None}
    try:
        parquet = pq.ParquetFile(path)
        return {"status": "valid", "columns": parquet.schema.names, "rows": parquet.metadata.num_rows}
    except Exception as exc:
        return {"status": "invalid", "columns": [], "rows": None, "error": type(exc).__name__ + ": " + str(exc)}


def manifest_inventory(manifest_path: Path) -> list[dict[str, Any]]:
    if manifest_path.suffix.lower() == ".json":
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("Final JSON manifest must be a list.")
        return payload
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def main() -> int:
    roots = resolve_roots()
    artifact_root = roots["artifact"]
    report: dict[str, Any] = {
        "status": "blocked",
        "platform": {"python": platform.python_version(), "system": platform.system()},
        "configured_roots": {key: str(value) if value else None for key, value in roots.items()},
        "artifacts": {},
        "support": {},
        "lineage": {},
        "missing_configuration": [],
    }

    for key in ("DP_ARTIFACT_ROOT", "DP_DATA_ROOT", "DP_SUPPORT_ROOT", "DP_MANIFEST_ROOT"):
        if not os.environ.get(key):
            report["missing_configuration"].append(key)

    failures = 0
    for name, metadata in EXPECTED.items():
        path = find_artifact(artifact_root, name, metadata["roots"])
        item: dict[str, Any] = {"registered_role": metadata["role"], "status": "missing", "path": None}
        if path is not None:
            item.update({"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256(path)})
            if metadata["size"] is not None and path.stat().st_size != metadata["size"]:
                item["status"] = "size_mismatch"
                failures += 1
            elif metadata["sha256"] is not None and item["sha256"] != metadata["sha256"]:
                item["status"] = "checksum_mismatch"
                failures += 1
            else:
                if metadata["role"] in {"demand_forecasting", "original_dml", "original_modifier_encoder"}:
                    item["status"] = "PRESENT_INTEGRITY_UNVERIFIED"
                    item["readable"] = "NOT_DESERIALIZED"
                    failures += 1
                else:
                    item["status"] = "PRESENT_EXPECTED_EXTERNAL_INTEGRITY_PENDING"
                    item["readable"] = "NOT_DESERIALIZED"
        else:
            failures += 1
        report["artifacts"][name] = item

    support_root = roots["support"]
    support_candidates = [support_root / "local_upc_store_support.csv"] if support_root else []
    support_path = support_candidates[0] if support_candidates and support_candidates[0].is_file() else None
    if support_path is None:
        report["support"] = {"status": "missing", "path": None, "required_columns": REQUIRED_SUPPORT_COLUMNS}
        failures += 1
    else:
        import pandas as pd
        try:
            frame = pd.read_csv(support_path)
            missing = [column for column in REQUIRED_LOCAL_SUPPORT_COLUMNS if column not in frame.columns]
            report["support"] = {"status": "valid" if not missing else "invalid_schema", "path": str(support_path), "rows": len(frame), "columns": list(frame.columns), "missing_columns": missing}
            if missing:
                failures += 1
        except Exception as exc:
            report["support"] = {"status": "invalid", "path": str(support_path), "error": type(exc).__name__ + ": " + str(exc)}
            failures += 1

    for name in ("validation_effects.parquet", "holdout_effects.parquet"):
        base = roots["artifact"] / "reports" / "causal_validation" / "audited_v2" if roots["artifact"] else None
        path = base / name if base else None
        result = inspect_parquet(path) if path else {"status": "missing", "columns": [], "rows": None}
        missing = [column for column in REQUIRED_SUPPORT_COLUMNS if column not in result["columns"]]
        result["missing_support_columns"] = missing
        report["support"][name] = result
        if result["status"] != "valid" or missing:
            failures += 1

    external: dict[str, Any] = {}
    manifest_root = roots["manifest"]
    candidate_manifest_roots = [manifest_root] if manifest_root else []
    if manifest_root and manifest_root.name == "audited_v2":
        candidate_manifest_roots.append(manifest_root.parent)
    if artifact_root:
        candidate_manifest_roots.append(artifact_root / "reports" / "causal_validation")
    candidate_manifest_roots = list(dict.fromkeys(root.resolve() for root in candidate_manifest_roots if root))

    manifest_paths: dict[str, Path] = {}
    for name in EXTERNAL_MANIFEST_HASHES:
        matches = [root / name for root in candidate_manifest_roots if root and (root / name).is_file()]
        if not matches:
            for root in candidate_manifest_roots:
                if root and root.is_dir():
                    matches.extend(path for path in root.rglob(name) if path.is_file())
        if len(matches) == 1:
            manifest_paths[name] = matches[0]

    inventories: dict[str, list[dict[str, Any]]] = {}
    for name, expected_hash in EXTERNAL_MANIFEST_HASHES.items():
        path = manifest_paths.get(name)
        if not path:
            external[name] = {"status": "missing", "path": None, "expected_sha256": expected_hash}
            failures += 1
            continue
        actual_hash = sha256(path)
        item = {
            "status": "HASH_VERIFIED" if actual_hash.lower() == expected_hash.lower() else "checksum_mismatch",
            "path": str(path),
            "expected_sha256": expected_hash,
            "sha256": actual_hash,
        }
        if actual_hash.lower() != expected_hash.lower():
            external[name] = item
            failures += 1
            continue
        try:
            inventories[name] = manifest_inventory(path)
            item["entries"] = len(inventories[name])
        except Exception as exc:
            item["status"] = "invalid_manifest"
            item["error"] = type(exc).__name__ + ": " + str(exc)
            failures += 1
        external[name] = item

    payload_root = None
    if manifest_root:
        payload_root = manifest_root if manifest_root.name == "audited_v2" else manifest_root / "audited_v2"
    if payload_root is None and artifact_root:
        payload_root = artifact_root / "reports" / "causal_validation" / "audited_v2"

    external["inventory"] = {"payload_root": str(payload_root) if payload_root else None}
    json_name = "audited_v2_verified_phase6_6_final.json"
    csv_name = "audited_v2_verified_phase6_6_final.csv"
    if json_name in inventories and csv_name in inventories:
        json_rows = inventories[json_name]
        csv_rows = inventories[csv_name]
        json_by_name = {str(row.get("file_name") or row.get("name")): row for row in json_rows}
        csv_by_name = {str(row.get("file_name") or row.get("name")): row for row in csv_rows}
        missing_csv = sorted(set(json_by_name) - set(csv_by_name))
        missing_json = sorted(set(csv_by_name) - set(json_by_name))
        duplicates = [name for name in set(json_by_name) if sum(str(row.get("file_name") or row.get("name")) == name for row in json_rows) > 1]
        crosscheck = {"json_entries": len(json_rows), "csv_entries": len(csv_rows), "missing_csv": missing_csv, "missing_json": missing_json, "duplicates": duplicates}
        if missing_csv or missing_json or duplicates or len(json_rows) != len(csv_rows):
            failures += 1
        verified_payloads = 0
        hash_failures = []
        size_failures = []
        missing_files = []
        if payload_root:
            actual_files = {path.name for path in payload_root.iterdir() if path.is_file()} if payload_root.is_dir() else set()
            listed_files = set(json_by_name)
            unexpected = sorted(actual_files - listed_files)
            missing_listed = sorted(listed_files - actual_files)
            crosscheck["unexpected_files"] = unexpected
            crosscheck["missing_files"] = missing_listed
            for name, row in json_by_name.items():
                path = payload_root / name
                if not path.is_file():
                    missing_files.append(name)
                    continue
                expected_hash = str(row.get("sha256") or "")
                if len(expected_hash) != 64 or any(char not in "0123456789abcdefABCDEF" for char in expected_hash):
                    hash_failures.append(f"{name}: invalid expected SHA256")
                    continue
                actual_hash = sha256(path)
                if actual_hash.lower() != expected_hash.lower():
                    hash_failures.append(name)
                expected_size = row.get("file_size_bytes", row.get("size_bytes"))
                try:
                    if expected_size not in (None, "") and int(expected_size) != path.stat().st_size:
                        size_failures.append(name)
                except (TypeError, ValueError):
                    size_failures.append(f"{name}: invalid manifest size")
                csv_row = csv_by_name.get(name, {})
                if str(csv_row.get("sha256") or "").lower() != expected_hash.lower():
                    hash_failures.append(f"{name}: CSV hash mismatch")
                if str(name) not in {"audited_output_manifest.csv", "audited_output_manifest.json"}:
                    verified_payloads += 1
            crosscheck["verified_payloads"] = verified_payloads
            internal_manifests = sum(name in {"audited_output_manifest.csv", "audited_output_manifest.json"} for name in json_by_name)
            crosscheck["internal_manifests"] = internal_manifests
            if verified_payloads != 23 or internal_manifests != 2:
                failures += 1
            crosscheck["hash_failures"] = hash_failures
            crosscheck["size_failures"] = size_failures
            crosscheck["missing_files"] = missing_files or crosscheck.get("missing_files", [])
            if hash_failures or size_failures or missing_files or unexpected:
                failures += 1
        external["inventory"].update(crosscheck)
        if payload_root:
            for artifact_name in ("experimental_linear_dml.joblib", "experimental_modifier_encoder.joblib"):
                row = json_by_name.get(artifact_name)
                artifact_path = payload_root / artifact_name
                artifact_report = report["artifacts"].get(artifact_name)
                if not row or not artifact_path.is_file() or artifact_report is None:
                    continue
                expected_hash = str(row.get("sha256") or "")
                if len(expected_hash) == 64 and sha256(artifact_path).lower() == expected_hash.lower():
                    try:
                        loaded = joblib.load(artifact_path)
                        artifact_report["status"] = "HASH_VERIFIED_READABLE"
                        artifact_report["readable"] = "READABLE"
                        artifact_report["python_type"] = type(loaded).__name__
                    except Exception as exc:
                        artifact_report["status"] = "HASH_VERIFIED_UNREADABLE"
                        artifact_report["readable"] = "UNREADABLE"
                        artifact_report["error"] = type(exc).__name__ + ": " + str(exc)
                        failures += 1
                else:
                    artifact_report["status"] = "HASH_MISMATCH_NOT_DESERIALIZED"
                    artifact_report["readable"] = "NOT_DESERIALIZED"
                    failures += 1
    report["external_manifests"] = external

    lineage_root = (manifest_root.parent if manifest_root and manifest_root.name == "audited_v2" else manifest_root) or (artifact_root / "reports" / "causal_validation" / "audited_v2" if artifact_root else None)
    if lineage_root and lineage_root.name != "audited_v2":
        audited_lineage_root = lineage_root / "audited_v2"
        if audited_lineage_root.is_dir():
            lineage_root = audited_lineage_root
    lineage_path = lineage_root / "causal_training_lineage.json" if lineage_root else None
    if lineage_path and lineage_path.is_file():
        try:
            lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
            aggregate = lineage.get("aggregate_ate_inference")
            report["lineage"] = {"status": "valid" if isinstance(aggregate, dict) else "invalid_schema", "path": str(lineage_path), "sha256": sha256(lineage_path), "aggregate_ate_inference": isinstance(aggregate, dict)}
            if not isinstance(aggregate, dict):
                failures += 1
        except Exception as exc:
            report["lineage"] = {"status": "invalid", "path": str(lineage_path), "error": type(exc).__name__ + ": " + str(exc)}
            failures += 1
    else:
        report["lineage"] = {"status": "missing", "path": None}
        failures += 1

    if failures == 0:
        report["status"] = "pass"
    output = json.dumps(report, indent=2, ensure_ascii=False)
    print(output)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
