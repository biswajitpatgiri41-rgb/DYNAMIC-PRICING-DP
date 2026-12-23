from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = (
    PROJECT_ROOT
    / "reports"
    / "causal_validation"
    / "DP05_AUDITED_V2_READBACK_FINAL.ipynb"
)
VERIFIER_PATH = PROJECT_ROOT / "scripts" / "verify_causal_validation_outputs.py"
ROBUSTNESS_PATH = PROJECT_ROOT / "ml" / "evaluation" / "causal_robustness.py"


def build_notebook() -> nbf.NotebookNode:
    notebook = nbf.v4.new_notebook()
    notebook.metadata = {
        "kernelspec": {"display_name": "Colab", "language": "python", "name": "colab"},
        "language_info": {"name": "python", "version": "3"},
        "colab": {"name": NOTEBOOK_PATH.name},
        "purpose": "phase6-6 audited-v2 artifact recovery",
        "retrains_models": False,
        "fits_estimators": False,
    }

    notebook.cells.append(nbf.v4.new_markdown_cell(
        """# Phase 6.6 — Audited-v2 Artifact Recovery

This notebook repairs only incomplete derived DP05 artifacts. It does not fit,
train or overwrite any original or experimental model. A successful fitted
experimental DML model is loaded for `ate()` / `ate_interval()` inference only.
"""
    ))
    notebook.cells.append(nbf.v4.new_code_cell(
        """import sys
import importlib.util
import subprocess
from pathlib import Path

try:
    import google.colab
    from google.colab import drive
except ImportError as exc:
    raise RuntimeError(
        "Phase 6.6 requires the hosted Google Colab runtime; "
        f"active executable is {sys.executable!r}."
    ) from exc

print("Google Colab runtime confirmed.")
print("sys.executable:", sys.executable)
print("Python:", sys.version.split()[0])

if importlib.util.find_spec("econml") is None:
    print("EconML missing; installing into the active Colab interpreter.")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "econml>=0.17.1,<0.18",
    ])
    importlib.invalidate_caches()

if importlib.util.find_spec("econml") is None:
    raise RuntimeError(
        "EconML installation did not complete for the active Python interpreter."
    )

import econml
print("EconML:", getattr(econml, "__version__", "unknown"))
drive.mount("/content/drive", force_remount=False)

MY_DRIVE = Path("/content/drive/MyDrive")
if not MY_DRIVE.is_dir():
    raise FileNotFoundError(
        "Google Drive mounted, but MyDrive is unavailable at " + str(MY_DRIVE)
    )

canonical = MY_DRIVE / "Dynamic_Pricing_DP"
candidates = [canonical]
candidates.extend(MY_DRIVE.glob("*/Dynamic_Pricing_DP"))
existing_candidates = [path for path in candidates if path.is_dir()]
if not existing_candidates:
    top_level = sorted(path.name for path in MY_DRIVE.iterdir())
    raise FileNotFoundError(
        "Dynamic_Pricing_DP project directory was not found. "
        f"Checked {[str(path) for path in candidates]}; "
        f"MyDrive top-level entries={top_level[:100]}"
    )
if len(existing_candidates) > 1:
    raise RuntimeError(
        "Multiple candidate Drive project roots found; refusing ambiguous selection: "
        + ", ".join(str(path) for path in existing_candidates)
    )

PROJECT_DRIVE = existing_candidates[0]
OUTPUT_DIR = PROJECT_DRIVE / "reports" / "causal_validation" / "audited_v2"
REPORT_DIR = OUTPUT_DIR.parent
if not OUTPUT_DIR.is_dir():
    report_contents = (
        sorted(path.name for path in REPORT_DIR.iterdir())
        if REPORT_DIR.is_dir() else []
    )
    raise FileNotFoundError(
        f"Audited-v2 directory not found: {OUTPUT_DIR}; "
        f"causal_validation contents={report_contents[:100]}"
    )

print("Google Colab:", bool(importlib.util.find_spec("google.colab")))
print("EconML importable:", bool(importlib.util.find_spec("econml")))
print("Google Drive mounted:", MY_DRIVE.is_dir())
print("Actual Drive project root:", PROJECT_DRIVE)
print("Audited-v2:", OUTPUT_DIR)
"""
    ))
    notebook.cells.append(nbf.v4.new_markdown_cell(
        "## 2. Preserve existing evidence and create the repair backup"
    ))
    notebook.cells.append(nbf.v4.new_code_cell(
        """import hashlib
import json
import shutil
from datetime import datetime, timezone

# These are the only pre-existing payloads this recovery cell will modify.
required_backup_names = [
    "causal_training_lineage.json",
    "validation_effects.parquet",
    "holdout_effects.parquet",
]
# Manifests are derived outputs: preserve them when present, but do not block
# recovery merely because a companion manifest has not been generated yet.
optional_backup_names = [
    "audited_output_manifest.json",
    "audited_output_manifest.csv",
]

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

print("Canonical project root:", PROJECT_DRIVE)
print("Canonical audited-v2:", OUTPUT_DIR)

missing_required = []
for name in required_backup_names:
    source = OUTPUT_DIR / name
    print("Required preservation source:", source, "exists=", source.is_file())
    if not source.is_file():
        missing_required.append(str(source))

existing_optional = []
for name in optional_backup_names:
    source = OUTPUT_DIR / name
    exists = source.is_file()
    print("Optional derived manifest:", source, "exists=", exists)
    if exists:
        existing_optional.append(name)

if missing_required:
    print("Missing required preservation sources:")
    for source in missing_required:
        print("-", source)
    print("Existing audited-v2 directory contents:")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print("-", path.name, "is_file=", path.is_file())
    raise FileNotFoundError(
        "Required source artifacts are unavailable; no repair writes were made. "
        "Missing: " + ", ".join(missing_required)
    )

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
BACKUP_DIR = REPORT_DIR / "repair_backups" / f"phase6_6_{stamp}"
BACKUP_DIR.mkdir(parents=True, exist_ok=False)
backup_names = required_backup_names + existing_optional
backup_entries = []

print("Timestamped recovery backup:", BACKUP_DIR)
for name in backup_names:
    source = OUTPUT_DIR / name
    destination = BACKUP_DIR / name
    shutil.copy2(source, destination)
    source_hash = sha256(source)
    backup_hash = sha256(destination)
    if destination.stat().st_size != source.stat().st_size or backup_hash != source_hash:
        raise RuntimeError(
            f"Backup integrity mismatch for {name}: "
            f"source_size={source.stat().st_size}, backup_size={destination.stat().st_size}, "
            f"source_sha256={source_hash}, backup_sha256={backup_hash}"
        )
    backup_entries.append({
        "file_name": name,
        "source_path": str(source),
        "backup_path": str(destination),
        "size_bytes": destination.stat().st_size,
        "sha256": backup_hash,
    })
    print("Backed up:", name, "size=", destination.stat().st_size, "sha256=", backup_hash)

backup_manifest = {
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "project_root": str(PROJECT_DRIVE),
    "audited_v2_directory": str(OUTPUT_DIR),
    "files": backup_entries,
}
backup_manifest_path = BACKUP_DIR / "backup_manifest.json"
backup_manifest_path.write_text(json.dumps(backup_manifest, indent=2), encoding="utf-8")
reopened_backup_manifest = json.loads(
    backup_manifest_path.read_text(encoding="utf-8")
)
if reopened_backup_manifest != backup_manifest:
    raise RuntimeError("Recovery backup manifest did not reopen exactly.")

print(
    "All required existing artifacts backed up and verified:",
    len(required_backup_names),
    "required;",
    len(existing_optional),
    "optional manifests preserved."
)
"""
    ))
    notebook.cells.append(nbf.v4.new_markdown_cell(
        "## 3. Load real panel, fitted experimental model and fitted encoder"
    ))
    notebook.cells.append(nbf.v4.new_code_cell(
        """import json

import joblib
import numpy as np
import pandas as pd

PANEL_PATH = PROJECT_DRIVE / "datasets" / "processed" / "clean_product_store_week_panel.parquet"
PREPROCESSING_PATH = PROJECT_DRIVE / "metadata" / "preprocessing_configuration.joblib"
MODEL_PATH = OUTPUT_DIR / "experimental_linear_dml.joblib"
ENCODER_PATH = OUTPUT_DIR / "experimental_modifier_encoder.joblib"
required = [PANEL_PATH, PREPROCESSING_PATH, MODEL_PATH, ENCODER_PATH]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise FileNotFoundError("Missing required repair inputs:\\n" + "\\n".join(missing))

panel = pd.read_parquet(PANEL_PATH)
column_mapping = joblib.load(PREPROCESSING_PATH)
experimental_dml = joblib.load(MODEL_PATH)
modifier_encoder = joblib.load(ENCODER_PATH)
lineage = json.loads((OUTPUT_DIR / "causal_training_lineage.json").read_text(encoding="utf-8"))
validation_effects = pd.read_parquet(OUTPUT_DIR / "validation_effects.parquet")
holdout_effects = pd.read_parquet(OUTPUT_DIR / "holdout_effects.parquet")

print("Clean panel rows:", len(panel))
print("Experimental DML:", type(experimental_dml).__name__)
print("Modifier encoder:", type(modifier_encoder).__name__)
print("Validation saved rows:", len(validation_effects))
print("Holdout saved rows:", len(holdout_effects))
"""
    ))
    notebook.cells.append(nbf.v4.new_markdown_cell(
        "## 4. Reconstruct exact DML sample and row identities"
    ))
    if not ROBUSTNESS_PATH.is_file():
        raise FileNotFoundError(f"Robustness module missing: {ROBUSTNESS_PATH}")
    notebook.cells.append(nbf.v4.new_code_cell(
        ROBUSTNESS_PATH.read_text(encoding="utf-8")
    ))
    notebook.cells.append(nbf.v4.new_code_cell(
        """dml_sample = reconstruct_dml_training_sample(panel, column_mapping)
rows = dml_sample.rows
X_modifiers = dml_sample.modifiers
T = dml_sample.treatment.to_numpy(dtype=float)

ordered_periods = sorted({int(value) for value in rows["time_period_index"].tolist()})
split_audit = derive_chronological_partitions(ordered_periods)
partition_counts = assert_complete_temporal_partition(
    rows["time_period_index"].to_numpy(dtype=int),
    split_audit,
)
train_periods = tuple(split_audit["train_periods"])
validation_periods = tuple(split_audit["validation_periods"])
holdout_periods = tuple(split_audit["holdout_periods"])

train_mask = rows["time_period_index"].isin(train_periods)
validation_mask = rows["time_period_index"].isin(validation_periods)
holdout_mask = rows["time_period_index"].isin(holdout_periods)

expected_counts = {
    "train": (364_863, 0, 108),
    "validation": (80_507, 109, 131),
    "holdout": (79_556, 132, 155),
}
for name, (expected, low, high) in expected_counts.items():
    mask = train_mask if name == "train" else (validation_mask if name == "validation" else holdout_mask)
    actual = int(mask.sum())
    if actual != expected:
        raise RuntimeError(f"{name} row count mismatch: expected {expected}, actual {actual}")
    periods = sorted({int(value) for value in rows.loc[mask, "time_period_index"].tolist()})
    if periods != list(range(low, high + 1)):
        raise RuntimeError(f"{name} period mismatch: {periods[:3]} ... {periods[-3:]}")

if int(len(rows)) != 524_926:
    raise RuntimeError(f"Complete DML partition must contain 524926 rows; got {len(rows)}")

print("Partition counts:", partition_counts)
print("Training/validation/holdout:", int(train_mask.sum()), int(validation_mask.sum()), int(holdout_mask.sum()))
"""
    ))
    notebook.cells.append(nbf.v4.new_markdown_cell(
        "## 5. Reconstruct aggregate ATE and 95% confidence intervals without fitting"
    ))
    notebook.cells.append(nbf.v4.new_code_cell(
        """ate_results = {}
for partition_name, partition_mask in (
    ("validation", validation_mask),
    ("holdout", holdout_mask),
):
    partition_modifiers = X_modifiers.loc[partition_mask]
    partition_X = modifier_encoder.transform(partition_modifiers)
    partition_T0 = T[partition_mask.to_numpy()]
    partition_results = {}
    for percentage in (1.0, 5.0):
        delta = percentage_to_log_change(percentage)
        partition_T1 = partition_T0 + delta
        try:
            effect = np.asarray(
                experimental_dml.ate(
                    X=partition_X,
                    T0=partition_T0,
                    T1=partition_T1,
                ),
                dtype=float,
            ).reshape(-1)
            ate_effect = float(effect.mean()) if effect.size else float("nan")
            if not np.isfinite(ate_effect):
                raise ValueError("Non-finite aggregate ATE")
            lower_raw, upper_raw = experimental_dml.ate_interval(
                X=partition_X,
                T0=partition_T0,
                T1=partition_T1,
                alpha=0.05,
            )
            lower = np.asarray(lower_raw, dtype=float).reshape(-1)
            upper = np.asarray(upper_raw, dtype=float).reshape(-1)
            if lower.size == 1 and upper.size == 1 and np.isfinite(lower).all() and np.isfinite(upper).all() and lower[0] <= upper[0]:
                ate_effect_interval = [float(lower[0]), float(upper[0])]
                ate_elasticity_interval = [
                    float(lower[0] / delta),
                    float(upper[0] / delta),
                ]
                partition_result = {
                    "ate_effect": ate_effect,
                    "ate_elasticity": ate_effect / delta,
                    "ate_effect_interval": ate_effect_interval,
                    "ate_elasticity_interval": ate_elasticity_interval,
                    "inference_available": "AVAILABLE",
                    "evaluation_observations": int(partition_mask.sum()),
                    "status": "AVAILABLE",
                    "error": None,
                }
            else:
                partition_result = {
                    "ate_effect": ate_effect,
                    "ate_elasticity": ate_effect / delta,
                    "ate_effect_interval": None,
                    "ate_elasticity_interval": None,
                    "inference_available": "NOT_AVAILABLE",
                    "evaluation_observations": int(partition_mask.sum()),
                    "status": "NOT_AVAILABLE",
                    "error": "EconML returned no finite ordered aggregate interval.",
                }
        except Exception as exc:
            partition_result = {
                "ate_effect": None,
                "ate_elasticity": None,
                "ate_effect_interval": None,
                "ate_elasticity_interval": None,
                "inference_available": "NOT_AVAILABLE",
                "evaluation_observations": int(partition_mask.sum()),
                "status": "NOT_AVAILABLE",
                "error": f"{type(exc).__name__}: {exc}",
            }
        partition_results[f"{int(percentage)}pct"] = partition_result
    ate_results[partition_name] = partition_results

print(json.dumps(ate_results, indent=2))
"""
    ))
    notebook.cells.append(nbf.v4.new_markdown_cell(
        "## 6. Reconstruct nine training-only support columns in saved row order"
    ))
    notebook.cells.append(nbf.v4.new_code_cell(
        """product_col = column_mapping["product_id"]
store_col = column_mapping["store_id"]
time_col = column_mapping["time_period"]
price_col = column_mapping["shelf_price"]

def normalized_key(frame):
    out = frame.copy()
    out["_time_key"] = pd.to_numeric(out["time_period_index"], errors="raise").astype(np.int64)
    out["_upc_key"] = null_safe_labels(out["UPC"]).astype(str)
    out["_store_key"] = null_safe_labels(out["STORE_NUM"]).astype(str)
    out["_observation_key"] = (
        out["_time_key"].astype(str)
        + "|"
        + out["_upc_key"].astype(str)
        + "|"
        + out["_store_key"].astype(str)
    )
    if out["_observation_key"].duplicated().any():
        raise RuntimeError("Effect frame contains duplicate composite observation keys.")
    return out

def add_support_columns(effect_frame, partition_name, partition_mask):
    if len(effect_frame) != int(partition_mask.sum()):
        raise RuntimeError(f"{partition_name}: saved/evaluation row count mismatch")
    current = normalized_key(effect_frame)
    partition_rows = rows.loc[partition_mask].copy()
    partition_rows["UPC"] = partition_rows[product_col].astype("string").str.strip()
    partition_rows["STORE_NUM"] = partition_rows[store_col].astype("string").str.strip()
    partition_rows["time_period_index"] = pd.to_numeric(
        partition_rows["time_period_index"], errors="raise"
    ).astype(np.int64)
    partition_rows["current_log_price"] = T[partition_mask.to_numpy()]
    partition_rows = normalized_key(partition_rows)
    if set(current["_observation_key"]) != set(partition_rows["_observation_key"]):
        raise RuntimeError(f"{partition_name}: composite keys do not match DML sample exactly")

    partition_rows = partition_rows.copy()
    partition_rows["__reconstructed_price"] = np.exp(
        T[partition_mask.to_numpy()]
    )
    partition_rows = partition_rows.set_index("_observation_key")

    # Align by the unique source key before comparing or deriving any flags.
    # Saved Parquet row order is authoritative and must remain unchanged.
    compare = current.set_index("_observation_key")
    aligned_partition_rows = partition_rows.reindex(compare.index)
    if aligned_partition_rows.index.has_duplicates:
        raise RuntimeError(f"{partition_name}: duplicate reconstructed observation keys")
    if aligned_partition_rows[["UPC", "STORE_NUM", "time_period_index"]].isna().any().any():
        raise RuntimeError(f"{partition_name}: key alignment introduced missing source rows")
    for key in ("UPC", "STORE_NUM", "time_period_index", "current_log_price"):
        if key not in compare or key not in aligned_partition_rows:
            raise RuntimeError(f"{partition_name}: missing alignment column {key}")
    for key in ("UPC", "STORE_NUM"):
        saved_values = null_safe_labels(compare[key]).astype(str).to_numpy()
        source_values = null_safe_labels(aligned_partition_rows[key]).astype(str).to_numpy()
        if not np.array_equal(saved_values, source_values):
            raise RuntimeError(f"{partition_name}: saved/source {key} identities differ")
    if not np.array_equal(
        pd.to_numeric(compare["time_period_index"], errors="raise").to_numpy(dtype=np.int64),
        pd.to_numeric(aligned_partition_rows["time_period_index"], errors="raise").to_numpy(dtype=np.int64),
    ):
        raise RuntimeError(f"{partition_name}: saved/source time-period identities differ")
    if not np.allclose(
        pd.to_numeric(compare["current_log_price"], errors="raise").to_numpy(dtype=float),
        pd.to_numeric(aligned_partition_rows["current_log_price"], errors="raise").to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-10,
    ):
        raise RuntimeError(f"{partition_name}: saved and reconstructed current log prices differ")

    training_rows = rows.loc[train_mask].copy()
    training_rows["UPC"] = training_rows[product_col].astype("string").str.strip()
    training_rows["STORE_NUM"] = training_rows[store_col].astype("string").str.strip()
    training_rows[price_col] = pd.to_numeric(training_rows[price_col], errors="raise")

    evaluation_rows = partition_rows.reset_index(drop=False).copy()
    evaluation_rows[price_col] = np.exp(
        pd.to_numeric(evaluation_rows["current_log_price"], errors="raise").to_numpy(dtype=float)
    )
    mapped = map_local_support_to_observations(
        training_rows,
        evaluation_rows,
        price_column=price_col,
        group_columns=["UPC", "STORE_NUM"],
    )

    joint_training = add_joint_support_key(
        training_rows, "UPC", "STORE_NUM", key_column="UPC_STORE_KEY"
    )
    joint_evaluation = add_joint_support_key(
        evaluation_rows, "UPC", "STORE_NUM", key_column="UPC_STORE_KEY"
    )
    joint_mapped = map_local_support_to_observations(
        joint_training,
        joint_evaluation,
        price_column=price_col,
        group_columns=["UPC_STORE_KEY"],
    )

    support_columns = [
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
    repaired = current.copy()
    if "_observation_key" not in mapped:
        raise RuntimeError(f"{partition_name}: support mapping lost the observation key")
    if "_observation_key" not in joint_mapped:
        raise RuntimeError(f"{partition_name}: joint support mapping lost the observation key")
    source_mapped = repaired[["_observation_key"]].merge(
        mapped[[
            "_observation_key",
            "UPC__current_price_in_support",
            "UPC__1pct_supported",
            "UPC__5pct_supported",
            "STORE_NUM__current_price_in_support",
            "STORE_NUM__1pct_supported",
            "STORE_NUM__5pct_supported",
        ]],
        on="_observation_key",
        how="left",
        validate="one_to_one",
    )
    source_flag_columns = [
        "UPC__current_price_in_support",
        "UPC__1pct_supported",
        "UPC__5pct_supported",
        "STORE_NUM__current_price_in_support",
        "STORE_NUM__1pct_supported",
        "STORE_NUM__5pct_supported",
    ]
    if source_mapped["_observation_key"].tolist() != repaired["_observation_key"].tolist():
        raise RuntimeError(f"{partition_name}: UPC/store support join changed saved row order")
    for column in source_flag_columns:
        if source_mapped[column].isna().any():
            raise RuntimeError(
                f"{partition_name}: support join left unmatched values in {column}"
            )
        if not source_mapped[column].map(
            lambda value: isinstance(value, (bool, np.bool_))
        ).all():
            raise RuntimeError(
                f"{partition_name}: support result is not Boolean in {column}"
            )
        repaired[column] = source_mapped[column].to_numpy(dtype=bool)

    joint_source = repaired[["_observation_key"]].merge(
        joint_mapped[[
            "_observation_key",
            "UPC_STORE_KEY__current_price_in_support",
            "UPC_STORE_KEY__1pct_supported",
            "UPC_STORE_KEY__5pct_supported",
        ]],
        on="_observation_key",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    joint_flag_columns = [
        "UPC_STORE_KEY__current_price_in_support",
        "UPC_STORE_KEY__1pct_supported",
        "UPC_STORE_KEY__5pct_supported",
    ]
    if joint_source["_observation_key"].tolist() != repaired["_observation_key"].tolist():
        raise RuntimeError(f"{partition_name}: joint support join changed saved row order")
    for column in joint_flag_columns:
        if joint_source[column].isna().any():
            raise RuntimeError(
                f"{partition_name}: joint support join left unmatched values in {column}"
            )
        if not joint_source[column].map(
            lambda value: isinstance(value, (bool, np.bool_))
        ).all():
            raise RuntimeError(
                f"{partition_name}: joint support result is not Boolean in {column}"
            )
        repaired[column] = joint_source[column].to_numpy(dtype=bool)
    for column in support_columns:
        if repaired[column].isna().any():
            raise RuntimeError(f"{partition_name}: null support flag in {column}")
        if not repaired[column].map(lambda value: isinstance(value, (bool, np.bool_))).all():
            raise RuntimeError(f"{partition_name}: non-Boolean support flag in {column}")
    repaired = repaired.drop(columns=["_time_key", "_upc_key", "_store_key", "_observation_key"])
    return repaired

validation_original_columns = validation_effects.copy()
holdout_original_columns = holdout_effects.copy()
validation_effects = add_support_columns(validation_effects, "validation", validation_mask)
holdout_effects = add_support_columns(holdout_effects, "holdout", holdout_mask)

print("Validation support columns restored:", len(validation_effects))
print("Holdout support columns restored:", len(holdout_effects))
"""
    ))
    notebook.cells.append(nbf.v4.new_markdown_cell(
        "## 7. Preserve existing numerical effects and atomically write repaired artifacts"
    ))
    notebook.cells.append(nbf.v4.new_code_cell(
        """preserved_numeric = [
    "effect_1pct", "effect_5pct",
    "elasticity_1pct", "elasticity_5pct",
    "finite_demand_response_1pct", "finite_demand_response_5pct",
]

for name, original, repaired in (
    ("validation", validation_original_columns, validation_effects),
    ("holdout", holdout_original_columns, holdout_effects),
):
    for column in preserved_numeric:
        if not np.allclose(
            pd.to_numeric(original[column], errors="raise").to_numpy(dtype=float),
            pd.to_numeric(repaired[column], errors="raise").to_numpy(dtype=float),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        ):
            raise RuntimeError(f"{name}: existing numerical column changed: {column}")

lineage["aggregate_ate_inference"] = ate_results
lineage["aggregate_ate_repair"] = {
    "performed_in": "Google Colab",
    "model_loaded_only": str(MODEL_PATH.name),
    "encoder_loaded_only": str(ENCODER_PATH.name),
    "fitting_performed": False,
}

import os
def atomic_write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".phase6_6.tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    with temporary.open("r", encoding="utf-8") as handle:
        json.loads(handle.read())
    os.replace(temporary, path)

atomic_write_json(OUTPUT_DIR / "causal_training_lineage.json", lineage)
for name, frame in (
    ("validation_effects.parquet", validation_effects),
    ("holdout_effects.parquet", holdout_effects),
):
    temporary = OUTPUT_DIR / f"{name}.phase6_6.tmp"
    frame.to_parquet(temporary, index=False)
    pd.read_parquet(temporary)
    os.replace(temporary, OUTPUT_DIR / name)

print("Repaired lineage and both Parquet files atomically.")
"""
    ))
    notebook.cells.append(nbf.v4.new_markdown_cell(
        "## 8. Validate repaired artifacts before rebuilding manifests"
    ))
    notebook.cells.append(nbf.v4.new_code_cell(
        """reopened_lineage = json.loads((OUTPUT_DIR / "causal_training_lineage.json").read_text(encoding="utf-8"))
if reopened_lineage.get("aggregate_ate_inference") != ate_results:
    raise RuntimeError("Reopened lineage JSON differs from computed ATE records.")
for partition in ("validation", "holdout"):
    for contrast in ("1pct", "5pct"):
        result = reopened_lineage["aggregate_ate_inference"][partition][contrast]
        if result["status"] not in {"AVAILABLE", "NOT_AVAILABLE"}:
            raise RuntimeError("Invalid aggregate ATE status.")
        if result["status"] == "AVAILABLE":
            bounds = result["ate_effect_interval"]
            elastic = result["ate_elasticity_interval"]
            if len(bounds) != 2 or len(elastic) != 2:
                raise RuntimeError("Aggregate interval must contain two endpoints.")
            if not np.isfinite(np.asarray(bounds, dtype=float)).all() or bounds[0] > bounds[1]:
                raise RuntimeError("Invalid aggregate effect interval.")
            if not np.isfinite(np.asarray(elastic, dtype=float)).all() or elastic[0] > elastic[1]:
                raise RuntimeError("Invalid aggregate elasticity interval.")
        else:
            if result["ate_effect_interval"] is not None or result["ate_elasticity_interval"] is not None:
                raise RuntimeError("NOT_AVAILABLE interval must be null.")

for name, expected in (
    ("validation_effects.parquet", 80_507),
    ("holdout_effects.parquet", 79_556),
):
    frame = pd.read_parquet(OUTPUT_DIR / name)
    if len(frame) != expected:
        raise RuntimeError(f"{name}: expected {expected} rows, got {len(frame)}")
    for prefix in ("UPC", "STORE_NUM", "UPC_STORE_KEY"):
        suffixes = ("current_price_in_support", "1pct_supported", "5pct_supported")
        for suffix in suffixes:
            column = f"{prefix}__{suffix}"
            if frame[column].isna().any():
                raise RuntimeError(f"{name}: null support flag {column}")
            if not frame[column].map(lambda value: isinstance(value, (bool, np.bool_))).all():
                raise RuntimeError(f"{name}: non-Boolean support flag {column}")
print("Repaired artifacts reopened and validated.")
"""
    ))
    if not VERIFIER_PATH.is_file():
        raise FileNotFoundError(f"Verifier source missing: {VERIFIER_PATH}")
    verifier_source = VERIFIER_PATH.read_text(encoding="utf-8")
    main_guard = '\n\nif __name__ == "__main__":\n'
    if main_guard not in verifier_source:
        raise ValueError("Verifier main guard not found.")
    notebook.cells.append(nbf.v4.new_markdown_cell(
        "## 9. Embed and verify the corrected verifier"
    ))
    notebook.cells.append(nbf.v4.new_code_cell(
        verifier_source.rsplit(main_guard, 1)[0]
    ))
    notebook.cells.append(nbf.v4.new_markdown_cell(
        "## 10. Rebuild the two internal manifests from recomputed payload verification"
    ))
    notebook.cells.append(nbf.v4.new_code_cell(
        """payload_names = sorted(EXPECTED_ARTIFACTS - {
    "audited_output_manifest.json",
    "audited_output_manifest.csv",
})
if len(payload_names) != 23 or len(set(payload_names)) != 23:
    raise RuntimeError("Expected payload contract does not contain 23 unique names.")

entries = []
failures = []
for name in payload_names:
    path = OUTPUT_DIR / name
    result = verify_file(path)
    entries.append({
        "file_name": name,
        "size_bytes": path.stat().st_size if path.is_file() else None,
        "sha256": file_sha256(path) if path.is_file() else None,
        "file_type": path.suffix.lower().lstrip(".") or "unknown",
        "verification_result": result["verification_result"],
        "row_count": result.get("row_count"),
    })
    if result["verification_result"] != "PASS":
        failures.append(f"{name}: {result.get('error')}")

if failures:
    raise RuntimeError("Cannot create manifests; payload failures:\\n" + "\\n".join(failures))

import pandas as pd
internal_json = OUTPUT_DIR / "audited_output_manifest.json"
internal_csv = OUTPUT_DIR / "audited_output_manifest.csv"
json_tmp = internal_json.with_suffix(".json.phase6_6.tmp")
csv_tmp = internal_csv.with_suffix(".csv.phase6_6.tmp")
json_tmp.write_text(json.dumps(entries, indent=2), encoding="utf-8")
json_reopened = json.loads(json_tmp.read_text(encoding="utf-8"))
if json_reopened != entries:
    raise RuntimeError("Temporary JSON manifest did not reopen exactly.")
pd.DataFrame(entries).to_csv(csv_tmp, index=False)
csv_frame = pd.read_csv(csv_tmp)
if len(csv_frame) != 23:
    raise RuntimeError("Temporary CSV manifest must contain 23 rows.")
for entry in entries:
    row = csv_frame.loc[csv_frame["file_name"] == entry["file_name"]]
    if len(row) != 1:
        raise RuntimeError(f"CSV/JSON mismatch for {entry['file_name']}")
    for column in ("size_bytes", "sha256", "file_type", "verification_result", "row_count"):
            csv_value = row.iloc[0][column]
            json_value = entry[column]
            if pd.isna(csv_value):
                csv_value = None
            elif column in {"size_bytes", "row_count"}:
                csv_value = int(csv_value)
            elif column != "sha256":
                csv_value = str(csv_value)
            if column in {"size_bytes", "row_count"} and json_value is not None:
                json_value = int(json_value)
            elif column not in {"size_bytes", "row_count"} and json_value is not None:
                json_value = str(json_value)
            if csv_value != json_value:
                raise RuntimeError(f"CSV/JSON mismatch for {entry['file_name']}:{column}")
import os
os.replace(json_tmp, internal_json)
os.replace(csv_tmp, internal_csv)
print("Rebuilt and reopened internal JSON/CSV manifests:", len(entries), "payload entries")
"""
    ))
    notebook.cells.append(nbf.v4.new_markdown_cell(
        "## 11. Final 25-file read-back and external manifest"
    ))
    notebook.cells.append(nbf.v4.new_code_cell(
        """import sys
sys.argv = [
    "verify_causal_validation_outputs.py",
    str(OUTPUT_DIR),
    "--manifest-prefix",
    str(REPORT_DIR / "audited_v2_verified_phase6_6_final"),
]
main()
"""
    ))
    notebook.cells.append(nbf.v4.new_markdown_cell(
        "The final cell uses the actual 25-file contract and writes only a new external "
        "verification manifest prefix outside the audited-v2 directory."
    ))
    return notebook


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Phase 6.6 recovery notebook.")
    parser.add_argument("--output", type=Path, default=NOTEBOOK_PATH)
    args = parser.parse_args()
    notebook = build_notebook()
    nbf.validate(notebook)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, args.output)
    print(f"Created {args.output} ({len(notebook.cells)} cells)")


if __name__ == "__main__":
    main()
