from __future__ import annotations

from datetime import date
import hashlib
import math
from pathlib import Path
from typing import Any

DEMAND_ARTIFACT = "artifacts/demand_model/lightgbm_demand.joblib"
FEATURE_METADATA_ARTIFACT = "artifacts/evaluation/feature_column_metadata.joblib"
PREPROCESSING_ARTIFACT = "metadata/preprocessing_configuration.joblib"
EXPECTED_FEATURES = [
    "PRICE", "BASE_PRICE", "FEATURE", "DISPLAY", "TPR_ONLY", "UPC",
    "STORE_NUM", "CATEGORY", "SEG_VALUE_NAME", "week_number", "month",
    "year", "lag_unit_sales", "lag_shelf_price",
]


class DemandInferenceError(RuntimeError):
    """Raised when the frozen demand artifact cannot safely serve a prediction."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DemandInferenceService:
    """Read-only loader and predictor for the frozen log1p LightGBM pipeline."""

    def __init__(
        self,
        artifact_root: Path | None,
        trusted_sha256: dict[str, str] | None = None,
        *,
        require_trusted_hash: bool,
        enabled: bool = True,
    ) -> None:
        self.artifact_root = artifact_root
        self.trusted_sha256 = trusted_sha256 or {}
        self.require_trusted_hash = require_trusted_hash
        self.model: Any | None = None
        self.feature_metadata: dict[str, Any] | None = None
        self.preprocessing: dict[str, Any] | None = None
        self.categorical_values: dict[str, set[str]] = {}
        self.sha256: str | None = None
        self.artifact_hashes: dict[str, str] = {}
        self.trusted_hash_verified = False
        self.status = "BLOCKED"
        self.reason = "Model serving is disabled."
        if enabled:
            self._load()

    @property
    def ready(self) -> bool:
        return self.model is not None and self.status == "READY"

    def _load(self) -> None:
        if self.artifact_root is None or not self.artifact_root.is_dir():
            self.reason = "Private artifact root is not configured or unavailable."
            return
        model_path = self.artifact_root / DEMAND_ARTIFACT
        metadata_path = self.artifact_root / FEATURE_METADATA_ARTIFACT
        preprocessing_path = self.artifact_root / PREPROCESSING_ARTIFACT
        for path in (model_path, metadata_path, preprocessing_path):
            if not path.is_file():
                self.reason = f"Required demand-serving artifact is missing: {path.name}."
                return

        artifact_paths = {
            "lightgbm_demand.joblib": model_path,
            "feature_column_metadata.joblib": metadata_path,
            "preprocessing_configuration.joblib": preprocessing_path,
        }
        hashes = {name: _sha256(path) for name, path in artifact_paths.items()}
        if self.require_trusted_hash:
            missing_trust = [name for name in artifact_paths if not self.trusted_sha256.get(name)]
            if missing_trust:
                self.reason = "Independent trusted SHA-256 values are missing for: " + ", ".join(missing_trust)
                return
        mismatches = [
            name for name, digest in hashes.items()
            if self.trusted_sha256.get(name) and digest.lower() != self.trusted_sha256[name].lower()
        ]
        if mismatches:
            self.reason = "Artifact SHA-256 does not match trusted references: " + ", ".join(mismatches)
            return

        try:
            # Load the heavy model stack only when a private artifact root is
            # explicitly enabled. Demo deployments do not need these wheels.
            import joblib

            model = joblib.load(model_path)
            feature_metadata = joblib.load(metadata_path)
            preprocessing = joblib.load(preprocessing_path)
        except Exception as exc:
            self.reason = f"Demand artifact deserialization failed ({type(exc).__name__})."
            return

        if not isinstance(feature_metadata, dict) or not isinstance(preprocessing, dict):
            self.reason = "Demand feature metadata or preprocessing configuration is invalid."
            return
        if feature_metadata.get("demand_features") != EXPECTED_FEATURES:
            self.reason = "Saved demand feature metadata does not match the serving contract."
            return
        fitted_features = getattr(model, "feature_names_in_", None)
        if fitted_features is None or list(fitted_features) != EXPECTED_FEATURES:
            self.reason = "Loaded demand pipeline feature names do not match saved metadata."
            return
        if not callable(getattr(model, "predict", None)):
            self.reason = "Loaded demand artifact does not provide predict()."
            return
        required_mapping = {
            "product_id", "store_id", "time_period", "unit_sales", "shelf_price",
            "base_price", "promotion_indicator", "product_category", "store_category",
        }
        if not required_mapping.issubset(preprocessing):
            self.reason = "Saved preprocessing configuration is incomplete."
            return

        preprocessor = getattr(model, "named_steps", {}).get("preprocessor")
        if preprocessor is None or not hasattr(preprocessor, "transformers_"):
            self.reason = "Demand pipeline fitted categorical preprocessing could not be inspected."
            return
        categorical_values: dict[str, set[str]] = {}
        for _, transformer, columns in preprocessor.transformers_:
            categories = getattr(transformer, "categories_", None)
            if categories is None:
                continue
            for index, column in enumerate(columns):
                if index < len(categories):
                    categorical_values[column] = {str(value) for value in categories[index]}
        required_categoricals = {"UPC", "STORE_NUM", "CATEGORY", "SEG_VALUE_NAME"}
        if set(categorical_values) != required_categoricals or any(not values for values in categorical_values.values()):
            self.reason = "Demand pipeline fitted category vocabulary is incomplete."
            return

        self.model = model
        self.feature_metadata = feature_metadata
        self.preprocessing = preprocessing
        self.categorical_values = categorical_values
        self.sha256 = hashes["lightgbm_demand.joblib"]
        self.artifact_hashes = hashes
        self.trusted_hash_verified = all(
            self.trusted_sha256.get(name) == digest
            for name, digest in hashes.items()
        )
        self.status = "READY" if (self.trusted_hash_verified or not self.require_trusted_hash) else "BLOCKED"
        self.reason = (
            "Demand pipeline loaded and feature contract verified."
            if self.status == "READY"
            else "Demand pipeline loaded, but independent artifact trust is not established."
        )
        if self.status != "READY":
            self.model = None

    @staticmethod
    def build_features(request: Any):
        import pandas as pd

        observed_week = request.observed_week
        if isinstance(observed_week, str):
            observed_week = date.fromisoformat(observed_week)
        if not isinstance(observed_week, date):
            raise ValueError("observed_week must be an ISO calendar date.")

        values = {
            "PRICE": float(request.current_price),
            "BASE_PRICE": float(request.base_price),
            "FEATURE": float(request.feature),
            "DISPLAY": float(request.display),
            "TPR_ONLY": float(request.tpr_only),
            "UPC": str(request.upc).strip(),
            "STORE_NUM": str(request.store_num).strip(),
            "CATEGORY": str(request.category).strip(),
            "SEG_VALUE_NAME": str(request.segment).strip(),
            "week_number": int(observed_week.isocalendar().week),
            "month": int(observed_week.month),
            "year": int(observed_week.year),
            "lag_unit_sales": float(request.lag_unit_sales),
            "lag_shelf_price": float(request.lag_shelf_price),
        }
        if any(not value for key, value in values.items() if key in {"UPC", "STORE_NUM", "CATEGORY", "SEG_VALUE_NAME"}):
            raise ValueError("UPC, store number, category and segment must not be empty.")
        numeric = [value for key, value in values.items() if key not in {"UPC", "STORE_NUM", "CATEGORY", "SEG_VALUE_NAME"}]
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ValueError("All numeric demand features must be finite.")
        return pd.DataFrame([values], columns=EXPECTED_FEATURES)

    def predict(self, request: Any) -> float:
        import numpy as np

        if not self.ready or self.model is None:
            raise DemandInferenceError(self.reason)
        features = self.build_features(request)
        if list(features.columns) != EXPECTED_FEATURES:
            raise DemandInferenceError("Prediction feature order does not match the frozen model.")
        unsupported = [
            column for column in ("UPC", "STORE_NUM", "CATEGORY", "SEG_VALUE_NAME")
            if str(features.iloc[0][column]) not in self.categorical_values.get(column, set())
        ]
        if unsupported:
            raise DemandInferenceError(
                "Input contains values not represented by the fitted training encoder: "
                + ", ".join(unsupported)
            )
        try:
            raw = np.asarray(self.model.predict(features), dtype=float).reshape(-1)
        except Exception as exc:
            raise DemandInferenceError(f"Demand model prediction failed ({type(exc).__name__}).") from exc
        if raw.size != 1 or not np.isfinite(raw).all():
            raise DemandInferenceError("Demand model returned an invalid log1p prediction.")
        with np.errstate(over="ignore", invalid="ignore"):
            units = float(np.maximum(np.expm1(raw[0]), 0.0))
        if not math.isfinite(units):
            raise DemandInferenceError("Inverse-transformed demand is not finite.")
        return units