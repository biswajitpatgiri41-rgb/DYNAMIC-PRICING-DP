from __future__ import annotations

import hashlib
import math
from pathlib import Path
import warnings
from typing import Any

DML_ARTIFACT = "artifacts/causal_model/linear_dml.joblib"
ENCODER_ARTIFACT = "artifacts/causal_model/dml_effect_modifier_encoder.joblib"
FEATURE_METADATA_ARTIFACT = "artifacts/evaluation/feature_column_metadata.joblib"
EXPECTED_MODIFIERS = ["CATEGORY", "SEG_VALUE_NAME"]
INVALID_INFERENCE_WARNING_PARTS = (
    "under-determined", "underdetermined", "inference will be invalid",
    "covariance is singular", "covariance matrix is singular",
)


class DMLInferenceError(RuntimeError):
    """Raised when the frozen DML artifact cannot safely estimate a contrast."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DMLInferenceService:
    """Read-only conditional-effect inference from the frozen LinearDML pair."""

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
        self.encoder: Any | None = None
        self.modifier_categories: dict[str, set[str]] = {}
        self.sha256: str | None = None
        self.artifact_hashes: dict[str, str] = {}
        self.trusted_hash_verified = False
        self.status = "BLOCKED"
        self.reason = "DML inference is disabled."
        if enabled:
            self._load()

    @property
    def ready(self) -> bool:
        return self.model is not None and self.encoder is not None and self.status == "READY"

    @staticmethod
    def _is_invalid_warning(message: str) -> bool:
        lowered = message.lower()
        return any(part in lowered for part in INVALID_INFERENCE_WARNING_PARTS)

    def _load(self) -> None:
        if self.artifact_root is None or not self.artifact_root.is_dir():
            self.reason = "Private artifact root is not configured or unavailable."
            return
        paths = {
            "linear_dml.joblib": self.artifact_root / DML_ARTIFACT,
            "dml_effect_modifier_encoder.joblib": self.artifact_root / ENCODER_ARTIFACT,
            "feature_column_metadata.joblib": self.artifact_root / FEATURE_METADATA_ARTIFACT,
        }
        for path in paths.values():
            if not path.is_file():
                self.reason = f"Required DML-serving artifact is missing: {path.name}."
                return

        hashes = {name: _sha256(path) for name, path in paths.items()}
        if self.require_trusted_hash:
            missing = [name for name in paths if not self.trusted_sha256.get(name)]
            if missing:
                self.reason = "Independent trusted SHA-256 values are missing for: " + ", ".join(missing)
                return
        mismatches = [
            name for name, digest in hashes.items()
            if self.trusted_sha256.get(name) and digest.lower() != self.trusted_sha256[name].lower()
        ]
        if mismatches:
            self.reason = "Artifact SHA-256 does not match trusted references: " + ", ".join(mismatches)
            return

        try:
            # Load the scientific stack only when private model artifacts are
            # explicitly enabled. A demo API does not need these dependencies.
            import joblib
            import numpy as np
            import pandas as pd

            model = joblib.load(paths["linear_dml.joblib"])
            encoder = joblib.load(paths["dml_effect_modifier_encoder.joblib"])
            metadata = joblib.load(paths["feature_column_metadata.joblib"])
        except Exception as exc:
            self.reason = f"DML artifact deserialization failed ({type(exc).__name__})."
            return

        if not isinstance(metadata, dict) or metadata.get("dml_effect_modifier_fields") != EXPECTED_MODIFIERS:
            self.reason = "Saved DML modifier metadata does not match the serving contract."
            return
        fitted_modifiers = getattr(encoder, "feature_names_in_", None)
        if fitted_modifiers is None or list(fitted_modifiers) != EXPECTED_MODIFIERS:
            self.reason = "DML encoder feature order does not match saved modifier metadata."
            return
        if not callable(getattr(encoder, "transform", None)):
            self.reason = "DML modifier encoder does not provide transform()."
            return
        if not callable(getattr(model, "effect", None)) or not callable(getattr(model, "effect_interval", None)):
            self.reason = "DML estimator does not provide effect() and effect_interval()."
            return

        categories: dict[str, set[str]] = {}
        for _, transformer, columns in getattr(encoder, "transformers_", []):
            transformer_categories = getattr(transformer, "categories_", None)
            if transformer_categories is None:
                continue
            for index, column in enumerate(columns):
                if index < len(transformer_categories):
                    categories[column] = {str(value) for value in transformer_categories[index]}
        if set(categories) != set(EXPECTED_MODIFIERS) or any(not values for values in categories.values()):
            self.reason = "Fitted DML encoder categories could not be verified."
            return

        # Probe the loaded DML/encoder pair without refitting: exact training
        # categories, identity treatment contrast, finite ordered interval.
        probe = pd.DataFrame([{column: sorted(categories[column])[0] for column in EXPECTED_MODIFIERS}])
        try:
            encoded = encoder.transform(probe)
            if hasattr(encoded, "toarray"):
                encoded = encoded.toarray()
            encoded = np.asarray(encoded, dtype=float)
            if encoded.ndim != 2 or encoded.shape[0] != 1 or not np.isfinite(encoded).all():
                raise ValueError("Encoder probe returned invalid values.")
            treatment = np.asarray([0.0], dtype=float)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                effect = np.asarray(model.effect(X=encoded, T0=treatment, T1=treatment), dtype=float).reshape(-1)
                lower, upper = model.effect_interval(X=encoded, T0=treatment, T1=treatment, alpha=0.05)
            bounds = np.asarray([lower, upper], dtype=float).reshape(2, -1)
            messages = [str(item.message) for item in caught]
            if any(self._is_invalid_warning(message) for message in messages):
                raise ValueError("DML identity probe emitted an invalid-inference warning.")
            if effect.size != 1 or not np.isfinite(effect).all() or not np.isclose(effect[0], 0.0, rtol=0, atol=1e-10):
                raise ValueError("DML identity probe did not return zero effect.")
            if bounds.shape != (2, 1) or not np.isfinite(bounds).all() or bounds[0, 0] > bounds[1, 0]:
                raise ValueError("DML identity probe returned an invalid interval.")
        except Exception as exc:
            self.reason = f"DML load/identity probe failed ({type(exc).__name__})."
            return

        self.model = model
        self.encoder = encoder
        self.modifier_categories = categories
        self.sha256 = hashes["linear_dml.joblib"]
        self.artifact_hashes = hashes
        self.trusted_hash_verified = all(
            self.trusted_sha256.get(name) == digest for name, digest in hashes.items()
        )
        self.status = "READY" if (self.trusted_hash_verified or not self.require_trusted_hash) else "BLOCKED"
        self.reason = "DML pair loaded; modifier schema and identity interval validated." if self.status == "READY" else "DML loaded but trusted artifact provenance is incomplete."
        if self.status != "READY":
            self.model = None
            self.encoder = None

    def estimate(self, *, category: str, segment: str, current_price: float, target_price: float) -> dict[str, float | None]:
        import numpy as np
        import pandas as pd

        if not self.ready or self.model is None or self.encoder is None:
            raise DMLInferenceError(self.reason)
        values = {"CATEGORY": str(category).strip(), "SEG_VALUE_NAME": str(segment).strip()}
        if any(not value for value in values.values()):
            raise DMLInferenceError("Category and store segment must not be empty.")
        unsupported = [name for name, value in values.items() if value not in self.modifier_categories.get(name, set())]
        if unsupported:
            raise DMLInferenceError("Unseen modifier categories are not accepted: " + ", ".join(unsupported))
        if not all(math.isfinite(value) and value > 0 for value in (current_price, target_price)):
            raise DMLInferenceError("Current and target prices must be finite and positive.")
        modifiers = pd.DataFrame([values], columns=EXPECTED_MODIFIERS)
        encoded = self.encoder.transform(modifiers)
        if hasattr(encoded, "toarray"):
            encoded = encoded.toarray()
        encoded = np.asarray(encoded, dtype=float)
        if encoded.ndim != 2 or encoded.shape[0] != 1 or not np.isfinite(encoded).all():
            raise DMLInferenceError("DML encoder returned invalid modifier values.")

        treatment_start = np.asarray([math.log(current_price)], dtype=float)
        treatment_end = np.asarray([math.log(target_price)], dtype=float)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                effect = np.asarray(self.model.effect(X=encoded, T0=treatment_start, T1=treatment_end), dtype=float).reshape(-1)
                lower, upper = self.model.effect_interval(X=encoded, T0=treatment_start, T1=treatment_end, alpha=0.05)
            bounds = np.asarray([lower, upper], dtype=float).reshape(2, -1)
        except Exception as exc:
            raise DMLInferenceError(f"DML effect estimation failed ({type(exc).__name__}).") from exc
        messages = [str(item.message) for item in caught]
        if any(self._is_invalid_warning(message) for message in messages):
            raise DMLInferenceError("DML returned an inference-invalid warning; no interval is published.")
        if effect.size != 1 or not np.isfinite(effect).all():
            raise DMLInferenceError("DML returned an invalid conditional effect.")
        if bounds.shape != (2, 1) or not np.isfinite(bounds).all() or bounds[0, 0] > bounds[1, 0]:
            raise DMLInferenceError("DML returned an invalid conditional effect interval.")
        log_price_change = float(treatment_end[0] - treatment_start[0])
        finite_shock_elasticity = (
            float(effect[0] / log_price_change)
            if not math.isclose(log_price_change, 0.0, rel_tol=0.0, abs_tol=1e-12)
            else None
        )
        return {
            "log_demand_effect": float(effect[0]),
            "effect_interval_lower": float(bounds[0, 0]),
            "effect_interval_upper": float(bounds[1, 0]),
            "log_price_change": log_price_change,
            "finite_shock_elasticity": finite_shock_elasticity,
        }