import hashlib
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from services.api.app.services.dml_inference import (
    DML_ARTIFACT,
    ENCODER_ARTIFACT,
    EXPECTED_MODIFIERS,
    FEATURE_METADATA_ARTIFACT,
    DMLInferenceError,
    DMLInferenceService,
)


class FakeOneHot:
    categories_ = [
        np.asarray(["BAG SNACKS", "COLD CEREAL"], dtype=object),
        np.asarray(["MAINSTREAM", "VALUE", "__UNKNOWN__"], dtype=object),
    ]


class FakeEncoder:
    feature_names_in_ = np.asarray(EXPECTED_MODIFIERS, dtype=object)
    transformers_ = [("modifier", FakeOneHot(), EXPECTED_MODIFIERS)]

    def transform(self, frame):
        category = str(frame.iloc[0]["CATEGORY"])
        segment = str(frame.iloc[0]["SEG_VALUE_NAME"])
        return np.asarray([[float(category == "BAG SNACKS"), float(category == "COLD CEREAL"),
                            float(segment == "MAINSTREAM"), float(segment == "VALUE"),
                            float(segment == "__UNKNOWN__"), 1.0]])


class FakeDML:
    def effect(self, *, X, T0, T1):
        return np.asarray([0.8 * float(T1[0] - T0[0])])

    def effect_interval(self, *, X, T0, T1, alpha=0.05):
        effect = 0.8 * float(T1[0] - T0[0])
        return np.asarray([effect - 0.01]), np.asarray([effect + 0.01])


def _write_artifacts(root: Path):
    paths = {
        "linear_dml.joblib": root / DML_ARTIFACT,
        "dml_effect_modifier_encoder.joblib": root / ENCODER_ARTIFACT,
        "feature_column_metadata.joblib": root / FEATURE_METADATA_ARTIFACT,
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(FakeDML(), paths["linear_dml.joblib"])
    joblib.dump(FakeEncoder(), paths["dml_effect_modifier_encoder.joblib"])
    joblib.dump({"dml_effect_modifier_fields": EXPECTED_MODIFIERS}, paths["feature_column_metadata.joblib"])
    return paths


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DMLInferenceTests(unittest.TestCase):
    def test_dev_loader_runs_identity_probe_and_estimates_conditional_effect(self):
        with tempfile.TemporaryDirectory() as directory:
            _write_artifacts(Path(directory))
            service = DMLInferenceService(Path(directory), require_trusted_hash=False)
            self.assertTrue(service.ready)
            self.assertFalse(service.trusted_hash_verified)
            result = service.estimate(
                category="BAG SNACKS", segment="VALUE", current_price=2.0, target_price=2.2
            )
            self.assertAlmostEqual(result["log_demand_effect"], 0.8 * np.log(1.1), places=10)
            self.assertEqual(result["effect_interval_lower"] < result["log_demand_effect"], True)
            self.assertEqual(result["effect_interval_upper"] > result["log_demand_effect"], True)
            self.assertAlmostEqual(result["finite_shock_elasticity"], 0.8, places=10)

    def test_identity_contrast_returns_zero_effect_and_no_finite_shock_ratio(self):
        with tempfile.TemporaryDirectory() as directory:
            _write_artifacts(Path(directory))
            service = DMLInferenceService(Path(directory), require_trusted_hash=False)
            result = service.estimate(
                category="COLD CEREAL", segment="MAINSTREAM", current_price=2.0, target_price=2.0
            )
            self.assertEqual(result["log_demand_effect"], 0.0)
            self.assertIsNone(result["finite_shock_elasticity"])

    def test_unseen_modifier_category_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            _write_artifacts(Path(directory))
            service = DMLInferenceService(Path(directory), require_trusted_hash=False)
            with self.assertRaisesRegex(DMLInferenceError, "Unseen modifier"):
                service.estimate(
                    category="UNSEEN CATEGORY", segment="VALUE", current_price=2.0, target_price=2.2
                )

    def test_production_requires_all_independent_hashes_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            _write_artifacts(Path(directory))
            service = DMLInferenceService(Path(directory), require_trusted_hash=True)
            self.assertFalse(service.ready)
            self.assertIsNone(service.model)
            self.assertIn("Independent trusted SHA-256", service.reason)

    def test_production_accepts_only_exact_trusted_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = _write_artifacts(Path(directory))
            hashes = {name: _sha(path) for name, path in paths.items()}
            service = DMLInferenceService(Path(directory), hashes, require_trusted_hash=True)
            self.assertTrue(service.ready)
            self.assertTrue(service.trusted_hash_verified)

    def test_hash_mismatch_blocks_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = _write_artifacts(Path(directory))
            hashes = {name: _sha(path) for name, path in paths.items()}
            hashes["linear_dml.joblib"] = "0" * 64
            service = DMLInferenceService(Path(directory), hashes, require_trusted_hash=True)
            self.assertFalse(service.ready)
            self.assertIsNone(service.model)
            self.assertIn("does not match trusted references", service.reason)


if __name__ == "__main__":
    unittest.main()