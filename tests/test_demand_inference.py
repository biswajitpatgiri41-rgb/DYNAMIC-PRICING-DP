import hashlib
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np

from services.api.app.services.demand_inference import (
    DEMAND_ARTIFACT,
    EXPECTED_FEATURES,
    FEATURE_METADATA_ARTIFACT,
    PREPROCESSING_ARTIFACT,
    DemandInferenceService,
)


class FakeCategoryTransformer:
    categories_ = [
        np.asarray(["123", "124"], dtype=object),
        np.asarray(["45", "46"], dtype=object),
        np.asarray(["CEREAL", "FROZEN PIZZA"], dtype=object),
        np.asarray(["VALUE", "MAINSTREAM"], dtype=object),
    ]


class FakePreprocessor:
    transformers_ = [("categorical", FakeCategoryTransformer(), ["UPC", "STORE_NUM", "CATEGORY", "SEG_VALUE_NAME"])]


class FakeDemandPipeline:
    def __init__(self, features=None):
        self.feature_names_in_ = np.asarray(features or EXPECTED_FEATURES, dtype=object)
        self.named_steps = {"preprocessor": FakePreprocessor()}

    def predict(self, frame):
        if list(frame.columns) != EXPECTED_FEATURES:
            raise AssertionError("Feature order changed")
        return np.asarray([np.log1p(17.5)])


def _write_artifacts(root: Path, model=None):
    paths = {
        "lightgbm_demand.joblib": root / DEMAND_ARTIFACT,
        "feature_column_metadata.joblib": root / FEATURE_METADATA_ARTIFACT,
        "preprocessing_configuration.joblib": root / PREPROCESSING_ARTIFACT,
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model or FakeDemandPipeline(), paths["lightgbm_demand.joblib"])
    joblib.dump({"demand_features": EXPECTED_FEATURES}, paths["feature_column_metadata.joblib"])
    joblib.dump({
        "product_id": "UPC", "store_id": "STORE_NUM", "time_period": "WEEK_END_DATE",
        "unit_sales": "UNITS", "shelf_price": "PRICE", "base_price": "BASE_PRICE",
        "promotion_indicator": "FEATURE", "product_category": "CATEGORY",
        "store_category": "SEG_VALUE_NAME",
    }, paths["preprocessing_configuration.joblib"])
    return paths


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _request():
    return SimpleNamespace(
        upc="123", store_num="45", current_price=2.5, base_price=2.75,
        feature=1, display=0, tpr_only=0, category="CEREAL", segment="VALUE",
        observed_week=date(2026, 1, 10), lag_unit_sales=80, lag_shelf_price=2.4,
    )


class DemandInferenceTests(unittest.TestCase):
    def test_local_load_and_inverse_transform_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_artifacts(root)
            service = DemandInferenceService(root, require_trusted_hash=False)
            self.assertTrue(service.ready)
            self.assertFalse(service.trusted_hash_verified)
            self.assertAlmostEqual(service.predict(_request()), 17.5, places=8)

    def test_feature_builder_creates_exact_training_order_and_calendar_fields(self):
        features = DemandInferenceService.build_features(_request())
        self.assertEqual(list(features.columns), EXPECTED_FEATURES)
        self.assertEqual(features.loc[0, "week_number"], 2)
        self.assertEqual(features.loc[0, "month"], 1)
        self.assertEqual(features.loc[0, "year"], 2026)
        self.assertEqual(features.loc[0, "lag_shelf_price"], 2.4)

    def test_production_requires_trusted_hashes_for_every_pickle_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = _write_artifacts(root)
            (root / DEMAND_ARTIFACT).write_bytes(b"untrusted pickle bytes")
            service = DemandInferenceService(root, require_trusted_hash=True)
            self.assertFalse(service.ready)
            self.assertIsNone(service.model)
            self.assertIn("Independent trusted SHA-256", service.reason)

    def test_production_load_requires_all_matching_trusted_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = _write_artifacts(root)
            trusted = {name: _sha(path) for name, path in paths.items()}
            service = DemandInferenceService(root, trusted, require_trusted_hash=True)
            self.assertTrue(service.ready)
            self.assertTrue(service.trusted_hash_verified)
            self.assertAlmostEqual(service.predict(_request()), 17.5, places=8)

    def test_metadata_feature_mismatch_blocks_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = _write_artifacts(root)
            joblib.dump({"demand_features": EXPECTED_FEATURES[:-1]}, paths["feature_column_metadata.joblib"])
            service = DemandInferenceService(root, require_trusted_hash=False)
            self.assertFalse(service.ready)
            self.assertIn("feature metadata", service.reason)

    def test_unseen_fitted_identifier_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_artifacts(root)
            service = DemandInferenceService(root, require_trusted_hash=False)
            request = _request()
            request.upc = "999"
            with self.assertRaisesRegex(Exception, "not represented by the fitted training encoder"):
                service.predict(request)

    def test_trusted_hash_mismatch_blocks_before_deserialization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = _write_artifacts(root)
            trusted = {name: _sha(path) for name, path in paths.items()}
            trusted["lightgbm_demand.joblib"] = "0" * 64
            service = DemandInferenceService(
                root,
                trusted,
                require_trusted_hash=True,
            )
            self.assertFalse(service.ready)
            self.assertIsNone(service.model)
            self.assertIn("does not match trusted references", service.reason)


if __name__ == "__main__":
    unittest.main()