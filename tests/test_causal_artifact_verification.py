import ast
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from scripts.generate_readback_notebook import build_notebook
from scripts.generate_phase6_6_recovery_notebook import build_notebook as build_phase6_6_notebook
from scripts.verify_causal_validation_outputs import (
    _known_category_probe,
    _validate_csv_manifest,
    _validate_effect_frame,
    _validate_json,
    format_readback_summary,
    file_sha256,
    verify_file,
)


class CausalArtifactVerificationTests(unittest.TestCase):
    def test_phase6_6_generated_code_cells_are_all_syntax_valid(self):
        notebook = build_phase6_6_notebook()
        code_cells = [
            (index, cell.source)
            for index, cell in enumerate(notebook.cells)
            if cell.cell_type == "code"
        ]
        self.assertGreater(len(code_cells), 0)
        for index, source in code_cells:
            with self.subTest(cell_index=index):
                ast.parse(source)

    def test_phase6_6_recovery_notebook_is_colab_only_and_preserves_models(self):
        notebook = build_phase6_6_notebook()
        code = "\n".join(
            cell.source for cell in notebook.cells if cell.cell_type == "code"
        )

        self.assertEqual(notebook.metadata.kernelspec.name, "colab")
        self.assertTrue(notebook.metadata.retrains_models is False)
        self.assertTrue(notebook.metadata.fits_estimators is False)
        self.assertIn("repair_backups", code)
        self.assertIn("experimental_dml.ate(", code)
        self.assertIn("ate_interval(", code)
        self.assertIn("map_local_support_to_observations(", code)
        self.assertIn("phase6_6_final", code)
        self.assertNotIn(".fit(", code)

    def test_phase6_6_backup_uses_timestamped_directory_and_lists_missing_sources(self):
        notebook = build_phase6_6_notebook()
        code = "\n".join(
            cell.source for cell in notebook.cells if cell.cell_type == "code"
        )

        self.assertIn("repair_backups", code)
        self.assertIn("strftime", code)
        self.assertIn("exists=", code)
        self.assertIn("Missing required preservation sources:", code)
        self.assertIn("BACKUP_DIR.mkdir(parents=True, exist_ok=False)", code)
        self.assertIn("Actual Drive project root:", code)
        self.assertIn("MY_DRIVE.glob", code)
        self.assertIn("required_backup_names", code)
        self.assertIn("optional_backup_names", code)
        self.assertIn("audited_output_manifest.csv", code)
        self.assertIn("backup_manifest.json", code)

    def test_phase6_6_support_repair_preserves_saved_row_keys_and_values(self):
        notebook = build_phase6_6_notebook()
        code = "\n".join(
            cell.source for cell in notebook.cells if cell.cell_type == "code"
        )

        self.assertIn("_observation_key", code)
        self.assertIn("validate=\"one_to_one\"", code)
        self.assertIn("preserved_numeric", code)
        self.assertIn("equal_nan=True", code)
        self.assertIn("aligned_partition_rows = partition_rows.reindex(compare.index)", code)
        self.assertIn("support join left unmatched values", code)
        self.assertIn("repaired = current.copy()", code)
        self.assertNotIn("repaired = current.reset_index", code)

    def test_phase6_6_manifest_csv_null_row_count_matches_json(self):
        notebook = build_phase6_6_notebook()
        code = "\n".join(
            cell.source for cell in notebook.cells if cell.cell_type == "code"
        )

        self.assertIn("if pd.isna(csv_value):", code)
        self.assertIn("csv_value = None", code)
        self.assertIn("csv_value = int(csv_value)", code)

    def test_readback_notebook_runs_on_colab_and_gates_csv_creation(self):
        notebook = build_notebook()
        code = "\n".join(
            cell.source for cell in notebook.cells if cell.cell_type == "code"
        )

        self.assertEqual(notebook.metadata.kernelspec.name, "colab")
        self.assertIn("Current payload validation", code)
        self.assertIn("if repair_errors:", code)
        self.assertIn("internal_csv_path.exists()", code)
        self.assertIn("audited_v2_verified_phase6_5_repair", code)
        self.assertNotIn(
            'str(OUTPUT_DIR.parent / "audited_v2_verified_manifest")',
            code,
        )
        self.assertFalse(notebook.metadata.retrains_models)

    def test_json_and_csv_readback_verification(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            json_path = directory / "sample.json"
            csv_path = directory / "sample.csv"
            json_path.write_text(json.dumps({"value": 1}), encoding="utf-8")
            pd.DataFrame({"value": [1, 2]}).to_csv(csv_path, index=False)

            json_result = verify_file(json_path)
            csv_result = verify_file(csv_path)

            self.assertEqual(json_result["verification_result"], "PASS")
            self.assertEqual(csv_result["verification_result"], "PASS")
            self.assertEqual(csv_result["row_count"], 2)

    def test_missing_file_is_reported_not_silently_passed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "missing.json"
            result = verify_file(missing)

            self.assertEqual(result["verification_result"], "FAIL")
            self.assertEqual(result["size_bytes"], 0)

    def test_internal_json_manifest_requires_matching_unique_payloads(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            payload_path = directory / "payload.json"
            payload_path.write_text('{"value": 1}', encoding="utf-8")
            entry = {
                "file_name": payload_path.name,
                "size_bytes": payload_path.stat().st_size,
                "sha256": file_sha256(payload_path),
                "file_type": "json",
                "verification_result": "PASS",
                "row_count": None,
            }
            manifest_path = directory / "audited_output_manifest.json"
            expected_artifacts = {
                "payload.json", "audited_output_manifest.json", "audited_output_manifest.csv",
            }
            with patch(
                "scripts.verify_causal_validation_outputs.EXPECTED_ARTIFACTS",
                expected_artifacts,
            ):
                _validate_json(manifest_path, [entry])
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    _validate_json(manifest_path, [entry, entry])

                entry["sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    _validate_json(manifest_path, [entry])

    def test_internal_csv_manifest_must_match_json_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            payload_path = directory / "payload.json"
            payload_path.write_text('{"value": 1}', encoding="utf-8")
            entry = {
                "file_name": payload_path.name,
                "size_bytes": payload_path.stat().st_size,
                "sha256": file_sha256(payload_path),
                "file_type": "json",
                "verification_result": "PASS",
                "row_count": None,
            }
            (directory / "audited_output_manifest.json").write_text(
                json.dumps([entry]), encoding="utf-8"
            )
            frame = pd.DataFrame([entry])
            csv_path = directory / "audited_output_manifest.csv"
            expected_artifacts = {
                "payload.json", "audited_output_manifest.json", "audited_output_manifest.csv",
            }
            with patch(
                "scripts.verify_causal_validation_outputs.EXPECTED_ARTIFACTS",
                expected_artifacts,
            ):
                _validate_csv_manifest(csv_path, frame)
                frame.loc[0, "sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "sha256 differs from JSON"):
                    _validate_csv_manifest(csv_path, frame)

    def test_failure_summary_lists_every_error_and_missing_artifact(self):
        report = format_readback_summary(
            actual_count=24,
            expected_count=25,
            manifest=[
                {"file_name": "lineage.json", "verification_result": "FAIL", "error": "missing ATE"},
                {"file_name": "validation.parquet", "verification_result": "FAIL", "error": "missing support flags"},
                {"file_name": "holdout.parquet", "verification_result": "FAIL", "error": "missing support flags"},
                {"file_name": "audited_output_manifest.csv", "verification_result": "FAIL", "error": "missing"},
                {"file_name": "present.json", "verification_result": "PASS", "error": None},
            ],
            missing=["audited_output_manifest.csv"],
            unexpected=[],
        )

        self.assertIn("Verified: 1 PASS, 4 FAIL", report)
        self.assertIn("- lineage.json: missing ATE", report)
        self.assertIn("- validation.parquet: missing support flags", report)
        self.assertIn("- holdout.parquet: missing support flags", report)
        self.assertIn("- audited_output_manifest.csv: missing", report)
        self.assertIn("FINAL STATUS: FAIL", report)

    def test_encoder_probe_uses_known_categories_and_preserves_fitted_width(self):
        modifiers = pd.DataFrame({
            "CATEGORY": ["Cereal", "Snacks"],
            "SEG_VALUE_NAME": ["Mainstream", "Premium"],
        })
        encoder = ColumnTransformer(
            [(
                "modifier",
                OneHotEncoder(handle_unknown="ignore", drop="first"),
                ["CATEGORY", "SEG_VALUE_NAME"],
            )],
            remainder="drop",
        )
        encoder.fit(modifiers)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            probe, transformed = _known_category_probe(encoder)

        self.assertEqual(probe.loc[0, "CATEGORY"], "Cereal")
        self.assertEqual(probe.loc[0, "SEG_VALUE_NAME"], "Mainstream")
        self.assertEqual(transformed.shape, (1, len(encoder.get_feature_names_out())))
        self.assertTrue(np.isfinite(transformed).all())
        self.assertEqual(caught, [])

    def test_encoder_probe_rejects_unfitted_or_category_free_encoder(self):
        encoder = ColumnTransformer(
            [("passthrough", "passthrough", ["CATEGORY"])],
            remainder="drop",
        )
        encoder.fit(pd.DataFrame({"CATEGORY": ["Cereal"]}))

        with self.assertRaisesRegex(ValueError, "no fitted OneHotEncoder"):
            _known_category_probe(encoder)

    def test_effect_parquet_schema_requires_joint_support_and_correct_formulas(self):
        delta_1 = np.log1p(0.01)
        delta_5 = np.log1p(0.05)
        effect_1 = np.array([-0.01, -0.02])
        effect_5 = np.array([-0.05, -0.07])
        frame = pd.DataFrame({
            "time_period_index": [109, 131],
            "period_partition": ["validation", "validation"],
            "current_log_price": [np.log(2.0), np.log(3.0)],
            "effect_1pct": effect_1,
            "effect_5pct": effect_5,
            "elasticity_1pct": effect_1 / delta_1,
            "elasticity_5pct": effect_5 / delta_5,
            "finite_demand_response_1pct": 100 * (np.exp(effect_1) - 1),
            "finite_demand_response_5pct": 100 * (np.exp(effect_5) - 1),
            "elasticity_1pct_lower": [-1.4, -2.5],
            "elasticity_1pct_upper": [-0.6, -1.5],
            "elasticity_5pct_lower": [-1.4, -2.5],
            "elasticity_5pct_upper": [-0.6, -1.5],
            "UPC": ["a", "b"],
            "STORE_NUM": ["1", "2"],
            "UPC__current_price_in_support": [True, True],
            "UPC__1pct_supported": [True, False],
            "UPC__5pct_supported": [True, False],
            "STORE_NUM__current_price_in_support": [True, True],
            "STORE_NUM__1pct_supported": [True, True],
            "STORE_NUM__5pct_supported": [False, True],
            "UPC_STORE_KEY__current_price_in_support": [True, True],
            "UPC_STORE_KEY__1pct_supported": [True, False],
            "UPC_STORE_KEY__5pct_supported": [False, False],
        })
        _validate_effect_frame(Path("validation_effects.parquet"), frame)

        bad_response = frame.copy()
        bad_response.loc[0, "finite_demand_response_1pct"] = 999.0
        with self.assertRaisesRegex(ValueError, "formula mismatch"):
            _validate_effect_frame(Path("validation_effects.parquet"), bad_response)

        missing_joint_flag = frame.drop(columns=["UPC_STORE_KEY__5pct_supported"])
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            _validate_effect_frame(Path("validation_effects.parquet"), missing_joint_flag)


if __name__ == "__main__":
    unittest.main()
