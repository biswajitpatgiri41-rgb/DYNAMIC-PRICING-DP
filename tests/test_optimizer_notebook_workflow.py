import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "DP_02_Profit_Optimization.ipynb"
GENERATOR_PATH = PROJECT_ROOT / "scripts" / "generate_optimizer_notebook.py"


def notebook_code_cells():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    return [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ], notebook


def find_cell(cells, marker):
    matches = [source for source in cells if marker in source]
    if len(matches) != 1:
        raise AssertionError(f"Expected one code cell containing {marker!r}.")
    return matches[0]


def sample_panel():
    records = []
    for upc, store, count in (("100000001", "10", 13), ("200000002", "20", 11)):
        dates = pd.date_range("2024-01-01", periods=count, freq="7D")
        for index, date in enumerate(dates):
            records.append(
                {
                    "UPC": upc,
                    "STORE_NUM": store,
                    "week_end": date,
                    "unit_sales": 20 + index,
                    "PRICE": 2.0 + index * 0.01,
                    "BASE_PRICE": 2.2,
                    "FEATURE": 0,
                    "DISPLAY": 0,
                    "TPR_ONLY": 0,
                    "CATEGORY": "Cereal",
                    "SEG_VALUE_NAME": "Segment A",
                }
            )
    panel = pd.DataFrame(records)
    panel.loc[
        (panel["UPC"] == "100000001")
        & (panel["week_end"] == panel.loc[panel["UPC"] == "100000001", "week_end"].max()),
        "BASE_PRICE",
    ] = np.nan
    return panel


class OptimizerNotebookWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.cells, self.notebook = notebook_code_cells()
        self.discovery_cell = find_cell(self.cells, "MIN_DISCOVERY_HISTORY = 12")
        self.selection_cell = find_cell(self.cells, "missing_selection = [")
        self.business_inputs_cell = find_cell(self.cells, "missing_scenario = [")
        self.snapshot_cell = find_cell(
            self.cells, "optimization_outputs_before = snapshot_optimization_outputs"
        )
        self.audit_cell = find_cell(self.cells, "changed_output_paths = [")
        self.scenario_markers = (
            "if baseline_log1p.size != 1",
            "optimization = optimize_causal_gross_profit(",
            "import matplotlib.pyplot as plt",
            'print("Decision:", optimization.recommendation_reason)',
            'if "optimization" not in globals():',
        )

    def make_namespace(self, **overrides):
        shown = []
        namespace = {
            "json": json,
            "np": np,
            "pd": pd,
            "display": shown.append,
            "panel": sample_panel(),
            "column_mapping": {
                "product_id": "UPC",
                "store_id": "STORE_NUM",
                "time_period": "week_end",
                "unit_sales": "unit_sales",
                "shelf_price": "PRICE",
            },
            "prediction_features": [
                "PRICE",
                "BASE_PRICE",
                "FEATURE",
                "DISPLAY",
                "TPR_ONLY",
                "UPC",
                "STORE_NUM",
                "CATEGORY",
                "SEG_VALUE_NAME",
                "week_number",
                "month",
                "year",
                "lag_unit_sales",
                "lag_shelf_price",
            ],
            "modifier_columns": ["CATEGORY", "SEG_VALUE_NAME"],
        }
        namespace.update(overrides)
        namespace["shown"] = shown
        return namespace

    def execute_cell(self, source, namespace):
        exec(compile(source, "<notebook-cell>", "exec"), namespace)

    def test_discovery_uses_complete_latest_context_and_minimum_history(self):
        namespace = self.make_namespace()
        self.execute_cell(self.discovery_cell, namespace)

        table = namespace["discovery_table"]
        self.assertLessEqual(len(table), 25)
        self.assertEqual(len(table), 1)
        self.assertEqual(table.iloc[0]["UPC"], "100000001")
        self.assertEqual(table.iloc[0]["STORE_NUM"], "10")
        self.assertEqual(
            table.iloc[0]["latest_context_date"],
            pd.Timestamp("2024-03-18"),
        )
        self.assertEqual(table.iloc[0]["latest_observed_price"], 2.11)
        self.assertEqual(table.iloc[0]["historical_min_price"], 2.0)
        self.assertEqual(table.iloc[0]["historical_max_price"], 2.12)
        self.assertEqual(
            table.iloc[0]["historical_positive_price_observations"], 13
        )
        self.assertEqual(table.iloc[0]["CATEGORY"], "Cereal")
        self.assertEqual(table.iloc[0]["SEG_VALUE_NAME"], "Segment A")

    def test_missing_product_store_inputs_show_table_without_traceback(self):
        input_variants = (
            (self.selection_cell, "PRODUCT_UPC, STORE_NUM"),
            (
                self.selection_cell.replace(
                    "PRODUCT_UPC = None", "PRODUCT_UPC = '100000001'"
                ),
                "STORE_NUM",
            ),
            (
                self.selection_cell.replace(
                    "STORE_NUM = None", "STORE_NUM = '10'"
                ),
                "PRODUCT_UPC",
            ),
        )
        for source, missing_input in input_variants:
            with self.subTest(missing_input=missing_input):
                namespace = self.make_namespace()
                self.execute_cell(self.discovery_cell, namespace)

                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    self.execute_cell(source, namespace)

                self.assertFalse(namespace["scenario_ready"])
                self.assertFalse(namespace["product_store_ready"])
                self.assertIn(missing_input, output.getvalue())
                self.assertGreaterEqual(len(namespace["shown"]), 2)
                self.assertNotIn("context", namespace)
                with tempfile.TemporaryDirectory() as temp_dir:
                    namespace["REPORT_DIR"] = Path(temp_dir)
                    with contextlib.redirect_stdout(output):
                        self.execute_cell(self.business_inputs_cell, namespace)
                        self.execute_cell(self.snapshot_cell, namespace)
                        self.execute_downstream_cells(namespace, output)
                        self.execute_cell(self.audit_cell, namespace)
                    self.assertEqual(list(Path(temp_dir).iterdir()), [])
                self.assertIn("SKIPPED:", output.getvalue())
                self.assertIn("output audit: unchanged", output.getvalue())

    def test_only_displayed_discovery_pairs_can_be_selected(self):
        template = sample_panel()
        template = template.loc[template["UPC"].eq("100000001")].copy()
        panel = pd.concat(
            [
                template.assign(UPC=f"{300000000 + index}", STORE_NUM=f"{index}")
                for index in range(26)
            ],
            ignore_index=True,
        )
        namespace = self.make_namespace(panel=panel)
        self.execute_cell(self.discovery_cell, namespace)

        self.assertEqual(len(namespace["eligible_product_stores"]), 26)
        self.assertEqual(len(namespace["discovery_table"]), 25)
        hidden_upc = namespace["eligible_product_stores"].iloc[-1]["UPC"]
        source = self.selection_cell.replace(
            "PRODUCT_UPC = None", f"PRODUCT_UPC = '{hidden_upc}'"
        ).replace("STORE_NUM = None", "STORE_NUM = '25'")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.execute_cell(source, namespace)

        self.assertFalse(namespace["product_store_ready"])
        self.assertIn("not in the eligible discovery table", output.getvalue())

    def test_valid_business_inputs_enable_scenario_without_running_it(self):
        namespace = self.make_namespace(
            product_store_ready=True,
            historical_min_price=2.0,
            historical_max_price=2.5,
        )
        source = self.business_inputs_cell.replace(
            "UNIT_COST = None", "UNIT_COST = 0.75"
        ).replace(
            "CANDIDATE_PRICES = None", "CANDIDATE_PRICES = [2.0, 2.25]"
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.execute_cell(source, namespace)

        self.assertTrue(namespace["scenario_ready"])
        self.assertEqual(namespace["UNIT_COST"], 0.75)
        self.assertEqual(namespace["CANDIDATE_PRICES"], [2.0, 2.25])

    def test_candidate_outside_observed_history_keeps_scenario_disabled(self):
        namespace = self.make_namespace(
            product_store_ready=True,
            historical_min_price=2.0,
            historical_max_price=2.5,
        )
        source = self.business_inputs_cell.replace(
            "UNIT_COST = None", "UNIT_COST = 0.75"
        ).replace(
            "CANDIDATE_PRICES = None", "CANDIDATE_PRICES = [1.99]"
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.execute_cell(source, namespace)

        self.assertFalse(namespace["scenario_ready"])
        self.assertIn("within the observed range", output.getvalue())

    def test_missing_business_inputs_skip_all_scenario_sections(self):
        namespace = self.make_namespace(
            product_store_ready=True,
            historical_min_price=2.0,
            historical_max_price=2.5,
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.execute_cell(self.business_inputs_cell, namespace)

        self.assertFalse(namespace["scenario_ready"])
        self.assertIn("UNIT_COST, CANDIDATE_PRICES", output.getvalue())

        with tempfile.TemporaryDirectory() as temp_dir:
            namespace["REPORT_DIR"] = Path(temp_dir)
            self.execute_cell(self.snapshot_cell, namespace)
            self.execute_downstream_cells(namespace, output)
            with contextlib.redirect_stdout(output):
                self.execute_cell(self.audit_cell, namespace)
            self.assertEqual(list(Path(temp_dir).iterdir()), [])

        self.assertNotIn("optimization", namespace)
        self.assertIn("SKIPPED:", output.getvalue())
        self.assertIn("output audit: unchanged", output.getvalue())

    def execute_downstream_cells(self, namespace, output):
        for marker in self.scenario_markers:
            guarded_source = find_cell(self.cells, marker)
            self.assertTrue(guarded_source.startswith("if scenario_ready:"))
            with contextlib.redirect_stdout(output):
                self.execute_cell(guarded_source, namespace)

    def test_regenerated_notebook_clears_execution_state_and_old_errors(self):
        original_bytes = NOTEBOOK_PATH.read_bytes()
        original_notebook = json.loads(original_bytes)

        with tempfile.TemporaryDirectory() as temp_dir:
            generated_path = Path(temp_dir) / "nested" / "fresh_notebook.ipynb"
            subprocess.run(
                [
                    sys.executable,
                    str(GENERATOR_PATH),
                    "--output",
                    str(generated_path),
                ],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            generated_notebook = json.loads(
                generated_path.read_text(encoding="utf-8")
            )
            generated_code_cells = [
                cell
                for cell in generated_notebook["cells"]
                if cell["cell_type"] == "code"
            ]
            self.assertEqual(
                generated_notebook["metadata"]["kernelspec"]["name"], "colab"
            )
            self.assertEqual(
                len(generated_notebook["cells"]), len(original_notebook["cells"])
            )
            self.assertEqual(
                [
                    (cell["cell_type"], cell["source"])
                    for cell in generated_notebook["cells"]
                ],
                [
                    (cell["cell_type"], cell["source"])
                    for cell in original_notebook["cells"]
                ],
            )
            self.assertFalse(
                any(
                    output.get("output_type") == "error"
                    for cell in generated_code_cells
                    for output in cell["outputs"]
                )
            )
            for cell in generated_code_cells:
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])

            self.assertEqual(NOTEBOOK_PATH.read_bytes(), original_bytes)


if __name__ == "__main__":
    unittest.main()
