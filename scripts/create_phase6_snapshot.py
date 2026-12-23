from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preserve successful DP05 and project evidence with hashes."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Successful DP05 notebook to snapshot.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Snapshot destination.",
    )
    args = parser.parse_args()
    project = Path(__file__).resolve().parent.parent
    source = args.source or project / "notebooks" / "DP_05_Causal_Elasticity_Validation.ipynb"
    output = args.output or (
        project
        / "reports"
        / "causal_validation"
        / "DP05_successful_execution_snapshot_20261221.ipynb"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise SystemExit(f"Snapshot source not found: {source}")
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing snapshot: {output}")

    import shutil

    shutil.copy2(source, output)

    preserved_paths = [
        project / "notebooks" / "DP_01_Model_Training.ipynb",
        project / "notebooks" / "DP_02_Profit_Optimization.ipynb",
        project / "notebooks" / "DP_03_Demand_Backtesting.ipynb",
        project / "notebooks" / "DP_04_Demand_Calibration.ipynb",
        output,
    ]
    baseline = {
        "snapshot_source": str(source),
        "snapshot_output": str(output),
        "preserved_files": [
            {"path": str(path.relative_to(project)), "sha256": sha256(path)}
            for path in preserved_paths
            if path.is_file()
        ],
        "original_model_hashes": {
            "historical_baseline_available": False,
            "dml_model": "NOT_AVAILABLE_LOCAL",
            "dml_encoder": "NOT_AVAILABLE_LOCAL",
            "lightgbm_model": "NOT_AVAILABLE_LOCAL",
            "note": "Original model binaries are in Google Drive; local historical hashes were not established.",
        },
    }
    baseline_path = output.parent / "phase64_preservation_baseline.json"
    baseline_path.write_text(
        json.dumps(baseline, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Created snapshot: {output}")
    print(f"Created baseline: {baseline_path}")


if __name__ == "__main__":
    main()
