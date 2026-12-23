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
        description="Create the Phase 6 reproducibility release audit."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    project = Path(__file__).resolve().parent.parent
    output = args.output or (
        project / "reports" / "causal_validation" / "PHASE_6_RELEASE_AUDIT.md"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    preserved = [
        project / "notebooks" / "DP_01_Model_Training.ipynb",
        project / "notebooks" / "DP_02_Profit_Optimization.ipynb",
        project / "notebooks" / "DP_03_Demand_Backtesting.ipynb",
        project / "notebooks" / "DP_04_Demand_Calibration.ipynb",
        project / "notebooks" / "DP_05_Causal_Elasticity_Validation.ipynb",
    ]
    dp05 = project / "notebooks" / "DP_05_Causal_Elasticity_Validation.ipynb"
    import json as json_module

    dp05_json = json_module.loads(dp05.read_text(encoding="utf-8"))
    code = [cell for cell in dp05_json["cells"] if cell["cell_type"] == "code"]
    executed = sum(cell.get("execution_count") is not None for cell in code)
    errors = sum(
        output.get("output_type") == "error"
        for cell in code
        for output in cell.get("outputs", [])
    )

    hash_lines = [
        f"| {path.relative_to(project)} | `{sha256(path)}` |"
        for path in preserved
        if path.is_file()
    ]
    report = [
        "# Phase 6 Release Audit",
        "",
        "## Initial state",
        "",
        "- DP01-DP04 hashes were recorded before the audit.",
        "- Historical model artifacts remain in Google Drive and were not retrained.",
        "- Audited-v2 evidence is written separately from successful historical outputs.",
        "",
        "## Notebook persistence",
        "",
        f"- DP05 code cells: {len(code)}",
        f"- On-disk DP05 executed code cells: {executed}",
        f"- On-disk DP05 error outputs: {errors}",
        "- Live Colab execution may contain additional outputs not persisted on disk.",
        "",
        "## Preservation hashes",
        "",
        "| File | SHA256 |",
        "|---|---|",
        *hash_lines,
        "",
        "## Validation commands",
        "",
        "- `python -m unittest discover -s tests -v`",
        "- `python -m compileall -q ml scripts tests`",
        "- `python scripts/validate_project.py`",
        "",
        "## Google Drive read-back",
        "",
        "`NOT_VERIFIED` until a Colab read-back run reopens every audited-v2 artifact.",
        "The live save list alone is not cryptographic read-back verification.",
        "",
        "## Final Phase 6 decision",
        "",
        "`CONDITIONAL`",
        "",
        "The experimental DML evidence supports further controlled analytical research.",
        "It does not establish causal truth or production pricing recommendation readiness.",
        "",
        "## Phase 7 handoff",
        "",
        "Architecture and product handoff is documented in",
        "`docs/PHASE_7_APPLICATION_HANDOFF.md`. Phase 7 implementation is not started.",
        "",
    ]
    output.write_text("\n".join(report), encoding="utf-8")
    print(f"Created {output}")


if __name__ == "__main__":
    main()
