from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "reports" / "causal_validation" / "DP05_AUDITED_V2_READBACK.ipynb"
VERIFIER_PATH = PROJECT_ROOT / "scripts" / "verify_causal_validation_outputs.py"


def build_notebook():
    notebook = nbf.v4.new_notebook()
    notebook.metadata = {
        "kernelspec": {"display_name": "Colab", "language": "python", "name": "colab"},
        "language_info": {"name": "python", "version": "3"},
        "colab": {"name": NOTEBOOK_PATH.name},
        "purpose": "audited-v2 read-back with conditional manifest repair",
        "retrains_models": False,
    }

    notebook.cells.append(nbf.v4.new_markdown_cell(
        """# DP05 Audited-v2 Artifact Read-back

This notebook verifies the existing audited-v2 Drive artifacts without fitting
or retraining a model. It only creates a missing internal CSV manifest if the
internal JSON manifest and every payload pass both checksum and current schema
validation. Existing Drive artifacts and historical external manifests are
never overwritten."""
    ))
    notebook.cells.append(nbf.v4.new_code_cell(
        """try:
    import google.colab
    from google.colab import drive
except ImportError as exc:
    raise RuntimeError("This verification notebook requires Google Colab.") from exc

from pathlib import Path
import sys
drive.mount("/content/drive", force_remount=False)
PROJECT_DRIVE = Path("/content/drive/MyDrive/Dynamic_Pricing_DP")
OUTPUT_DIR = PROJECT_DRIVE / "reports" / "causal_validation" / "audited_v2"
if not OUTPUT_DIR.is_dir():
    raise FileNotFoundError(f"Audited-v2 directory not found: {OUTPUT_DIR}")
print("Audited-v2 directory:", OUTPUT_DIR)
print("Actual files:", len([path for path in OUTPUT_DIR.iterdir() if path.is_file()]))"""
    ))
    notebook.cells.append(nbf.v4.new_markdown_cell(
        """## 2. Verifier definitions

The verifier is embedded so the hosted runtime does not need the local project
source mounted in Drive. Its definitions are loaded without running the final
read-back yet, allowing the conditional repair gate to check every payload."""
    ))
    if not VERIFIER_PATH.is_file():
        raise FileNotFoundError(f"Read-back verifier source not found: {VERIFIER_PATH}")
    verifier_source = VERIFIER_PATH.read_text(encoding="utf-8")
    main_guard = '\n\nif __name__ == "__main__":\n'
    if main_guard not in verifier_source:
        raise ValueError("Verifier main guard not found; refusing to embed an executable module.")
    notebook.cells.append(nbf.v4.new_code_cell(
        verifier_source.rsplit(main_guard, 1)[0]
    ))
    notebook.cells.append(nbf.v4.new_markdown_cell(
        """## 3. Read-only diagnosis

Report the prior external verifier's individual failures, compare the actual
directory against the exact artifact contract, and independently validate the
internal JSON manifest and all payloads. This cell performs no Drive writes."""
    ))
    notebook.cells.append(nbf.v4.new_code_cell(
        """import json

prior_manifest_path = OUTPUT_DIR.parent / "audited_v2_verified_manifest.json"
internal_json_path = OUTPUT_DIR / "audited_output_manifest.json"
internal_csv_path = OUTPUT_DIR / "audited_output_manifest.csv"
expected_payloads = EXPECTED_ARTIFACTS - {
    "audited_output_manifest.json", "audited_output_manifest.csv",
}

if prior_manifest_path.is_file():
    prior_rows = json.loads(prior_manifest_path.read_text(encoding="utf-8"))
    prior_failures = [row for row in prior_rows if row.get("verification_result") != "PASS"]
    print(
        f"Prior external results: {len(prior_rows) - len(prior_failures)} PASS, "
        f"{len(prior_failures)} FAIL"
    )
    for row in prior_failures:
        print(f"- {row.get('file_name')}: {row.get('error') or 'No error detail recorded'}")
else:
    print("Prior external verification manifest is missing.")

actual_names = {
    path.name for path in OUTPUT_DIR.iterdir() if path.is_file()
}
expected_names = EXPECTED_ARTIFACTS
print(f"Directory count: {len(actual_names)} actual, {len(expected_names)} expected")
print("Missing:", sorted(expected_names - actual_names))
print("Unexpected:", sorted(actual_names - expected_names))

if not internal_json_path.is_file():
    print("Internal JSON manifest is missing; CSV repair is not eligible.")
else:
    internal_result = verify_file(internal_json_path)
    print(
        "Internal JSON manifest check:",
        internal_result["verification_result"],
        internal_result.get("error"),
    )
    internal_entries = json.loads(internal_json_path.read_text(encoding="utf-8-sig"))
    entry_names = [
        entry.get("file_name") for entry in internal_entries
        if isinstance(entry, dict)
    ]
    print(
        f"Internal payload entries: {len(internal_entries)}; "
        f"unique names: {len(set(entry_names)) == len(entry_names)}; "
        f"expected names: {set(entry_names) == expected_payloads}"
    )
    payload_results = [
        verify_file(OUTPUT_DIR / name)
        for name in sorted(expected_payloads)
    ]
    payload_results_by_name = {
        row["file_name"]: row for row in payload_results
    }
    payload_failures = [
        row for row in payload_results
        if row["verification_result"] != "PASS"
    ]
    print(
        f"Current payload validation: {len(payload_results) - len(payload_failures)} PASS, "
        f"{len(payload_failures)} FAIL"
    )
    for row in payload_failures:
        print(f"- {row['file_name']}: {row.get('error') or 'No error detail recorded'}")
    manifest_mismatches = []
    for entry in internal_entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("file_name"), str):
            continue
        name = entry["file_name"]
        result = payload_results_by_name.get(name)
        if result is None:
            manifest_mismatches.append(f"{name}: no current verifier result")
            continue
        expected_type = (OUTPUT_DIR / name).suffix.lower().lstrip(".") or "unknown"
        if entry.get("file_type") != expected_type:
            manifest_mismatches.append(f"{name}: internal file_type differs from extension")
        if entry.get("row_count") != result.get("row_count"):
            manifest_mismatches.append(f"{name}: internal row_count differs from current read-back")
    print("Internal manifest metadata mismatches:", manifest_mismatches)
print("Read-only diagnosis complete; no Drive files were changed.")"""
    ))
    notebook.cells.append(nbf.v4.new_markdown_cell(
        """## 4. Conditional creation of the missing CSV manifest

The CSV is created only when the JSON has exactly the 23 unique expected payload
entries, each manifest row is marked PASS, the actual size and SHA256 match, and
the current verifier independently passes every payload. If any condition fails
or a CSV already exists, this cell leaves Drive unchanged and reports why."""
    ))
    notebook.cells.append(nbf.v4.new_code_cell(
        """if not internal_json_path.is_file():
    print("CSV not created: internal JSON manifest is missing.")
elif internal_csv_path.exists():
    print("CSV not created: a CSV already exists; it will not be overwritten.")
else:
    repair_errors = []
    if not isinstance(internal_entries, list) or len(internal_entries) != 23:
        repair_errors.append("internal JSON must contain exactly 23 payload entries")
    if len(entry_names) != 23 or len(set(entry_names)) != 23:
        repair_errors.append("internal JSON payload names must be exactly 23 unique names")
    if set(entry_names) != expected_payloads:
        repair_errors.append("internal JSON payload names differ from the expected contract")
    if internal_result["verification_result"] != "PASS":
        repair_errors.append(
            "internal JSON did not pass validation: "
            + str(internal_result.get("error"))
        )
    for entry in internal_entries:
        if not isinstance(entry, dict):
            repair_errors.append("internal JSON contains a non-object payload entry")
            continue
        name = entry.get("file_name")
        payload_path = OUTPUT_DIR / str(name)
        if entry.get("verification_result") != "PASS":
            repair_errors.append(f"{name}: internal result is not PASS")
        if not payload_path.is_file():
            repair_errors.append(f"{name}: payload is missing")
            continue
        if entry.get("size_bytes") != payload_path.stat().st_size:
            repair_errors.append(f"{name}: internal byte size does not match")
        if str(entry.get("sha256", "")).lower() != file_sha256(payload_path):
            repair_errors.append(f"{name}: internal SHA256 does not match")
        current_result = payload_results_by_name.get(name)
        if current_result is None:
            repair_errors.append(f"{name}: current verifier result is missing")
        else:
            expected_type = payload_path.suffix.lower().lstrip(".") or "unknown"
            if entry.get("file_type") != expected_type:
                repair_errors.append(f"{name}: internal file_type differs from extension")
            if entry.get("row_count") != current_result.get("row_count"):
                repair_errors.append(f"{name}: internal row_count differs from current read-back")
    repair_errors.extend(
        f"{row['file_name']}: current verifier: {row.get('error')}"
        for row in payload_failures
    )
    if repair_errors:
        print("CSV not created; required integrity checks did not all pass:")
        for error in repair_errors:
            print("-", error)
    else:
        pd.DataFrame(internal_entries).to_csv(internal_csv_path, index=False)
        print("Created CSV from the verified internal JSON entries:", internal_csv_path)"""
    ))
    notebook.cells.append(nbf.v4.new_markdown_cell(
        """## 5. Final read-back and new external manifests

The final verifier writes new external CSV/JSON evidence under a repair-specific
prefix, preserving the historical external manifests. A nonzero result means
the integrity gate remains open; it does not trigger retraining or artifact
replacement."""
    ))
    notebook.cells.append(nbf.v4.new_code_cell(
        """import sys
sys.argv = [
    "verify_causal_validation_outputs.py",
    str(OUTPUT_DIR),
    "--manifest-prefix",
    str(OUTPUT_DIR.parent / "audited_v2_verified_phase6_5_repair"),
]
main()"""
    ))
    return notebook


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the DP05 read-back notebook.")
    parser.add_argument("--output", type=Path, default=NOTEBOOK_PATH)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    nbf.validate(notebook)
    nbf.write(notebook, args.output)
    print(f"Created {args.output} ({len(notebook.cells)} cells)")


if __name__ == "__main__":
    main()
