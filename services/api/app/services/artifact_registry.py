from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal


REGISTERED_ARTIFACTS = {
    "lightgbm_demand.joblib": {
        "role": "demand_forecasting",
        "relative_paths": (
            "artifacts/demand_model/lightgbm_demand.joblib",
            "models/lightgbm_demand.joblib",
        ),
    },
    "linear_dml.joblib": {
        "role": "original_dml",
        "relative_paths": ("artifacts/causal_model/linear_dml.joblib",),
        "pair": "dml_effect_modifier_encoder.joblib",
    },
    "dml_effect_modifier_encoder.joblib": {
        "role": "original_modifier_encoder",
        "relative_paths": ("artifacts/causal_model/dml_effect_modifier_encoder.joblib",),
        "pair": "linear_dml.joblib",
    },
    "experimental_linear_dml.joblib": {
        "role": "experimental_dml",
        "relative_paths": (
            "reports/causal_validation/audited_v2/experimental_linear_dml.joblib",
        ),
        "pair": "experimental_modifier_encoder.joblib",
    },
    "experimental_modifier_encoder.joblib": {
        "role": "experimental_modifier_encoder",
        "relative_paths": (
            "reports/causal_validation/audited_v2/experimental_modifier_encoder.joblib",
        ),
        "pair": "experimental_linear_dml.joblib",
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ArtifactRegistry:
    def __init__(
        self,
        artifact_root: Path | None,
        *,
        demo_mode: bool = True,
        trusted_sha256: dict[str, str] | None = None,
    ) -> None:
        self.artifact_root = artifact_root
        self.demo_mode = demo_mode
        self.trusted_sha256 = trusted_sha256 or {}

    @property
    def mode(self) -> Literal["demo", "real"]:
        if self.demo_mode:
            return "demo"
        return "real"

    def inspect(self) -> tuple[list[dict], list[str]]:
        records: list[dict] = []
        warnings: list[str] = []
        if self.artifact_root is None:
            warnings.append("DP_ARTIFACT_ROOT is not configured; running in DEMO MODE.")
            for name, metadata in REGISTERED_ARTIFACTS.items():
                records.append({
                    "name": name,
                    "role": metadata["role"],
                    "status": "missing",
                    "path": None,
                    "sha256": None,
                    "size_bytes": None,
                    "paired_artifact": metadata.get("pair"),
                    "pair_verification": "blocked",
                    "compatibility": "unverified",
                    "expected_sha256": None,
                    "manifest_integrity": "not_checked",
                    "warnings": ["Artifact is not configured or mounted."],
                    "present": "ABSENT",
                    "readable": "UNVERIFIED",
                    "hash_verified": "UNVERIFIED",
                    "pair_verified": "UNVERIFIED",
                    "compatible": "UNVERIFIED",
                    "inference_ready": "BLOCKED",
                })
            return records, warnings

        if not self.artifact_root.is_dir():
            warnings.append("Configured artifact root does not exist.")

        found_pairs: set[str] = set()
        for name, metadata in REGISTERED_ARTIFACTS.items():
            candidates = [
                self.artifact_root / relative
                for relative in metadata["relative_paths"]
            ]
            existing = [path for path in candidates if path.is_file()]
            if len(existing) != 1:
                status = "missing" if not existing else "unverified"
                records.append({
                    "name": name,
                    "role": metadata["role"],
                    "status": status,
                    "path": None,
                    "sha256": None,
                    "size_bytes": None,
                    "paired_artifact": metadata.get("pair"),
                    "pair_verification": "blocked",
                    "compatibility": "unverified",
                    "expected_sha256": None,
                    "manifest_integrity": "not_checked",
                    "warnings": ["Artifact is missing or ambiguous across registered locations."],
                    "present": "ABSENT",
                    "readable": "UNVERIFIED",
                    "hash_verified": "UNVERIFIED",
                    "pair_verified": "UNVERIFIED",
                    "compatible": "UNVERIFIED",
                    "inference_ready": "BLOCKED",
                })
                continue
            path = existing[0]
            sha = _sha256(path)
            paired = metadata.get("pair")
            pair_verified = False
            if paired:
                pair_metadata = REGISTERED_ARTIFACTS[paired]
                pair_candidates = [self.artifact_root / rel for rel in pair_metadata["relative_paths"]]
                pair_verified = sum(p.is_file() for p in pair_candidates) == 1
            expected_hash = self.trusted_sha256.get(name)
            hash_verified = bool(expected_hash and sha.lower() == expected_hash.lower())
            # A trusted digest and companion-file presence are integrity
            # evidence only. They do not prove that the pickle can be loaded
            # with the serving dependencies or that its callable interface is
            # compatible. Keep inference blocked until a dedicated loader
            # performs those checks.
            inference_ready = False
            records.append({
                "name": name,
                "role": metadata["role"],
                "status": "unverified",
                "path": str(path),
                "sha256": sha,
                "size_bytes": path.stat().st_size,
                "paired_artifact": paired,
                "pair_verification": "present_unvalidated" if pair_verified else ("not_required" if not paired else "blocked"),
                "compatibility": "unverified",
                "expected_sha256": expected_hash,
                "manifest_integrity": "verified" if hash_verified else "not_verified",
                "warnings": [
                    *([] if hash_verified else ["Trusted SHA256 is unavailable or mismatched."]),
                    *(["Paired artifact is missing or ambiguous."] if paired and not pair_verified else []),
                    "Model deserialization and serving-interface compatibility have not been verified; inference remains blocked.",
                ],
                "present": "PRESENT",
                "readable": "UNVERIFIED",
                "hash_verified": "HASH_VERIFIED" if hash_verified else "UNVERIFIED",
                "pair_verified": "PRESENT_UNVALIDATED" if pair_verified else ("NOT_REQUIRED" if not paired else "BLOCKED"),
                "compatible": "UNVERIFIED",
                "inference_ready": "READY" if inference_ready else "BLOCKED",
            })
            found_pairs.add(name)

        return records, warnings

    def research_lineage(self) -> dict | None:
        if self.artifact_root is None:
            return None
        path = self.artifact_root / "reports" / "causal_validation" / "audited_v2" / "causal_training_lineage.json"
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        return payload if isinstance(payload, dict) else None
