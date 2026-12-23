from __future__ import annotations

from pathlib import Path
from typing import Protocol


class ArtifactStorage(Protocol):
    def resolve(self, relative_path: str) -> Path:
        ...

    def health(self) -> dict[str, str]:
        ...


class LocalReadOnlyArtifactStorage:
    def __init__(self, root: Path | None) -> None:
        self.root = root

    def resolve(self, relative_path: str) -> Path:
        if self.root is None:
            raise FileNotFoundError("DP_ARTIFACT_ROOT is not configured.")
        root = self.root.resolve()
        candidate = (root / relative_path).resolve()
        if root not in candidate.parents and candidate != root:
            raise ValueError("Artifact path escapes configured root.")
        return candidate

    def health(self) -> dict[str, str]:
        if self.root is None:
            return {"status": "BLOCKED", "reason": "DP_ARTIFACT_ROOT is not configured"}
        if not self.root.is_dir():
            return {"status": "BLOCKED", "reason": "Configured artifact root is not a directory"}
        try:
            probe = next(self.root.iterdir())
            return {"status": "AVAILABLE", "reason": "Artifact root accessible"}
        except StopIteration:
            return {"status": "BLOCKED", "reason": "Artifact root is empty"}
        except OSError as exc:
            return {"status": "BLOCKED", "reason": type(exc).__name__}
