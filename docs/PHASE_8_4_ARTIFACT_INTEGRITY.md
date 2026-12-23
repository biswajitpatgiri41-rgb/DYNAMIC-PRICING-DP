# Phase 8.4 Artifact Integrity

## 3 GB baseline model

`artifacts/evaluation/baseline_loglog_model.joblib` is referenced by the historical notebook generation workflow as a saved baseline log-log model. It is not referenced by the current API, application registry, React frontend or runtime artifact registry. It is classified as a historical reproducibility/evaluation artifact, not a runtime dependency.

The 3 GB object remained at 0 transferred bytes in repeated rclone attempts and is therefore blocked. No partial file is trusted. It is not deleted or overwritten.

## Manifest provenance

The CSV final manifest actual SHA256 matches `c910c087eacc2fe6d80940505f8535a0260f6e9c64616cf3a97e662905f19000`.

The project documentation records JSON hash `ba3e1d2c2088fe05650e298c91b9e0b4b8d5b40db012c5aaf6573`. The downloaded final JSON manifest actual hash is `ba3e1d2c2088fe05650e298c91b7cc1381a56489eba89b5a40db012c5aaf6573`. The earlier prompt's alternate `ba3e1d2ca2088...` form is not independently confirmed. Independent JSON-manifest provenance is therefore BLOCKED.

The downloaded CSV manifest inventory reconciles with 23 payload entries plus 2 internal manifests. Payload hashes and sizes reported in the manifests passed the current local read-back check. This is not an independent authenticity proof for the manifest itself.

## Experimental DML

- Experimental DML: manifest-hash matched and deserialized as `LinearDML`.
- Experimental encoder: manifest-hash matched and deserialized with `scikit-learn==1.6.1`.

## Original artifacts

No independent trusted historical hashes were located for the original demand, original DML or original encoder artifacts. Their integrity remains NOT_VERIFIED/BLOCKED.
