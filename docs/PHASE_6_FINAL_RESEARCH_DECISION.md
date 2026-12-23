# Phase 6 Final Research Decision

## Final status

**Overall: `CLOSED — Phase 6.6 successful recovery`**

The earlier Phase 6.5 read-back failures and the 24/25- and 21/25-era audits remain historical evidence. The final Phase 6.6 Colab recovery verified 25/25 audited-v2 files and supersedes those stale conditional statuses.

The time-ordered experimental DML run has a preserved successful notebook snapshot and reported research results. The preserved execution snapshot and later audited-v2 output manifest still do not establish the same output directory/run lineage. A Colab read-back confirmed the 23 payload hashes and sizes against the internal JSON manifest, but three payloads fail the current semantic contract and the internal CSV manifest is missing. No training or DML fitting was rerun.

## 1. Independent audit status

| Audit item | Status | Evidence and limitation |
|---|---|---|
| Successful execution snapshot exists | `PASS` | `reports/causal_validation/DP05_successful_execution_snapshot_20261221.ipynb` exists; 11/11 code cells have execution counts, 10 code cells have saved outputs, and no saved error outputs. |
| Executed evidence preserved | `PASS` | Snapshot SHA256 is recorded in the Phase 6 release audit. It was not changed. |
| Reproducible source notebook | `PASS` | `notebooks/DP_05_Causal_Elasticity_Validation.ipynb` is separate from executed evidence, unexecuted (0/11 code cells), and regenerated from the current generator. |
| Generator/source synchronization | `PASS` | Generator output was regenerated after the robustness-module correction. A cell-source equality check is recorded in the release audit. |
| Chronological split contract | `PASS` | Source declares/derives training 0–108, validation 109–131, exploratory holdout 132–155. Historical snapshot execution printed those boundaries. |
| Local tests and notebook validation | `PASS` | 98/98 unit tests, compileall, and project notebook validation passed after the code changes. |
| Optimizer software audit | `PASS` | Source checks and behavior probes pass: out-of-support rejection, invalid-inference blocking, inventory cap, and invalid external cost rejection. |
| Causal identification | `NOT_ESTABLISHED` | Observational conditional exchangeability and overlap are assumptions; unmeasured confounding and positive-sales selection remain. |
| Business recommendation readiness | `NOT_READY` | No verified unit costs, inventory, approved constraints, or business authorization are included in the research artifact set. |
| Audited-v2 interim Google Drive read-back | `HISTORICAL FAIL / INCOMPLETE` | The 24/25 and 21/25 read-backs are preserved as historical evidence and were superseded by Phase 6.6. |
| Final Audited-v2 payload verification | `25 PASS / 0 FAIL` | Phase 6.6 repaired lineage, support flags, and manifests; final read-back verified 25/25 files. |
| Historical original model hashes | `NOT_VERIFIED` | Original model and encoder binaries are not in the local project; the historical baseline does not contain their pre-Phase-6 hashes. |
| ATE interval values from saved output | `NOT_VERIFIED` | The successful execution snapshot does not contain the `ate()`/`ate_interval()` output block, and Colab read-back confirmed that the audited-v2 lineage JSON lacks aggregate ATE inference. |

## 2. Preserved execution evidence and lineage distinction

The successful snapshot independently records:

- 11 code cells with non-null execution counts.
- 10 code cells with saved output; no saved output cell contains a Python error.
- 524,926 eligible positive-sales DML observations.
- Training: 364,863 rows, periods 0–108.
- Validation: 80,507 rows, periods 109–131.
- Exploratory holdout: 79,556 rows, periods 132–155.
- Temporal partition coverage: 100%.
- Final-stage rank: 7/7; condition number: 7.290565.

**Important lineage mismatch:** the snapshot's saved source/output refers to `reports/causal_validation` (the parent directory), not `reports/causal_validation/audited_v2`. Its printed output listing contains 21 artifact files. The separate audited-v2 live-save manifest lists 23 data/payload artifact names with sizes, but no SHA256/read-back proof. These must be treated as separate evidence records, not assumed to be the exact same run or folder.

The current DP05 generator targets the isolated `reports/causal_validation/audited_v2` folder and defines 23 payload artifacts plus two in-folder manifest files (25 files total). The separate strict verifier writes its own CSV/JSON verification manifests one directory above `audited_v2`, so neither verification manifest hashes itself. Colab read-back confirmed 24 actual files, with the CSV companion missing; the other 23 payloads match their stored hashes and sizes.

The archived failed snapshots and the successful execution snapshot were left untouched. The DML fitting cells were not executed as part of this audit.

## 3. Research population and estimands

Treatment: `log(PRICE)`. Outcome: `log(UNITS)` on the `UNITS > 0` sample. Controls and effect modifiers are taken from the saved feature/column metadata. Cross-fitting is five-fold `GroupKFold` grouped by `time_period_index` and limited to the training partition.

The split used by the saved run is chronological and disjoint:

| Partition | Periods | Rows |
|---|---:|---:|
| Training | 0–108 | 364,863 |
| Validation | 109–131 | 80,507 |
| Exploratory holdout | 132–155 | 79,556 |
| **Total** | **0–155** | **524,926** |

The holdout is exploratory. It is not a second untouched confirmatory test after repeated specification development.

## 4. Reported effect results and interpretation

The previously recorded audited-v2 summaries report:

| Partition | Price contrast | Mean elasticity | Mean finite demand response |
|---|---:|---:|---:|
| Validation | +1% | -1.567646 | -1.545629% |
| Validation | +5% | -1.567646 | -7.315333% |
| Exploratory holdout | +1% | -1.557349 | -1.535430% |
| Exploratory holdout | +5% | -1.557349 | -7.266263% |

These point summaries are preserved as prior reported research results. They are **not newly recomputed from the missing Drive Parquet files** in this audit. In particular, the values for 5% should not be interpreted as a 5× linear scaling of the 1% finite response; the finite transformation is nonlinear.

For a row-level log-demand effect \\(\\tau\\) and a relative price change \\(p\\):

- Finite percentage demand response: \\(100(\\exp(\\tau)-1)\\).
- Elasticity: \\(\\tau / \\log(1+p)\\), with \\(p=0.01\\) or \\(p=0.05\\).

The finite response and elasticity are distinct outputs. The current generator now stores effect, response, elasticity, row-level CATE bounds, and row-level support flags in each partition Parquet; the strict read-back verifier checks the two formula identities.

### Aggregate versus individual uncertainty

An individual `effect_interval()` is a conditional-effect (CATE) interval. An aggregate mean-effect interval must come from `ate()` and `ate_interval()` for the same partition and treatment contrast. The saved success snapshot shows row-level interval code/output but does not show the aggregate ATE interval loop.

The previous decision file recorded validation aggregate elasticity intervals of [-1.729530, -1.405763] and holdout intervals of [-1.726712, -1.387986] for both 1% and 5% contrasts. The successful execution snapshot lacks the aggregate output block, and the Colab read-back found no aggregate ATE results in the saved lineage JSON. These interval values remain **`NOT_VERIFIED` in this release audit** and must not be re-labelled as verified CATE intervals.

The current generator now persists the partition/contrast-specific `ate()`/`ate_interval()` outputs in `causal_training_lineage.json` and explains their distinction in the report. The Colab read-back confirms that the saved audited-v2 lineage JSON does not contain these results. This correction is prospective; it does not retroactively modify the historical execution record or prove a new model run.

## 5. Support diagnostics and robustness

Previously recorded support diagnostics:

- Global counterfactual-range screening: 524,925 / 524,926 observations (99.9998%) for both 1% and 5% scenarios.
- Training-to-validation common-support screen: 90.4282%.
- Training-to-holdout common-support screen: 91.3847%.

These are recorded observed-range screens, not formal causal overlap estimates. Colab read-back verified the grouped support file payloads, but both row-level effects Parquets lack UPC/store/joint support flags. Local UPC/store support proportions and unsupported counts are therefore **not independently re-derived** from those row-level outputs.

Previously reported robustness means:

| Specification | Evaluation population | Rows | Mean elasticity |
|---|---|---:|---:|
| Main original controls | Full validation | 80,507 | -1.567646 |
| Alternative nuisance complexity | Full validation | 80,507 | -1.570060 |
| Training-support-restricted | Restricted validation | 72,801 | -1.690106 |

The restricted estimate is a different evaluation population and must not be compared as though it were a same-population nuisance-model comparison. The current generator also writes a like-for-like restricted-population comparison table for all specifications. Colab verified the current CSV payloads, but exact row-level support fractions remain **`NOT_VERIFIED`** because the effects Parquets omit the required support flags.

## 6. Original model comparison

The saved original DML result is a descriptive historical reference. The original DML model includes periods from the later validation/holdout windows in its historical training sample. Therefore original-versus-experimental results are **`NOT_COMPARABLE`** as an independent out-of-time model-performance or causal-effect comparison. Agreement between those estimates would not establish causal validity.

## 7. Optimizer software, causal validity, and business readiness

These statuses must remain separate:

| Dimension | Status | Decision |
|---|---|---|
| Optimizer software | `PASS` | Source checks and behavior probes pass for context-specific DML effects, current-price identity, support rejection, inference blocking, cost validation, inventory caps, approved price bounds, and conservative sensitivity logic. |
| Causal validity | `NOT_ESTABLISHED` | Software tests do not validate exchangeability, absence of unmeasured confounding, model specification, or adequate local overlap. |
| Business recommendation readiness | `NOT_READY` | Real external unit cost, inventory, business rules, approval, and deployment governance are not verified. |

The corrected audit function reports the three statuses independently and keeps `profit_recommendation_ready=false`. No profit improvement, recommended price, or causal lift is claimed.

## 8. Preservation and integrity

- DP01–DP04 notebook SHA256 values match the historical preservation baseline.
- `DP05_successful_execution_snapshot_20261221.ipynb` remains preserved at its historical SHA256.
- The reproducible DP05 source notebook is a separate regenerated, unexecuted file and is not substituted for the execution snapshot.
- The DP05 source notebook and generator were intentionally updated to synchronize embedded robustness code, persist aggregate ATE results, and include row-level UPC/store/joint support flags in the saved effects.
- Experimental DML artifacts are designed to remain under `reports/causal_validation/audited_v2`; original DML model/encoder paths are read-only inputs and were not overwritten.
- No historical pre-Phase-6 SHA256 exists in the supplied baseline for the original DML model or encoder. Current hashes cannot be presented as historical-preservation proof.
- The current local project does not contain the Drive model/data binaries or the audited-v2 output folder. The 23 audited-v2 payload hashes/sizes were independently verified in Colab against the internal JSON manifest, but three payloads fail current semantic checks and the missing CSV prevents a complete PASS.

## 9. Final decision and Phase 7 boundary
### Phase 6.6 final closure record

The final hosted-Colab recovery execution verified:

- All 12 recovery code cells completed successfully.
- Training 364,863; validation 80,507; exploratory holdout 79,556.
- Complete positive-sales partition 524,926 rows.
- All four aggregate ATE/ATE interval combinations were available.
- Validation and holdout Parquets contain the nine required support columns.
- The internal JSON and CSV manifests contain the same 23 payload entries.
- The audited-v2 directory contains exactly 25 expected files.
- Independent final read-back: **25 PASS, 0 FAIL**.
- External verification CSV SHA256:
  `c910c087eacc2fe6d80940505f8535a0260f6e9c64616cf3a97e662905f19000`.
- External verification JSON SHA256:
  `ba3e1d2c2088fe05650e298c91b9e0b4b8d5b40db012c5aaf6573`.

The earlier 24/25 and 21/25 snapshots remain in the repository as historical failed
recovery evidence. They are not deleted or rewritten.

Phase 6 is now reproducibility-closed for the audited-v2 artifact set. Phase 7 may proceed
as a read-only analytical dashboard and scenario interface. No automatic price
recommendation, retailer write-back, causal-lift claim, or profit-lift claim is enabled.
