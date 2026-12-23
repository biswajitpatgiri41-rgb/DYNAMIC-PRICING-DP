# Phase 7 Application Handoff

## 1. Phase boundary and decision

Phase 7 may begin as an **analytical application and controlled scenario dashboard**. It is not authorization to deploy automatic pricing recommendations, write prices back to a retailer system, or claim causal/profit lift.

The current audited state is deliberately split into three statuses:

| Dimension | Status | Meaning |
|---|---|---|
| Optimizer software | `PASS` | Source checks and isolated behavior probes pass. |
| Causal validity | `NOT_ESTABLISHED` | Observational assumptions, unmeasured confounding, positive-sales selection, and local overlap remain unresolved. |
| Business recommendation readiness | `NOT_READY` | Real unit cost, inventory, price restrictions, and business approval inputs are not part of the research artifacts. |

`profit_recommendation_ready` must remain `false` in every application environment.

**Artifact-integrity gate: `PASS — Phase 6.6 recovery closed`.** The final
hosted-Colab read-back verified 25/25 audited-v2 files with 23/23 payload
artifacts passing independent verification. Aggregate ATE/ATE intervals,
row-level support flags, and both internal manifests were restored. The earlier
24/25 and 21/25 failed read-backs remain preserved as historical evidence.

## 2. Existing model and metadata contracts

The following are the intended Google Drive artifacts referenced by the current notebooks. They remain **absent from the local VS Code project**. The audited-v2 payload hashes were checked in Colab, but its semantic contract is incomplete as noted above; Phase 7 must verify all required artifact fields, versions, and load interfaces before implementation is connected to them.

| Artifact | Drive-relative path | Intended use |
|---|---|---|
| LightGBM demand model | `artifacts/demand_model/lightgbm_demand.joblib` | Forecast baseline demand at the observed current-price context. |
| Original DML model | `artifacts/causal_model/linear_dml.joblib` | Historical reference only; not an independent benchmark for the time-held-out experiment. |
| Original DML effect-modifier encoder | `artifacts/causal_model/dml_effect_modifier_encoder.joblib` | Encoder paired with the original DML artifact. |
| Feature metadata | `artifacts/evaluation/feature_column_metadata.joblib` | Exact saved feature contract and feature order. |
| Preprocessing configuration | `metadata/preprocessing_configuration.joblib` | Source-column mapping and transformations. |
| Historical DML results | `artifacts/evaluation/dml_elasticity_results.json` | Descriptive original-model results and provenance. |
| Experimental audited-v2 DML | `reports/causal_validation/audited_v2/experimental_linear_dml.joblib` | Experimental research-only causal-effect analysis. |
| Experimental modifier encoder | `reports/causal_validation/audited_v2/experimental_modifier_encoder.joblib` | Encoder paired only with the experimental DML artifact. |

**Pairing rules:** the original DML model must use its original encoder; the experimental DML model must use its experimental encoder. The two model/encoder pairs are not interchangeable. Do not replace, overwrite, or silently alias the original artifacts. Record SHA256, file size, Python/library versions, training lineage, and load-interface checks in an immutable model registry entry before enabling any model endpoint.

## 3. Data and feature contract

The application should consume a read-only, versioned panel and use the same source-column mapping and saved feature ordering as the training notebooks.

Expected inputs include:

- Product/store identity: `UPC`, `STORE_NUM`.
- Price context: current observed `PRICE`, `BASE_PRICE`, and the saved price-column mapping.
- Commercial controls: `FEATURE`, `DISPLAY`, and `TPR_ONLY` where required by the saved model contract.
- Calendar context: `week_number`, `month`, `year`, and `time_period_index`.
- Demand history: the exact gap-aware previous-week sales feature and any other saved lag/calendar fields.
- Effect modifiers for DML: `CATEGORY`, `SEG_VALUE_NAME`.

A request with a missing, misordered, malformed, stale, or unsupported required feature must be rejected with a clear validation reason. The application must not fabricate a lag across a missing week or infer a missing feature from product/store averages without a separately evaluated transformation policy.

The research DML sample is restricted to positive unit sales and finite positive prices. Predictions for zero-sales, missing-price, or otherwise excluded observations are outside the current causal experiment's validated population and must be clearly labelled or rejected.

## 4. Distinguish demand forecasting from causal elasticity

These are separate model services and separate dashboard concepts:

**Demand forecast (LightGBM).** Predicts the demand outcome under the supplied feature context. It is a predictive model, not a causal price-response model. Its training target and inverse transformation must follow the saved training metadata.

**Causal-effect analysis (LinearDML).** Estimates a conditional change in log positive-sales outcome under a specified change in log price, conditional on effect modifiers and observational identification assumptions. It does not prove the effect is causal merely because the software returns an estimate.

For log-demand effect (\tau) and a relative price change (p):

- Finite demand response: (100\,[\exp(\tau)-1]\).
- Elasticity: (\tau / \log(1+p)\), where (p=0.01) for a 1% change and (p=0.05) for a 5% change.

These quantities are not interchangeable. The application must label the size of the price contrast, population, model version, support status, and whether the number is an individual CATE, an aggregate ATE, or a descriptive summary.

An individual `effect_interval()` is a conditional-effect interval. It must not be displayed as an aggregate confidence interval. Aggregate uncertainty must come from a valid `ate_interval()` for the same partition and price contrast; unavailable inference must stay `NOT_AVAILABLE`.

## 5. Business inputs required before a pricing scenario

The research dataset does not provide reliable unit manufacturing cost or inventory. These are external, authorized business inputs and must be provided by an approved workflow or a connected source:

- Unit cost for the product/store and effective date.
- Available inventory or a clearly declared unconstrained-stock assumption.
- Approved minimum and maximum prices.
- Minimum gross-margin requirement.
- Candidate price grid and currency/rounding policy.
- Any legal, contractual, customer-protection, promotional, or retailer policy constraints.
- Decision owner, approval timestamp, and effective period.

Never infer unit cost from `PRICE` or `BASE_PRICE`. Reject missing, negative, non-finite, stale, or conflicting business inputs. Record their source and effective dates with every scenario run.

## 6. Proposed modular architecture

Keep the first implementation modular and platform-neutral:

1. **Read-only data access** — versioned panel snapshots, schema checks, and source adapters. No write-back to retailer prices.
2. **Artifact registry** — artifact loading, model/encoder pairing, SHA256 validation, dependency compatibility, and immutable version metadata.
3. **Feature and inference service** — exact feature contract, LightGBM demand prediction, and forecast diagnostics.
4. **Causal research service** — separate original and experimental DML interfaces; 1%/5% effects, CATE/ATE distinction, finite response, elasticity, and inference status.
5. **Support and safety service** — current/counterfactual price support at UPC, store, and joint UPC–store levels; sparse-history/price-variation flags; rank and inference checks; approved business constraints.
6. **Scenario calculation service** — finite-grid simulations only, with explicit external business inputs. A scenario is an analytical comparison, not an instruction to change a live price.
7. **API/backend** — authenticated read-only forecast/research endpoints and auditable scenario submissions. Do not expose unrestricted filesystem access or model paths.
8. **Dashboard/frontend** — forecast history, causal estimates, finite response, uncertainty, local support, model lineage, and blocked/conditional statuses.
9. **Audit log** — append-only run records containing request ID, user/role, data version, feature snapshot hash, model and encoder hashes, business-input provenance, candidate grid, output, warnings, and decision reason.

### Suggested read-only API surface

| Endpoint | Purpose | Phase 7 guard |
|---|---|---|
| `GET /health` | Service and dependency health. | No model result implied. |
| `GET /models` | Available model versions, hashes, and approval labels. | Experimental models visibly labelled. |
| `POST /forecast` | Demand forecast at supplied observed context. | Prediction only; no causal or profit claim. |
| `POST /research/effect` | Experimental DML effect for a specified contrast. | Require support and expose causal limitations/inference status. |
| `POST /scenarios` | Evaluate a finite candidate grid with external business inputs. | Scenario-only; recommendation field disabled while not ready. |
| `GET /runs/{run_id}` | Read-only retrieval of an audited run. | Immutable record; role-checked access. |

## 7. Safety and governance gates

Before returning any scenario:

- Validate the current price against the selected product/store history.
- Check local support for current and counterfactual prices separately at UPC, store, and joint UPC–store level.
- Block sparse histories and insufficient price variation.
- Reject candidates outside observed local price bounds and approved business bounds.
- Preserve the current-price identity as the baseline.
- Require finite, ordered inference bounds where the chosen decision rule requires them.
- Block rank-deficient or explicitly invalid DML inference.
- Require externally supplied unit cost; apply inventory and margin rules when supplied.
- Clearly state that effect intervals exclude baseline forecast uncertainty and other business uncertainty.
- Never convert missing or invalid estimates to zero.
- Never set `profit_recommendation_ready=true` without a separately authorized research and business review.

No endpoint in the first Phase 7 release should write a price, schedule a price change, or make a claim of profit improvement.

## 8. Dashboard outputs

The first dashboard can display:

- Demand forecast at the observed current-price context and historical actual-vs-predicted diagnostics.
- Experimental 1% and 5% conditional effects, finite responses, and elasticities.
- Aggregate ATE intervals only when the actual `ate_interval()` result is finite, ordered, and tied to the exact partition and contrast.
- UPC/store/joint support counts, support fractions, missing groups, sparse groups, and insufficient price variation.
- Full-population and like-for-like restricted robustness comparisons as separate populations.
- Model/data hashes, training periods, validation/holdout periods, row counts, and audit timestamp.
- A clear banner that causal validity is not established and business recommendations are disabled.

Unsupported candidates should be visible as blocked with their reasons, not silently omitted or scored as zero.

## 9. Deployment and free-tier constraints

Do not select a hosting vendor during the architecture handoff. Start with a local, reproducible application using read-only model artifacts and a small sample dataset. When choosing a free deployment tier, verify its current limits for artifact/bundle size, memory, CPU time, cold starts, persistent storage, request duration, scheduled jobs, and network egress.

A serverless function may reload model files frequently and may not be suitable for memory-heavy inference. A static frontend alone cannot securely host private model binaries or API secrets. Keep the frontend, API, and artifact storage separable so a low-cost or free host can be selected only after a measured prototype and current quota review. Do not depend on a free tier for a service-level guarantee.

## 10. Phase 7 implementation sequence

1. Verify the Drive artifact inventory, checksums, model types, and feature metadata.
2. Build the read-only artifact registry and feature-schema validator.
3. Implement the LightGBM forecast endpoint and compare against the existing backtesting notebook.
4. Add a research-only DML endpoint using an explicitly selected model/encoder pair.
5. Add support, inference, and business-input validation gates.
6. Add finite-grid scenario analysis without price write-back or live recommendations.
7. Build the dashboard and immutable run audit.
8. Complete security, load, model-compatibility, and domain/business-owner review before any broader pilot.

## 11. Explicitly out of scope / held back

- Automated price changes or retailer-system write-back.
- Production pricing recommendations or profit-lift claims.
- Use of the experimental DML artifact as a proven causal model.
- Cross-pairing the original and experimental encoders/models.
- Causal inference for observations excluded by the positive-sales DML sample.
- Unsupported or extrapolated product/store price candidates.
- Deployment commitments based on unverified free-tier quotas.

**Handoff decision:** Phase 7 analytical dashboard development may start after the required Drive artifacts and data contracts are verified. Production recommendation capability remains disabled.
