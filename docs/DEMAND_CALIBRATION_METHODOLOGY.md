# Demand Bias Diagnostics and Calibration Methodology

## Purpose and scope

`DP_04_Demand_Calibration.ipynb` diagnoses the original saved LightGBM model's
systematic demand bias using the existing `DP_03` test predictions, then runs a
separate leakage-safe calibration experiment. It does not modify or promote the
original model, retrain DML, estimate price effects, calculate policy lift, or
claim profit improvement.

The notebook generator is
[`scripts/generate_calibration_notebook.py`](../scripts/generate_calibration_notebook.py).
Reusable calibration functions and tests are in
[`ml/evaluation/demand_calibration.py`](../ml/evaluation/demand_calibration.py)
and [`tests/test_demand_calibration.py`](../tests/test_demand_calibration.py).

## Immutable inputs and outputs

The experiment reads the following existing Google Drive inputs:

- `artifacts/demand_model/lightgbm_demand.joblib`
- `artifacts/evaluation/feature_column_metadata.joblib`
- `artifacts/evaluation/demand_metrics.json`
- `metadata/preprocessing_configuration.joblib`
- `metadata/training_configuration.joblib`
- `datasets/processed/clean_product_store_week_panel.parquet`
- `reports/demand_backtesting/test_predictions.parquet`
- `reports/demand_backtesting/overall_metrics.json`

All new experiment outputs are written under
`MyDrive/Dynamic_Pricing_DP/reports/demand_calibration/`. The original model,
training reports, DML results, DP_01/DP_02/DP_03 notebook outputs, DP_03 test
predictions, and DP_03 metrics are read-only inputs.

The experiment verifies the saved DP_03 source-row identities, actual demand,
previous-week baseline, and test-row count against the reconstructed model-ready
sample before analysis. It also recomputes the saved DP_03 LightGBM and
previous-week metrics, then checks the original DP_01 MAE/RMSE/WAPE against the
saved training metrics within DP_03's recorded tolerances. It stops on a
mismatch.

## Original-model bias diagnosis

Residual is defined as `actual demand - predicted demand`; a positive residual
means underprediction. The report describes sample size, mean and median
residual, residual quantiles and extremes, underprediction share, total-demand
ratio, calibration slope/intercept, and accuracy metrics. It provides grouped
counts and bias diagnostics for category, store segment, store, UPC, week,
prediction decile, and actual-demand decile. Groups below 30 observations are
flagged as small.

Group differences, decile trends, and residual correlations are descriptive.
They do not identify a causal mechanism. A plausible retransformation issue is
that the original model minimizes error on `log1p(unit_sales)` and then uses
`expm1` without a smearing correction. Since the inverse is nonlinear,
back-transforming a log-scale prediction need not recover the original-scale
conditional mean. This is a hypothesis to investigate, not a proven cause;
heterogeneous residual variance, high-demand tails, omitted features, and
temporal or segment shifts may also contribute.

## Chronological calibration experiment

The saved chronology is required exactly:

| Role | Periods | Use |
|---|---:|---|
| Training | 1–108 | Fit the separate experimental LightGBM candidate only |
| Calibration coefficient fit | 109–119 | Fit early validation correction coefficients for method comparison |
| Calibration method selection | 120–131 | Select among identity, additive, and affine using validation only |
| Final calibration fit | 109–131 | Refit the selected form's coefficients on all validation observations |
| Test | 132–155 | One final, untouched evaluation only |

The candidate uses the saved feature order, categorical preprocessing, random
seed, and selected LightGBM hyperparameters (`n_estimators=500`,
`learning_rate=0.03`, `num_leaves=31`). Its training rows are periods 1–108
only. It is a separate experimental pipeline; the original saved model remains
untouched.

Three prespecified correction forms are compared:

- **Identity:** no correction (`intercept=0`, `slope=1`).
- **Additive:** a constant mean residual correction, with slope fixed at 1.
- **Affine:** an ordinary least-squares line mapping predicted demand to actual
  demand, with a nonnegative slope requirement.

Calibration fitting on periods 109–119 and method selection on periods 120–131
are kept separate to reduce selecting a method on the same observations used
to estimate its parameters. After selection, the chosen form is refitted using
all periods 109–131, then frozen before test evaluation. The selector requires
lower selection-period MAE than identity and RMSE no worse than identity;
otherwise it returns identity. Predictions are clipped at zero after
calibration.

Isotonic calibration is not included in this initial experiment. Although the
validation row count is large, it contains only 23 chronological periods and
the method-selection block only 12 periods. The experiment deliberately starts
with low-complexity, prespecified corrections rather than adding a flexible
nonparametric map without a separate temporal-validation design.

## Accuracy versus calibration

MAE, RMSE, WAPE, and median absolute error describe predictive error. Mean
prediction bias, residual median, actual-to-predicted total ratio, and the
calibration slope/intercept describe systematic agreement. A method that
reduces mean bias can still worsen individual prediction accuracy; therefore
the selection rule does not accept a calibration method solely because it
centers average residuals.

The descriptive calibration line is
`actual_demand = intercept + slope * predicted_demand`. Ideal values are
intercept 0 and slope 1. The actual-to-predicted total ratio is above 1 when
total demand is underpredicted.

## Feature-name warning audit

The original notebook output recorded the nonfatal scikit-learn warning
`X does not have valid feature names, but LGBMRegressor was fitted with feature
names`. The likely boundary is the fitted pipeline's transformed output passed
to the LightGBM estimator: the estimator recorded fitted feature names, while
the prediction-time transformed object may not carry matching names.

DP_04 inspects the fitted preprocessor's transformed feature names and the
LightGBM estimator's `feature_names_in_`. It constructs a transformed DataFrame
only if these names match exactly and tests whether direct estimator inference
is warning-free and numerically identical to normal pipeline inference. For
the original model, any candidate DataFrame path is additionally compared over
the full saved test feature set with both ordinary pipeline predictions and
the saved DP_03 predictions. The alternative is used only if those checks pass;
otherwise the normal pipeline path is retained. No warning is globally
suppressed and feature order is never changed.

## Historical DP_01 final report cell

The saved final-cell output contains the `Final report:` path, followed by the
report content read back from `DP_training_report.md`. This is evidence that
the file write and subsequent read completed in that saved execution. The
notebook also contains a generic Jupyter kernel-crash marker after that stream,
with no Python exception or actionable traceback. The saved output cannot
prove why the kernel crashed or independently confirm the file's current live
Drive state. The saved cell remains unexecuted in its metadata; removing only
the stale generic error output does not mark it as executed.

## Interpretation limits

The demand features include realized same-week price and promotion fields and
previous-week observed sales. This is a historical conditional prediction
evaluation, not necessarily an unconditional future forecast with all inputs
known ahead of time. Residual patterns do not prove causal explanations. No
DML causal claims, policy-lift claims, price recommendations, or profit
improvement claims are made. Test outcomes are never used by the calibration
fitter or method selector.

The selected candidate is reported as a separate research artifact only. It is
not automatically deployed or promoted and must not replace the DP_01 demand
model without a separately reviewed decision.

The notebook's post-evaluation retention flag is deliberately conservative:
the selected correction must be non-identity, improve the candidate's test
mean bias without worsening that candidate's identity MAE/RMSE, improve the
defined calibration checks (bias, slope, intercept, and total ratio) against
the original saved model, and be no worse than that original model on test MAE
and RMSE. This flag is a final research-retention decision after one untouched
test evaluation; it is not used to refit or reselect the calibration function.

## Outputs

- `demand_calibration_report.md`
- `validation_calibration_metrics.csv` and `.json`
- `test_comparison_metrics.csv` and `.json`
- `bias_diagnostics.csv`
- `test_prediction_decile_diagnostics.csv`
- `calibrated_test_predictions.parquet`
- `calibration_parameters.json`
- `bias_residual_distribution.json`
- `extreme_residuals.csv`
- `experimental_train_only_candidate.joblib`
- Diagnostic PNG plots