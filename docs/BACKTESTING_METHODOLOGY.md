# Historical Demand Backtesting Methodology

## Purpose and scope

`DP_03_Demand_Backtesting.ipynb` evaluates the existing saved LightGBM demand
pipeline on the chronological test periods recorded by the training run. It
does not retrain LightGBM or DML, estimate a causal price effect, run the
profit optimizer, or calculate policy lift. It loads the real clean panel and
saved artifacts from Google Drive and writes results only to
`MyDrive/Dynamic_Pricing_DP/reports/demand_backtesting/`.

The saved training report lists LightGBM test MAE 5.883, RMSE 12.980, and WAPE
31.13%. The saved `demand_metrics.json` is the authoritative source for the
full-precision values and train/validation/test period lists.

## Reconstructing the model-ready panel

The evaluator uses `preprocessing_configuration.joblib` for product, store,
week, sales, and price columns, and `feature_column_metadata.joblib` for the
exact ordered demand feature list. It does not substitute a new feature
definition.

The saved clean panel is copied and its mapped week is parsed as a date.
Product/store identifiers are normalized to strings as in training.
`time_period_index` is reconstructed from sorted unique observed panel weeks
when it is not present in the clean panel. ISO week, month, and year are
recreated using the training expressions.

Rows are sorted by product, store, and date. The previous row's sales and price
are used as lags only when the row's saved/reconstructed period index differs
from the previous row's index by exactly one. A missing product/store
observation in an intervening observed panel period therefore yields missing
lag values instead of carrying stale demand forward.

The model-ready sample follows training: rows require `lag_unit_sales` and
complete, finite saved model features after replacing infinities with missing
values. Invalid target values in otherwise eligible rows are reported as an
error rather than silently removed. The saved demand feature order is checked
before prediction.

## Chronological test-period isolation

`training_configuration.joblib` supplies the saved split type and fractions.
`demand_metrics.json` supplies the explicit train, validation, and test period
lists. The evaluator derives the eligible observed periods, recreates the
chronological boundaries from the saved fractions, and requires exact
agreement with the saved lists. It also checks that the lists are disjoint,
cover the model-ready periods, and that test periods follow train and
validation periods. A mismatch stops the evaluation rather than silently
choosing new boundaries.

The saved LightGBM pipeline is loaded and called with the test features only.
It is not fitted. Predictions are inverted with
`np.maximum(np.expm1(model.predict(X_test)), 0)`, matching the training
pipeline. Actuals, predictions, and the previous-week baseline retain the same
source-row identity and are checked for alignment.

## Baseline and metrics

The naive baseline is actual `lag_unit_sales` from the preceding consecutive
observed product/store period. The baseline uses no fitted model.

Overall, group, weekly, and calibration summaries include MAE, RMSE, WAPE,
mean prediction bias (`prediction - actual`), median absolute error, and
observation counts where applicable. WAPE is undefined and reported as
unavailable when total absolute actual demand is zero. Non-finite model
predictions are retained in the prediction output, counted explicitly, and
excluded from finite-prediction metric calculations with their count reported.
Missing category values are assigned an explicit missing group. Group results
with fewer than 30 evaluated rows are flagged as small and are descriptive,
not statistically reliable.

The evaluation compares reconstructed LightGBM metrics with the saved
full-precision metrics using fixed tolerances: 0.01 MAE units, 0.02 RMSE units,
and 0.001 absolute WAPE. Both observed and saved values are reported. The
evaluator never adjusts predictions or metrics to force agreement; a mismatch
requires investigation of row filters, feature order, period masks, and model
versions.

## Interpretation limits

The LightGBM predictors include realized same-week `PRICE`, `BASE_PRICE`,
`FEATURE`, `DISPLAY`, and `TPR_ONLY`, plus previous-week observed sales and
calendar fields. Thus this backtest is a **historical conditional demand
evaluation using realized current-week pricing/promotion features and rolling
one-step lag information**. It is not an unconditional future forecast in
which all predictors were necessarily known in advance.

The saved `LinearDML` model used five-fold `GroupKFold` cross-fitting grouped
by `time_period_index`, not a chronological holdout, and its training data
covers the historical period. No out-of-time causal validation is claimed for
that model. This LightGBM evaluation does not empirically validate DML
counterfactual price effects. It does not estimate real-world policy lift,
incremental profit, or a price recommendation.

Predictive demand evaluation, historical conditional prediction, causal
estimation, and counterfactual scenario optimization answer different
questions. Observed unit sales are not observed profit: actual profit requires
cost and accounting data. Hypothetical optimized profit is a separate
model-based scenario and is not calculated by this backtest.

## Diagnostics and outputs

The notebook plots actual versus predicted demand, residual distribution,
residuals versus predictions, weekly MAE/WAPE, category performance,
store-segment performance, demand by prediction decile, and LightGBM versus
previous-week baseline metrics. Every chart uses actual test-period outputs.

The new Drive output directory contains:

- `demand_backtesting_report.md`
- `overall_metrics.json`
- `group_metrics.csv`
- `weekly_metrics.csv`
- `prediction_calibration.csv`
- `test_predictions.parquet`
- Diagnostic PNG files

The original training metrics, reports, model artifacts, causal results, and
DP_01/DP_02 notebooks are not output destinations of this workflow.

## Bias and calibration diagnostic follow-up

DP_04 extends the predictive backtest without changing its original benchmark.
The saved DP_03 test predictions are treated as immutable evidence for bias
diagnosis. Residuals use `actual_demand - predicted_demand`, so a positive
residual is underprediction.

Calibration distinguishes predictive accuracy from systematic agreement.
MAE, RMSE, and WAPE measure error magnitude; calibration slope, intercept,
mean bias, and actual-to-predicted totals describe systematic calibration.
No test-set result is used to fit or choose a calibration function.

The experimental candidate recreates the saved feature pipeline and selected
LightGBM hyperparameters but fits periods 1–108 only. Validation periods
109–131 are the only outcomes available for calibration fitting and method
selection. Test periods 132–155 remain untouched until the chosen method is
frozen. The original saved model and previous-week baseline are never retrained
or overwritten.

The follow-on Phase 5 calibration experiment reads the saved
`test_predictions.parquet` and `overall_metrics.json` without changing them.
Its separate candidate and validation-fitted correction are documented in
[`DEMAND_CALIBRATION_METHODOLOGY.md`](DEMAND_CALIBRATION_METHODOLOGY.md); it
writes only to `reports/demand_calibration/` on Google Drive.
