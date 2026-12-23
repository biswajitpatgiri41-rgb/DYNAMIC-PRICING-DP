# Model Methodology and Profit Optimization

## Data accounting

The source has 524,950 product-store-week transaction rows. The cleaned panel
retains all 5 zero-unit-sales rows, including their missing shelf prices. It
excludes 18 positive-sales rows with missing shelf price and 1 zero-price row,
leaving 524,931 panel rows with a unique product-store-week key.

Price-dependent log-demand models require positive sales and a valid positive
price. They therefore use 524,926 rows and report the 5 zero-sales rows as
excluded. The demand forecast uses a `log1p(unit_sales)` target, but the
zero-sales rows in this dataset have missing current price and cannot enter
that model without inventing a predictor.

## Baseline elasticity

The benchmark fits log unit sales against log shelf price and observed controls,
with store-clustered coefficient uncertainty. The validated run estimated a
price coefficient of approximately -1.411 using 524,926 positive-sales rows.
It is an observational association, not proof of a causal response. The
high-dimensional omnibus joint test is not used because its cluster covariance
constraints can be rank-deficient.

## Double Machine Learning

The continuous-treatment LinearDML uses log price and log positive sales,
LightGBM nuisance models, five-fold GroupKFold cross-fitting grouped by week,
and two effect modifiers: product category and store segment. The final-stage
design is screened after adding its intercept; rank deficiency and
underdetermined-inference warnings stop publication of an interval.

The saved DML training design uses the full historical modeling sample and
week-grouped cross-fitting; it is not a chronological holdout. Therefore the
saved DML artifact has no out-of-time causal validation on the LightGBM test
period. The LightGBM historical backtest does not apply DML or empirically
validate counterfactual price effects.

The validated run used 524,926 rows. The final design had rank 7 of 7, condition
number about 7.29, and no captured inference warnings. Its average estimated
elasticity was about -1.373, with a 95% `ate_interval` of
[-1.466, -1.279]. One-percent price support was checked against observed
treatment support. This estimate remains subject to conditional exchangeability,
overlap, nuisance-model, and unobserved-confounding limitations.

The synthetic confounding check used a known elasticity of -1.25. DML estimated
about -1.259 while naive regression estimated about -0.172. This checks code
behavior on the synthetic process; it does not establish real-world causal
validity.

## Demand forecast

The LightGBM model predicts `log1p(unit_sales)` using a chronological
train/validation/test split. The validated test metrics were MAE 5.883,
RMSE 12.980, and WAPE 31.13%. The zero-sales observations could not enter that
model because their price/features were missing. These metrics measure
historical prediction, not causal response to a price intervention.

The saved `demand_metrics.json` records the actual period lists and metrics;
`training_configuration.joblib` records chronological split fractions. The
backtesting notebook verifies both artifacts against the reconstructed
model-ready periods rather than hardcoding period boundaries. It uses the
saved model without fitting it, applies the training-time `expm1` inverse with
zero clipping, and compares with actual previous-week sales. See
[BACKTESTING_METHODOLOGY.md](BACKTESTING_METHODOLOGY.md) for row eligibility,
metrics, diagnostics, and output details.

Because predictors include realized same-week price and promotion fields as
well as a rolling previous-week-sales lag, this is a historical conditional
demand evaluation. It is not necessarily an unconditional forecast made before
all predictor values were known. The evaluation does not estimate realized
incremental profit or policy lift.

The original demand model is fitted to `log1p(unit_sales)` and inverted using
`expm1` with zero clipping. No smearing or retransformation correction is saved
in the original pipeline. The nonlinear inverse may contribute to a difference
between a log-scale fitted prediction and the original-scale conditional mean;
whether that explains observed test underprediction is a hypothesis, not a
proven finding. The separate Phase 5 experiment tests simple validation-fitted
corrections without modifying the original model. See
[`DEMAND_CALIBRATION_METHODOLOGY.md`](DEMAND_CALIBRATION_METHODOLOGY.md).

## Hybrid causal profit optimizer

The optimization workflow first predicts baseline demand from the saved
LightGBM pipeline at the selected row's current observed price. The model
predicts `log1p(unit_sales)`; the forecast is inverted with `expm1` and clipped
at zero. No validation-derived smearing correction is saved, so the inverse
transformation may have retransformation bias.

For each supplied candidate, the saved modifier encoder transforms the
selected `CATEGORY` and `SEG_VALUE_NAME` in the exact metadata order. LinearDML
estimates a conditional change in log demand from current log price to
candidate log price. Counterfactual demand is baseline demand multiplied by
the exponential of that estimated effect. This is distinct from directly
predicting demand at each candidate price with LightGBM.

DML effect intervals produce demand sensitivity ranges with baseline demand
held fixed. They do not include LightGBM forecast uncertainty or form complete
prediction intervals. The optimizer returns no causal recommendation when
inference metadata or conditional intervals are invalid. The forecast-only
`optimize_gross_profit` API remains available for explicitly predictive
baselines; use `optimize_causal_gross_profit` for the hybrid workflow.

The result remains observational and depends on identification assumptions,
including conditional exchangeability and adequate overlap. Product/store
price support is checked locally; global DML treatment support does not prove
local overlap. Unit cost, inventory, and operating constraints are not learned
from the dataset.

## Demand calibration status

The underprediction diagnosis and calibration experiment are separate from the
saved LightGBM pipeline. The Phase 5 experiment fits a distinct candidate on
periods 1–108, reserves periods 109–131 for validation calibration, and keeps
periods 132–155 untouched for test evaluation. Identity, additive residual,
and affine corrections are considered. Calibration selection never uses test
period outcomes. The original saved model remains the benchmark and is not
modified or replaced. Any accepted experimental candidate is retained only in
`MyDrive/Dynamic_Pricing_DP/reports/demand_calibration/` and has no production
promotion status.

## Causal validation lineage

The saved DML treatment is `log(PRICE)` and its outcome is `log(UNITS)` for
positive-sales rows. Controls are `BASE_PRICE`, `FEATURE`, `DISPLAY`,
`TPR_ONLY`, `week_number`, `month`, and `year`. Effect modifiers are
`CATEGORY` and `SEG_VALUE_NAME`. Nuisance models are LightGBM and cross-fitting
uses five-fold `GroupKFold` grouped by `time_period_index`.

DP05 creates only a separate experimental DML on periods 0–108. Validation
periods 109–131 and exploratory holdout periods 132–155 are not used for
training. The holdout is an exploratory temporal holdout for this separate
causal investigation, not an untouched project-wide test set.

Support fractions, interval availability, rank diagnostics, and effect stability
are evidence for readiness analysis only. They do not establish conditional
exchangeability, common support, or causal truth. Positive-sales selection and
unobserved confounding remain limitations.
