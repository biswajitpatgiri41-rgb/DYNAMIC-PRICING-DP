# Causal Elasticity Validation Methodology

## Scope

DP05 is a separate causal-robustness investigation for the saved EconML
`LinearDML` price-elasticity model. It does not retrain or replace the original
DML artifact and does not calculate policy lift or profit.

The output directory is
`MyDrive/Dynamic_Pricing_DP/reports/causal_validation/`. Original DP01-DP04
notebooks, reports, and model artifacts are read-only inputs.

## Training lineage

The original implementation uses:

- Treatment: `log_shelf_price = log(PRICE)`
- Outcome: `log_positive_unit_sales = log(UNITS)`
- Eligible rows: positive unit sales
- Controls: `BASE_PRICE`, `FEATURE`, `DISPLAY`, `TPR_ONLY`, `week_number`,
  `month`, and `year`
- Effect modifiers: `CATEGORY` and `SEG_VALUE_NAME`
- Outcome nuisance model: LightGBM
- Treatment nuisance model: LightGBM
- Nuisance hyperparameters: 200 estimators, learning rate 0.05, 31 leaves
- Final model: continuous-treatment EconML `LinearDML`
- Cross-fitting: 5-fold `GroupKFold` grouped by `time_period_index`

The original model was fitted across the historical modeling sample using
week-grouped cross-fitting. It is not a chronological out-of-time DML model.

The experimental model fits the same specification on periods 0-108 only.
Periods 109-131 are validation and periods 132-155 are an exploratory temporal
holdout. Validation and holdout periods never enter nuisance-model fitting.

## Estimand and transformations

The DML treatment and outcome are log-log. For a one-percent price change:

`T1 = T0 + log(1.01)`

For a five-percent price change:

`T1 = T0 + log(1.05)`

The predicted conditional change in log demand is divided by the log-price
change to produce an elasticity-related point estimate. EconML effect intervals
are converted to elasticity intervals only when the interval API returns finite,
ordered bounds.

These are observational conditional estimates. They require conditional
exchangeability, adequate overlap, correct nuisance specification, and stable
positive-sales support.

## Support and selection

Positive unit-sales observations exclude all zero-sales rows from DML fitting.
This means the model does not estimate the complete demand response for the
selected population. Missing or nonpositive treatment values are excluded.

The report measures overall treatment quantiles, 1%/5% counterfactual support,
common support against the training price distribution, distribution shifts,
group support for category, segment, UPC, store, and UPC-store combinations,
and sparse groups using a minimum observation rule.

Support fractions and range checks are screening diagnostics, not formal overlap
proof or causal identification.

## Effect stability and robustness

Experimental effects are summarized by validation and holdout period,
category, store segment, price band, and week. Genuine intervals are reported
only where the fitted EconML API provides finite ordered bounds. Missing
interval APIs remain unavailable; they are never fabricated.

Robustness results compare the original specification and sample restrictions.
Agreement between observational models is not evidence that the estimate is
causal. A preferred sign or magnitude is not used to choose a specification.

## Optimizer readiness

DP02 combines a LightGBM predictive baseline with the DML effect. The
readiness report checks:

- Correct context-specific `effect()` use
- Current-price zero-effect identity
- Support rejection for out-of-range candidates
- Invalid interval and rank handling
- External unit-cost requirements
- Optional inventory capping
- Lower-bound conservative decision handling

Passing these software checks does not establish causal validity.

## Audited-v2 corrections

The audited-v2 workflow reconstructs support with grouped pandas
aggregation and maps support flags to individual validation and holdout rows.
Current prices and candidate prices are both required inside training
UPC-store support for a 1% or 5% scenario. These diagnostics remain observed-
range screens, not formal overlap or causal-identification tests.

Effect reporting separates:

- log-demand effect;
- finite percentage demand response, `100*(exp(effect)-1)`; and
- elasticity, `effect/log(candidate/current)`.

Per-row EconML effect intervals remain individual conditional-effect intervals.
Aggregate ATE intervals are reported separately only when EconML provides
`ate_interval()` and returns finite ordered bounds.

Robustness output is divided into full-population and common-restricted-
population tables. The original DML comparison is descriptive and marked
`NOT_COMPARABLE` because the original model used historical periods including
the validation and holdout windows.

## Interpretation

The existing periods 132-155 are an exploratory temporal holdout for this
independent DML investigation, not a completely untouched project-wide test set.
The holdout does not select specifications.

No causal accuracy, realized profit, policy lift, or price recommendation is
calculated. Unit cost, margins, and inventory are not inferred. Unobserved
confounding and positive-sales selection remain major limitations.
