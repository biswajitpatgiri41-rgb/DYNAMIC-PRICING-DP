# Constraint-Aware Causal Profit Optimization

## Estimation pipeline

Before a scenario is configured, the notebook displays up to 25 UPC/store pairs
from the loaded panel. A pair is listed only when its latest positive-price row
has every saved demand feature and it has at least 12 historical positive-price
observations. The 12-row threshold matches the optimizer's sparse-history flag;
it is a screening threshold, not evidence of causal overlap. Missing or
ineligible selections and missing business inputs leave the scenario disabled
and skip optimization, plot, CSV, and report cells without a traceback.

The optimizer combines the saved LightGBM demand forecast with the saved
EconML `LinearDML` model:

1. Select the most recent product/store row with all saved demand features and
   an observed positive price.
2. Predict baseline demand at that row's current observed price. LightGBM
   predicts `log1p(unit_sales)`; the workflow applies `expm1` and clips demand
   below zero to zero.
3. Normalize the selected `CATEGORY` and `SEG_VALUE_NAME` values using the
   training-time missing-category convention and transform them with the saved
   modifier encoder, in the order stored in feature metadata.
4. For each candidate, estimate
   `DML.effect(X, T0=log(current_price), T1=log(candidate_price))`.
   Non-price context remains fixed. No global average elasticity is substituted
   for this context-specific effect.
5. Estimate candidate demand as
   `baseline_demand * exp(DML_log_demand_effect)`.
6. Apply support and business constraints, then maximize gross profit over
   feasible candidates.

The treatment and outcome in the trained DML model are log price and log
positive unit sales, respectively. The saved demand model is a separate
predictive model with a `log1p(unit_sales)` target. Their transformations and
roles are not interchangeable.

## Baseline and retransformation

The baseline forecast uses the actual observed current price and current
non-price features, including the same calendar and consecutive-week lag
features as training. Direct LightGBM predictions at candidate prices are not
used as causal counterfactuals.

The training artifacts do not contain validation residuals or a validated
smearing factor for the final demand model. The optimizer therefore uses the
unadjusted `expm1` inversion and reports the possibility of retransformation
bias. It does not silently alter the existing evaluation metrics.

## Conditional effect uncertainty

The optimizer calls the DML `effect_interval` for each candidate and transforms
its endpoints into lower and upper demand sensitivity estimates while holding
baseline demand fixed. Profit sensitivity applies the same unit-cost and
inventory calculations to those demand values. These ranges reflect DML
conditional-effect uncertainty only; they exclude LightGBM forecast
uncertainty, residual demand variation, and other commercial risks.

An optional `conservative_lower_bound` decision rule chooses the candidate with
the greatest lower-bound gross-profit sensitivity. This is a conservative
scenario rule, not a guarantee or full confidence interval for profit. If
training metadata reports rank deficiency or invalid/underdetermined inference,
or if required conditional intervals are unavailable, the optimizer returns
no causal recommendation.

## Price support and overlap

The notebook reports the selected product/store's positive-price observation
count, unique prices, minimum, maximum, and 5th, 25th, 50th, 75th, and 95th
percentiles. It also checks the observed current price and every candidate.
Candidates outside the observed product/store minimum-to-maximum range are
rejected before DML candidate effects are evaluated.

For a local support diagnostic, a candidate must have at least three historical
price observations within 5% of its price. Product/store histories under 12
observations are flagged as sparse. Prices outside the local 5th-to-95th
percentile range are flagged as tail-region candidates. These are explicit
screening heuristics, not formal overlap tests and not proof of local causal
identification. The training model's global treatment support cannot establish
product/store-level positivity.

## Business constraints and accounting

Unit cost is required and must be finite and nonnegative. It is not present in
the Dunnhumby source, and the optimizer never estimates it from selling price
or base price. The notebook requires candidate prices to be numeric, unique,
positive, and within the selected UPC/store's observed historical price range.
Candidate prices can also be restricted by optional approved minimum/maximum
prices and an optional minimum gross-margin rate:

`gross_margin_rate = (price - unit_cost) / price`

Inventory is optional and must be a finite nonnegative unit quantity. If it is
provided, fulfilled demand is capped at inventory. If it is absent, results
are explicitly unconstrained by stock.

For each feasible candidate:

- `revenue = price * fulfilled_units`
- `gross_profit = (price - unit_cost) * fulfilled_units`

Current-price profit is calculated from baseline demand at the observed
current price. The report includes recommended-versus-current differences. A
percentage difference is omitted when current gross profit is not positive.
No candidate satisfying support, business, and inference gates means no
recommendation; the optimizer does not choose an invalid candidate.

## Limitations

The DML estimate is based on observational positive-sales data. Conditional
exchangeability, correct nuisance estimation, and adequate overlap are
assumptions, not established facts. Selection into positive sales may be
non-random, unobserved confounding may remain, and local product/store price
histories may be sparse. Demand changes are model-based counterfactual
scenarios rather than experimentally identified effects.

## Phase 5 and Phase 6 validation status

DP04 tested a validation-only calibration correction but did not select a
correction for deployment. DP05 separately investigates the original DML
model's temporal stability and the optimizer's readiness. A passed optimizer
readiness audit confirms software safety, support gates, and unit-cost handling;
it does not prove identification or causal validity.

The experimental DML is not promoted or used by DP02. It is saved only under
`MyDrive/Dynamic_Pricing_DP/reports/causal_validation/`. DP02 requires real
externally supplied unit cost, inventory, and candidate prices before any
recommendation can be generated.

Gross profit excludes fixed and operating costs, consumer response beyond the
model, future market shifts, and stockout costs when inventory is not supplied.
The result is the best price in an explicitly supplied finite candidate grid,
not a continuous global optimum or an automated pricing policy. The notebook
requires explicit user inputs and writes its report only after a real
scenario executes. Synthetic unit-test outputs are never presented as retail
results.
