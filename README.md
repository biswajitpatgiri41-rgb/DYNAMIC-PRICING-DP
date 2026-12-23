# Dynamic Pricing - DP

## Objective

Dynamic Pricing - DP is a causal and predictive machine-learning project for estimating the effect of retail price changes on demand. The project uses the Dunnhumby "Breakfast at the Frat" retail dataset and distinguishes:

- **Causal elasticity estimation:** the estimated relationship between price and demand under explicit econometric assumptions.
- **Demand forecasting:** the expected unit sales for operational planning.
- **Synthetic validation:** a controlled dataset used to verify that the causal methodology behaves as intended.

The primary notebook is [DP_01_Model_Training.ipynb](notebooks/DP_01_Model_Training.ipynb). It is designed for a remote Google Colab hosted runtime and writes data and artifacts to Google Drive.

## Project structure

```text
DYNAMIC_PRICING_DP/
├── notebooks/       Jupyter notebooks
├── ml/              Reusable modeling and optimization code
├── data/            Local metadata and small non-sensitive files only
├── artifacts/       Local exports and serialization indexes
├── models/          Local model metadata
├── reports/         Local report exports
├── docs/            Data dictionary and project documentation
├── scripts/         Reusable setup and generation utilities
├── tests/           Focused model and optimizer tests
├── requirements.txt Python dependencies
└── .gitignore       Excludes raw data and large model artifacts
```

Raw datasets, extracted datasets, processed datasets, trained models, and training reports remain in Google Drive under `MyDrive/Dynamic_Pricing_DP/`. Do not commit those files to GitHub.

## Economic framing

Price elasticity in a log-log model is the approximate percentage change in quantity demanded associated with a 1 percent change in price:

`log(Q) = alpha + beta * log(P) + controls + error`

For a constant elasticity model, `beta` is the price elasticity. Ordinary regression is only a benchmark because observed prices may be affected by promotions, stock decisions, seasonality, and unobserved business conditions.

The notebook begins with baseline regression, then uses EconML Double Machine Learning (DML) with cross-fitting. DML can address observed confounding but cannot remove unmeasured confounding. It requires overlap, conditional exchangeability, correct nuisance-model specification, and stable treatment variation.

## Google Colab workflow

1. Open [notebooks/DP_01_Model_Training.ipynb](notebooks/DP_01_Model_Training.ipynb).
2. In the VS Code kernel picker, select **Colab → Auto Connect**.
3. Authenticate through the VS Code Google Colab interface.
4. Confirm that the notebook reports `google.colab` and the remote runtime context before continuing.
5. Run the Drive setup cell and authorize Google Drive.
6. Continue with data acquisition; do not run the training sections without a usable remote dataset.

The Colab Google and Jupyter extensions are already installed in this VS Code environment.

## Official dataset

The source is the official Dunnhumby Source Files portal:

- Portal: https://www.dunnhumby.com/source-files/
- Dataset: Breakfast at the Frat
- Direct official asset discovered on the portal: `dunnhumby_Breakfast-at-the-Frat.zip`
- Official asset size reported by the portal page: 30,714,553 bytes

The acquisition cell is resumable and validates downloaded files. Because the dataset is hosted through a gated form and access can change, the notebook does not claim a link is usable unless the download completes successfully. If access requires manual download, it provides the exact portal and upload location.

## Notebook sections

The training notebook covers:

- Project and economic introduction
- Colab, package, and Drive setup
- Dataset acquisition and integrity checks
- Editable column mapping and data inspection
- Cleaning and product-store-week panel creation
- Exploratory data analysis
- Economic feature engineering
- Log-log baseline elasticity
- Continuous-treatment LinearDML
- Chronological LightGBM demand prediction
- Model comparison
- Synthetic causal validation
- Artifact saving and reload verification
- Automated final report generation

After model validation passes, [DP_02_Profit_Optimization.ipynb](notebooks/DP_02_Profit_Optimization.ipynb)
first displays up to 25 eligible UPC/store pairs from the loaded panel. It then
combines the saved LightGBM forecast at the selected product/store's current
observed price with context-specific price effects from the saved LinearDML
model. It enforces observed price support and optional approved price, margin,
and inventory constraints. The source data contains neither unit cost nor
inventory; both must be supplied by the user, and neither is inferred.
Missing product/store, unit-cost, or candidate-price inputs leave the scenario
disabled and skip all downstream optimization, plotting, and report cells.

The optimizer is a finite-grid scenario tool, not a causal guarantee. It
reports DML treatment-effect sensitivity separately from demand forecast
uncertainty and blocks recommendations when DML inference is invalid. See
[MODEL_METHODOLOGY.md](docs/MODEL_METHODOLOGY.md) and
[OPTIMIZATION_METHODOLOGY.md](docs/OPTIMIZATION_METHODOLOGY.md) for details.

The historical demand backtest is implemented in
[demand_backtesting.py](ml/evaluation/demand_backtesting.py) and run from
[DP_03_Demand_Backtesting.ipynb](notebooks/DP_03_Demand_Backtesting.ipynb).
It loads the saved LightGBM pipeline and split metadata, reconstructs the
training-time features, evaluates the saved chronological test periods, and
compares predictions with actual previous-week sales. It does not retrain
models, estimate causal price effects, or calculate policy lift. Outputs are
written separately under
`MyDrive/Dynamic_Pricing_DP/reports/demand_backtesting/`. See
[BACKTESTING_METHODOLOGY.md](docs/BACKTESTING_METHODOLOGY.md) for the
evaluation design and interpretation limits.

The leakage-safe calibration experiment is implemented in
[demand_calibration.py](ml/evaluation/demand_calibration.py) and
[DP_04_Demand_Calibration.ipynb](notebooks/DP_04_Demand_Calibration.ipynb).
It diagnoses the existing model's bias and fits an experimental train-only
candidate with validation-fitted identity, additive, or affine calibration.
Calibration is evaluated only on untouched test periods and is not promoted or
allowed to overwrite any original model or DP_01–DP_03 output.

The independent causal validation phase is implemented in
[causal_robustness.py](ml/evaluation/causal_robustness.py) and
[DP_05_Causal_Elasticity_Validation.ipynb](notebooks/DP_05_Causal_Elasticity_Validation.ipynb).
DP05 reconstructs the original DML sample, trains a separate experimental DML
model only on periods 0–108, evaluates support and effects on periods 109–131
and 132–155, and audits optimizer readiness. It does not replace the original
DML artifact or produce profit recommendations.

## Phase 7 analytical application

The Phase 7 application separates the FastAPI research service from the Next.js
dashboard:

- Backend: `services/api/app`
- Frontend: `apps/web`
- Local run guide: `docs/PHASE7_LOCAL_RUN.md`
- Container deployment runbook: `docs/DEPLOYMENT.md`
- Hosted showcase: root `render.yaml` (Render API) and Vercel project rooted at `apps/web`.
- Continuous integration: `.github/workflows/ci.yml`.

The application starts in explicit DEMO MODE when `DP_ARTIFACT_ROOT` is not
configured. It never invents model predictions, support flags or business costs.
The Phase 8.5 implementation adds guarded live inference services for the
frozen LightGBM demand pipeline and original LinearDML/paired encoder. The
forecast endpoint requires the exact 14-feature contract. The conditional DML
endpoint returns an observational effect contrast and interval; it does not
establish causal validity or recommend a price. The model registry distinguishes
runtime compatibility from independent artifact provenance.

The Next.js dashboard uses a same-origin backend-for-frontend (BFF) proxy.
OIDC authorization-code + PKCE is handled server-side and the session token is
stored in an HttpOnly cookie rather than browser JavaScript storage.

### Hosted BTP showcase

`render.yaml` provisions only a free Render API service in explicit DEMO mode.
The dashboard can be deployed on Vercel from `apps/web`, with
`API_INTERNAL_BASE_URL` set to the Render API URL. This is a showcase/demo
deployment, not a production inference deployment: the private trained models
and datasets are not committed to Git, the Render Free filesystem is ephemeral,
and the OIDC provider, independent model hashes, persistent artifact storage,
PostgreSQL, backup/restore and production monitoring are not configured.

To serve the actual trained models in a hosted environment, provide private
artifact storage with independently trusted SHA-256 references for the demand
model, DML model, paired encoder and required metadata. Do not copy those
private binaries into the repository or turn on production inference using
hashes calculated from the same untrusted files.

Local startup:

```powershell
$env:PYTHONPATH="$PWD\services\api"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

cd apps\web
pnpm dev
```

The application remains research-only:
`causal_validity=NOT_ESTABLISHED`, `business_readiness=NOT_READY`, and
`profit_recommendation_ready=false`. No winning price is returned, automated
price recommendations are disabled, and no retailer price write-back is
implemented.

Phase 5 bias diagnosis and leakage-safe calibration are implemented in
[`demand_calibration.py`](ml/evaluation/demand_calibration.py) and generated by
[`generate_calibration_notebook.py`](scripts/generate_calibration_notebook.py)
for [`DP_04_Demand_Calibration.ipynb`](notebooks/DP_04_Demand_Calibration.ipynb).
The experiment diagnoses the untouched DP_03 test predictions, fits a separate
LightGBM candidate on periods 1–108, fits/selects calibration using validation
periods 109–131, and evaluates once on periods 132–155. New outputs are isolated
under `MyDrive/Dynamic_Pricing_DP/reports/demand_calibration/`; the original
saved model and DP_01/DP_02/DP_03 artifacts remain read-only. See
[`DEMAND_CALIBRATION_METHODOLOGY.md`](docs/DEMAND_CALIBRATION_METHODOLOGY.md)
for split design, diagnostics, feature-name warning handling, and limitations.

## Reproducibility

The notebook sets fixed random seeds and uses chronological train-validation-test splits. Raw data is never deleted or overwritten. Any ambiguity in source columns stops the pipeline rather than silently mapping incorrect fields.
