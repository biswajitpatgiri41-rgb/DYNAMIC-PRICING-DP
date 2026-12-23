import json
import copy
from pathlib import Path

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "DP_01_Model_Training.ipynb"
OFFICIAL_SOURCE = "https://www.dunnhumby.com/source-files/"
OFFICIAL_ASSET = (
    "https://downloads.ctfassets.net/psj0p18eh7z1/"
    "7B4xI3FKcgMLak9Wm95IHC/3b63fe3d37bc7122d13524514be4ab51/"
    "dunnhumby_Breakfast-at-the-Frat.zip"
)

notebook = nbf.v4.new_notebook()
notebook["metadata"] = {
    "kernelspec": {
        "display_name": "Colab",
        "language": "python",
        "name": "colab",
    },
    "language_info": {
        "name": "python",
        "version": "3",
    },
}

def markdown(source):
    notebook.cells.append(nbf.v4.new_markdown_cell(source))

def code(source):
    notebook.cells.append(nbf.v4.new_code_cell(source))

markdown("""# Dynamic Pricing - DP

## Project notebook

This notebook implements a professional initial analysis of the Dunnhumby **Breakfast at the Frat** retail dataset. It estimates a benchmark elasticity, uses EconML continuous-treatment Double Machine Learning, and trains a LightGBM demand forecast.

**Execution environment:** Run this notebook only after selecting **Select Kernel → Colab → Auto Connect** in VS Code and confirming that the runtime is hosted by Google Colab. This notebook will not silently fall back to the laptop Python environment.

**Scope:** Results are retrospective observational estimates. DML does not prove causality, and no causal claim is valid without defensible assumptions and sufficient observed confounders.""")

markdown("""# SECTION 0 — Project Introduction

## Dynamic pricing
Dynamic pricing adjusts prices in response to observed demand, timing, customer context, availability, and policy constraints.

## Price elasticity
When quantity and price are both logged, the coefficient on log price is a price elasticity: an elasticity of `-1.5` means that a 1 percent price increase is associated with a 1.5 percent decrease in quantity under the model.

## Why ordinary regression can mislead
Prices are often not randomly assigned. Promotions, seasonality, stores, inventory, and unobserved decisions can influence both price and demand. An ordinary log-log regression can therefore mix price effects with omitted confounding.

## Causal machine learning
Double Machine Learning first predicts treatment and outcome with flexible nuisance models, then estimates a final low-dimensional effect after cross-fitting residuals. It can reduce regularization bias, but it cannot correct unobserved confounding.

## Models
1. Log-log ordinary least squares benchmark
2. EconML `LinearDML` continuous-treatment estimator
3. LightGBM chronological demand predictor
4. Synthetic confounding validation

At every stage, the notebook records assumptions, limitations, and data-quality issues.""")

markdown("# SECTION 1 — Environment Setup")
code("""# Detect the runtime before continuing. Colab metadata is only available in hosted Colab.
try:
    import google.colab  # noqa: F401
    COLAB_RUNTIME = True
except ImportError:
    COLAB_RUNTIME = False

if not COLAB_RUNTIME:
    raise RuntimeError(
        "This notebook is not running in Google Colab. "
        "In VS Code choose Select Kernel -> Colab -> Auto Connect, "
        "authenticate, and run this cell again."
    )

print("Google Colab runtime confirmed.")
""")
code("""# Install only if imports are unavailable. Do not reinstall compatible packages unnecessarily.
import importlib
import subprocess
import sys

PACKAGES = [
    "pandas", "numpy", "matplotlib", "seaborn", "plotly",
    "sklearn", "lightgbm", "econml", "statsmodels", "scipy",
    "joblib", "openpyxl", "pyarrow", "pypdf",
]

missing = [name for name in PACKAGES if importlib.util.find_spec(name) is None]
if missing:
    pip_names = {
        "sklearn": "scikit-learn",
        "plotly": "plotly",
    }
    install_names = [pip_names.get(name, name) for name in missing]
    print("Installing missing packages:", ", ".join(install_names))
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", *install_names]
    )
    print("Missing packages installed. Re-run this cell if imports are still unavailable.")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import sklearn
import lightgbm
import econml
import statsmodels
import scipy
import joblib
import pyarrow

print("Python:", sys.version.split()[0])
print("pandas:", pd.__version__)
print("numpy:", np.__version__)
print("scikit-learn:", sklearn.__version__)
print("LightGBM:", lightgbm.__version__)
print("EconML:", econml.__version__)
print("statsmodels:", statsmodels.__version__)
print("SciPy:", scipy.__version__)
print("PyArrow:", pyarrow.__version__)

np.random.seed(42)
sns.set_theme(style="whitegrid")
""")

markdown("""# SECTION 2 — Google Colab and Google Drive

Run this cell once. It mounts Drive and creates the complete project folder structure. The notebook stops if mounting or write verification fails.""")
code("""from pathlib import Path
import shutil
import os
from datetime import datetime, timezone

try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
except Exception as exc:
    raise RuntimeError(
        "Google Drive could not be mounted. Complete Colab authentication "
        "and rerun this cell."
    ) from exc

DRIVE_ROOT = Path("/content/drive")
if not DRIVE_ROOT.exists():
    raise RuntimeError("Mounted Drive root is unavailable.")

PROJECT_DRIVE = DRIVE_ROOT / "MyDrive" / "Dynamic_Pricing_DP"
DIRS = {
    "datasets_raw": PROJECT_DRIVE / "datasets" / "raw",
    "datasets_extracted": PROJECT_DRIVE / "datasets" / "extracted",
    "datasets_processed": PROJECT_DRIVE / "datasets" / "processed",
    "artifacts_causal": PROJECT_DRIVE / "artifacts" / "causal_model",
    "artifacts_demand": PROJECT_DRIVE / "artifacts" / "demand_model",
    "artifacts_evaluation": PROJECT_DRIVE / "artifacts" / "evaluation",
    "reports": PROJECT_DRIVE / "reports",
    "metadata": PROJECT_DRIVE / "metadata",
}

for directory in DIRS.values():
    directory.mkdir(parents=True, exist_ok=True)

probe = PROJECT_DRIVE / "metadata" / ".drive_write_probe"
probe.write_text(f"write-ok {datetime.now(timezone.utc).isoformat()}\\n", encoding="utf-8")
assert probe.exists() and probe.stat().st_size > 0
probe.unlink()

usage = shutil.disk_usage(PROJECT_DRIVE)
print("Drive mount: OK")
print("Project root:", PROJECT_DRIVE)
print("Available storage:", round(usage.free / (1024**3), 2), "GB")
for name, directory in DIRS.items():
    print(f"{name}: {directory} (exists={directory.exists()})")
""")

markdown("""# SECTION 3 — Dataset Download

The source page is the official Dunnhumby portal. The direct asset URL below was identified in the official portal's page content. It may still require the portal form or may reject automated access; the notebook does not substitute an unofficial copy.

The download is resumable and will reuse an existing raw file only after size and ZIP integrity checks. No raw file will be overwritten.""")
code("""import hashlib
import urllib.request
import urllib.error
import zipfile
import shutil
import os
import json

OFFICIAL_SOURCE_URL = "https://www.dunnhumby.com/source-files/"
OFFICIAL_ASSET_URL = (
    "https://downloads.ctfassets.net/psj0p18eh7z1/"
    "7B4xI3FKcgMLak9Wm95IHC/3b63fe3d37bc7122d13524514be4ab51/"
    "dunnhumby_Breakfast-at-the-Frat.zip"
)
RAW_FILENAME = "dunnhumby_Breakfast-at-the-Frat.zip"
RAW_PATH = DIRS["datasets_raw"] / RAW_FILENAME

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def archive_is_valid(path):
    if not path.exists():
        return False
    if path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            bad_member = archive.testzip()
            return bad_member is None
    except zipfile.BadZipFile:
        return False

manual_action_required = False
if RAW_PATH.exists() and archive_is_valid(RAW_PATH):
    print("Existing valid archive reused:", RAW_PATH)
elif RAW_PATH.exists():
    raise RuntimeError(
        f"An existing archive is present but is invalid: {RAW_PATH}. "
        "Do not overwrite it. Upload a verified original or replace it manually "
        "after preserving the invalid file."
    )
else:
    print("Attempting official Dunnhumby asset...")
    try:
        request = urllib.request.Request(
            OFFICIAL_ASSET_URL,
            headers={"User-Agent": "DP-colab-acquisition/1.0"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            with RAW_PATH.open("wb") as output:
                shutil.copyfileobj(response, output)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        manual_action_required = True
        print("Automatic official download did not succeed:", exc)

if not manual_action_required and RAW_PATH.exists():
    print("Downloaded file size:", RAW_PATH.stat().st_size, "bytes")
    print("SHA-256:", sha256(RAW_PATH))
    if not archive_is_valid(RAW_PATH):
        raise RuntimeError(
            "The official download completed but ZIP validation failed. "
            "Preserve the file and investigate it before continuing."
        )
else:
    print(
        "MANUAL ACTION REQUIRED: Open "
        f"{OFFICIAL_SOURCE_URL}, use the official 'Breakfast at the Frat' "
        "download form, download the original ZIP, then upload it to:"
    )
    print(RAW_PATH)
    print("After upload, rerun this cell. Stop and do not proceed until the file is validated.")

if RAW_PATH.exists() and archive_is_valid(RAW_PATH):
    metadata = {
        "source_portal": OFFICIAL_SOURCE_URL,
        "official_asset_url": OFFICIAL_ASSET_URL,
        "filename": RAW_FILENAME,
        "size_bytes": RAW_PATH.stat().st_size,
        "sha256": sha256(RAW_PATH),
        "acquisition_attempted_at_utc": datetime.now(timezone.utc).isoformat(),
        "integrity_check": "zip.testzip passed",
    }
    metadata_path = DIRS["metadata"] / "acquisition_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Acquisition metadata:", metadata_path)
""")

code("""# Extract into the dedicated extracted directory without modifying or deleting raw files.
if RAW_PATH.exists() and archive_is_valid(RAW_PATH):
    with zipfile.ZipFile(RAW_PATH) as archive:
        existing = {p.name for p in DIRS["datasets_extracted"].rglob("*") if p.is_file()}
        for member in archive.infolist():
            target = DIRS["datasets_extracted"] / member.filename
            if target.exists():
                continue
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)

    extracted_files = sorted(
        p for p in DIRS["datasets_extracted"].rglob("*") if p.is_file()
    )
    print("Extracted files:")
    for path in extracted_files:
        print("-", path.relative_to(DIRS["datasets_extracted"]), path.stat().st_size)
else:
    print("Extraction paused: a valid original archive is not yet available.")
""")

markdown("""# SECTION 4 — Data Inspection

The next code discovers every file and workbook sheet instead of assuming names. It creates an explicit editable mapping configuration. Required mapping ambiguity raises an error.""")
code("""# Inspect every CSV, TXT, XLSX, XLS, and TSV file found after extraction.
from openpyxl import load_workbook

SUPPORTED_EXTENSIONS = {".csv", ".txt", ".tsv", ".xlsx", ".xls"}
dataset_files = []
if "DIRS" in globals() and DIRS["datasets_extracted"].exists():
    dataset_files = sorted(
        p for p in DIRS["datasets_extracted"].rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

print("Discovered data files:", len(dataset_files))
inspection = {}
dataframes = {}

for path in dataset_files:
    suffix = path.suffix.lower()
    print("\\nFILE:", path.relative_to(DIRS["datasets_extracted"]))
    if suffix == ".csv":
        df = pd.read_csv(path, low_memory=False)
        dataframes[path.name] = df
        print("Rows:", len(df), "Columns:", len(df.columns))
        print("Columns:", list(df.columns))
        print("Missing values:", int(df.isna().sum().sum()))
        print("Duplicate rows:", int(df.duplicated().sum()))
        inspection[path.name] = {
            "rows": len(df),
            "columns": list(df.columns),
            "dtypes": {k: str(v) for k, v in df.dtypes.items()},
        }
    elif suffix == ".tsv" or suffix == ".txt":
        df = pd.read_csv(path, sep="\t", low_memory=False)
        dataframes[path.name] = df
        print("Rows:", len(df), "Columns:", len(df.columns))
        print("Columns:", list(df.columns))
        inspection[path.name] = {
            "rows": len(df),
            "columns": list(df.columns),
            "dtypes": {k: str(v) for k, v in df.dtypes.items()},
        }
    elif suffix in {".xlsx", ".xls"}:
        workbook = pd.ExcelFile(path)
        print("Workbook sheets:", workbook.sheet_names)
        for sheet in workbook.sheet_names:
            df = pd.read_excel(path, sheet_name=sheet, header=1)
            key = f"{path.name}::{sheet}"
            dataframes[key] = df
            print("Sheet:", sheet, "Rows:", len(df), "Columns:", len(df.columns))
            print("Columns:", list(df.columns))
            print("Missing values:", int(df.isna().sum().sum()))
            print("Duplicate rows:", int(df.duplicated().sum()))
            inspection[key] = {
                "rows": len(df),
                "columns": list(df.columns),
                "dtypes": {k: str(v) for k, v in df.dtypes.items()},
            }

# Preserve raw header inspection using header=None for schema discovery.
schema_report = {"source_files": [], "sheets": {}, "user_guide": {
    "grain": "Product, store, and week",
    "record_count": 524950,
}}
for path in dataset_files:
    if path.suffix.lower() not in {".xlsx", ".xls"}:
        continue
    workbook = pd.ExcelFile(path)
    for sheet in workbook.sheet_names:
        raw = pd.read_excel(path, sheet_name=sheet, header=None)
        parsed = pd.read_excel(path, sheet_name=sheet, header=1)
        print("\\nRAW SCHEMA:", sheet, "dimensions:", raw.shape)
        display(raw.head(20))
        columns_report = []
        for column in parsed.columns:
            series = parsed[column]
            columns_report.append({
                "name": str(column),
                "dtype": str(series.dtype),
                "missing_pct": float(series.isna().mean() * 100),
                "example_values": [str(v) for v in series.dropna().head(3).tolist()],
                "unique_values": int(series.nunique(dropna=True)),
            })
        schema_report["sheets"][sheet] = {
            "dimensions": list(parsed.shape),
            "columns": columns_report,
        }

pdf_files = [
    p for p in DIRS["datasets_extracted"].rglob("*")
    if p.is_file() and p.suffix.lower() == ".pdf"
]
for pdf_path in pdf_files:
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(pdf_path))
        guide_text = "\\n\\n".join((page.extract_text() or "") for page in reader.pages)
        guide_path = DIRS["metadata"] / "dunnhumby_user_guide_extracted.txt"
        guide_path.write_text(guide_text, encoding="utf-8")
        schema_report["user_guide"]["pdf"] = str(pdf_path)
        schema_report["user_guide"]["page_count"] = len(reader.pages)
        schema_report["user_guide"]["extracted_text_path"] = str(guide_path)
    except Exception as exc:
        schema_report["user_guide"]["extraction_error"] = str(exc)

(DIRS["metadata"] / "dataset_schema_report.json").write_text(
    json.dumps(schema_report, indent=2), encoding="utf-8"
)
print("Schema report saved:",
      DIRS["metadata"] / "dataset_schema_report.json")
""")
code("""# EDIT THIS CONFIGURATION ONLY AFTER reviewing the inspection output and source documentation.
COLUMN_MAPPING = {
    "product_id": "UPC",
    "store_id": "STORE_NUM",
    "time_period": "WEEK_END_DATE",
    "unit_sales": "UNITS",
    "shelf_price": "PRICE",
    "base_price": "BASE_PRICE",
    "promotion_indicator": "FEATURE",
    "product_category": "CATEGORY",
    "store_category": "SEG_VALUE_NAME",
}

REQUIRED_FIELDS = [
    "product_id", "store_id", "time_period", "unit_sales", "shelf_price"
]

missing_mapping = [field for field in REQUIRED_FIELDS if not COLUMN_MAPPING[field]]
if missing_mapping:
    print("Required mapping fields not yet confirmed:", missing_mapping)
    print("Pipeline paused. Inspect the source files and fill COLUMN_MAPPING exactly.")
""")

markdown("""# SECTION 5 — Data Cleaning and Preprocessing

This section is intentionally gated until the editable mapping is complete. It computes quality diagnostics and creates a panel only after required fields are confirmed. Missing product-store-week combinations are not silently interpreted as zero sales.""")
code("""if missing_mapping:
    raise RuntimeError(
        "Data cleaning paused because required source columns are unmapped. "
        "Update COLUMN_MAPPING in the previous cell and rerun."
    )

# Locate the source table that supplies all required fields.
candidate_frames = []
for source_name, df in dataframes.items():
    source_fields = set(df.columns)
    if all(COLUMN_MAPPING[field] in source_fields for field in REQUIRED_FIELDS):
        candidate_frames.append((source_name, df))

if not candidate_frames:
    raise RuntimeError(
        "No inspected table contains every required mapped field. "
        "If fields are in separate tables, document and implement joins explicitly."
    )

source_name, panel = candidate_frames[0][0], candidate_frames[0][1].copy()
print("Source table selected:", source_name)

# Join source product and store characteristics from the workbook lookup sheets.
# This is a descriptive one-to-many merge and does not change transaction rows.
for lookup_name, lookup in dataframes.items():
    if "UPC" in lookup.columns and "CATEGORY" in lookup.columns:
        product_lookup = lookup[
            [c for c in ["UPC", "CATEGORY", "SUB_CATEGORY", "MANUFACTURER", "PRODUCT_SIZE"] if c in lookup.columns]
        ].drop_duplicates(subset=["UPC"], keep="first")
        panel = panel.merge(
            product_lookup,
            on="UPC",
            how="left",
            validate="many_to_one",
        )
    if "STORE_ID" in lookup.columns and "SEG_VALUE_NAME" in lookup.columns:
        store_lookup = lookup[
            [c for c in ["STORE_ID", "SEG_VALUE_NAME", "ADDRESS_STATE_PROV_CODE", "SALES_AREA_SIZE_NUM"] if c in lookup.columns]
        ].copy()
        conflicting_store_ids = (
            store_lookup.groupby("STORE_ID")["SEG_VALUE_NAME"]
            .nunique(dropna=True)
            .loc[lambda counts: counts > 1]
            .index
        )
        store_lookup.loc[
            store_lookup["STORE_ID"].isin(conflicting_store_ids),
            "SEG_VALUE_NAME",
        ] = pd.NA
        store_lookup = store_lookup.drop_duplicates(subset=["STORE_ID"], keep="first")
        panel = panel.merge(
            store_lookup,
            left_on="STORE_NUM",
            right_on="STORE_ID",
            how="left",
            validate="many_to_one",
        )

# Normalize identifiers and documented values without changing raw source files.
for field in ["product_id", "store_id"]:
    column = COLUMN_MAPPING[field]
    panel[column] = panel[column].astype("string").str.strip()

panel[COLUMN_MAPPING["time_period"]] = pd.to_datetime(
    panel[COLUMN_MAPPING["time_period"]],
    errors="coerce",
)

# The source week_end_date is an actual date. Preserve a sortable integer period
# index and do not interpret the date as a Unix timestamp.
panel = panel.sort_values(COLUMN_MAPPING["time_period"])
period_lookup = (
    panel[COLUMN_MAPPING["time_period"]]
    .drop_duplicates()
    .sort_values()
    .reset_index(drop=True)
)
period_lookup.index.name = "time_period_index"
period_map = period_lookup.to_dict()
period_to_index = {period: index for index, period in period_lookup.items()}
panel["time_period_index"] = panel[COLUMN_MAPPING["time_period"]].map(period_to_index)

for field in ["unit_sales", "shelf_price"] + (
    ["base_price"] if COLUMN_MAPPING["base_price"] else []
):
    column = COLUMN_MAPPING[field]
    panel[column] = pd.to_numeric(panel[column], errors="coerce")

quality = {
    "rows_before": len(panel),
    "zero_sales": int((panel[COLUMN_MAPPING["unit_sales"]] == 0).sum()),
    "positive_sales": int((panel[COLUMN_MAPPING["unit_sales"]] > 0).sum()),
    "negative_sales": int((panel[COLUMN_MAPPING["unit_sales"]] < 0).sum()),
    "zero_prices": int((panel[COLUMN_MAPPING["shelf_price"]] == 0).sum()),
    "negative_prices": int((panel[COLUMN_MAPPING["shelf_price"]] < 0).sum()),
    "missing_required": panel[
        [COLUMN_MAPPING[field] for field in REQUIRED_FIELDS]
    ].isna().sum().to_dict(),
    "duplicate_rows": int(panel.duplicated().sum()),
    "invalid_sales": int((panel[COLUMN_MAPPING["unit_sales"]] < 0).sum()),
    "invalid_prices": int((panel[COLUMN_MAPPING["shelf_price"]] <= 0).sum()),
}
key_columns = [
    COLUMN_MAPPING["product_id"],
    COLUMN_MAPPING["store_id"],
    COLUMN_MAPPING["time_period"],
]
quality["duplicate_product_store_week_keys"] = int(
    panel.duplicated(subset=key_columns).sum()
)
quality["key_is_unique"] = not panel.duplicated(subset=key_columns).any()

unit_sales_col = COLUMN_MAPPING["unit_sales"]
price_column = COLUMN_MAPPING["shelf_price"]
required_nonprice_cols = [
    COLUMN_MAPPING[field]
    for field in REQUIRED_FIELDS
    if field != "shelf_price"
]
panel = panel.dropna(subset=required_nonprice_cols)
zero_sales_missing_price = (
    panel[unit_sales_col].eq(0) & panel[price_column].isna()
)
valid_demand_and_price = (
    panel[unit_sales_col].ge(0)
    & (panel[price_column].gt(0) | zero_sales_missing_price)
)
quality["zero_sales_missing_price_retained"] = int(zero_sales_missing_price.sum())
quality["positive_sales_missing_price_excluded"] = int(
    (panel[unit_sales_col].gt(0) & panel[price_column].isna()).sum()
)
quality["nonpositive_price_excluded"] = int(
    panel[price_column].notna().sum() - panel[price_column].gt(0).sum()
)
panel = panel.loc[valid_demand_and_price].copy()

quality["rows_after"] = len(panel)
quality["excluded_observations"] = quality["rows_before"] - quality["rows_after"]

panel = panel.drop_duplicates()
panel_path = DIRS["datasets_processed"] / "clean_product_store_week_panel.parquet"
panel.to_parquet(panel_path, index=False)
(DIRS["metadata"] / "cleaning_quality.json").write_text(
    json.dumps(quality, indent=2), encoding="utf-8"
)

print("Cleaning summary:", quality)
print("Saved processed panel:", panel_path)
""")

markdown("""# SECTION 6 — Exploratory Data Analysis

The notebook uses only configured fields. These plots describe associations and do not establish causality.""")
code("""# Run when the panel exists. Plot titles explain the economic interpretation.
if "panel" not in globals():
    raise RuntimeError("Processed panel is unavailable. Complete Section 5 first.")

plots = DIRS["reports"] / "plots"
plots.mkdir(parents=True, exist_ok=True)

unit_col = COLUMN_MAPPING["unit_sales"]
price_col = COLUMN_MAPPING["shelf_price"]
time_col = COLUMN_MAPPING["time_period"]
product_col = COLUMN_MAPPING["product_id"]
store_col = COLUMN_MAPPING["store_id"]

panel.assign(observed_week=pd.to_datetime(panel[time_col])).groupby("observed_week")[unit_col].sum().plot(
    title="Overall unit sales trend"
)
plt.tight_layout()
plt.savefig(plots / "01_sales_trend.png", dpi=150)
plt.show()

sns.histplot(panel[price_col].dropna(), bins=50)
plt.title("Selling price distribution")
plt.tight_layout()
plt.savefig(plots / "02_selling_price_distribution.png", dpi=150)
plt.show()

sns.histplot(panel[unit_col].clip(upper=panel[unit_col].quantile(0.99)), bins=50)
plt.title("Unit sales distribution (99th percentile capped for display)")
plt.tight_layout()
plt.savefig(plots / "03_unit_sales_distribution.png", dpi=150)
plt.show()

plot_sample = panel[[price_col, unit_col]].dropna().sample(
    min(len(panel), 50000), random_state=42
)
sns.scatterplot(data=plot_sample, x=price_col, y=unit_col, alpha=0.2)
plt.xscale("log")
plt.yscale("log")
plt.title("Observed price versus quantity: association only")
plt.tight_layout()
plt.savefig(plots / "04_price_vs_quantity.png", dpi=150)
plt.show()
""")

markdown("""# SECTION 7 — Economic Feature Engineering

Features are created only from configured fields. A list of unavailable variables is retained for future development rather than inventing competitor prices or inventory.""")
code("""panel_fe = panel.copy()

panel_fe["log_shelf_price"] = np.log(panel_fe[price_col])
panel_fe["log1p_unit_sales"] = np.log1p(panel_fe[unit_col].clip(lower=0))
panel_fe["positive_sales_mask"] = panel_fe[unit_col] > 0
panel_fe["log_positive_unit_sales"] = np.log(
    panel_fe[unit_col].where(panel_fe["positive_sales_mask"])
)

if COLUMN_MAPPING["base_price"]:
    base_col = COLUMN_MAPPING["base_price"]
    panel_fe["discount_pct"] = (
        panel_fe[base_col] - panel_fe[price_col]
    ) / panel_fe[base_col].clip(lower=np.finfo(float).eps)

panel_fe["week_number"] = pd.to_datetime(panel_fe[time_col]).dt.isocalendar().week.astype(int)
panel_fe["month"] = pd.to_datetime(panel_fe[time_col]).dt.month
panel_fe["year"] = pd.to_datetime(panel_fe[time_col]).dt.year

panel_fe = panel_fe.sort_values([product_col, store_col, time_col])
panel_fe["_previous_sales"] = panel_fe.groupby([product_col, store_col])[unit_col].shift(1)
panel_fe["_previous_period"] = panel_fe.groupby([product_col, store_col])["time_period_index"].shift(1)
panel_fe["_previous_price"] = panel_fe.groupby([product_col, store_col])[price_col].shift(1)
consecutive = panel_fe["time_period_index"] - panel_fe["_previous_period"] == 1
panel_fe["lag_unit_sales"] = panel_fe["_previous_sales"].where(consecutive)
panel_fe["lag_shelf_price"] = panel_fe["_previous_price"].where(consecutive)
panel_fe = panel_fe.drop(columns=["_previous_sales", "_previous_period", "_previous_price"])

unavailable_variables = [
    "competitor prices",
    "manufacturing costs",
    "inventory levels",
    "customer-level willingness to pay",
]
(DIRS["metadata"] / "unavailable_variables.json").write_text(
    json.dumps({"not_found_or_not_assumed": unavailable_variables}, indent=2),
    encoding="utf-8",
)

print("Feature engineering completed.")
print("Unavailable variables explicitly recorded:", unavailable_variables)
""")

markdown("""# SECTION 8 — Baseline Price Elasticity Model

This benchmark estimates `log(quantity) ~ log(selling price) + controls` using ordinary least squares. Product/store fixed effects are included only if the source fields support them.""")
code("""import statsmodels.formula.api as smf

# Exclude zero demand explicitly before taking logs and retain the exclusion count.
zero_sales_excluded = int((panel_fe[unit_col] == 0).sum())
positive_data = panel_fe.loc[panel_fe[unit_col] > 0].copy()
positive_data["log_unit_sales"] = np.log(positive_data[unit_col])
assert (positive_data[unit_col] > 0).all()
assert len(positive_data) == len(panel_fe) - zero_sales_excluded

formula_terms = [
    "log_shelf_price",
    "C(UPC)",
    "C(STORE_NUM)",
    "C(FEATURE)",
    "C(DISPLAY)",
    "C(TPR_ONLY)",
    "week_number",
]
formula = "log_unit_sales ~ " + " + ".join(formula_terms)
baseline_model = smf.ols(formula, data=positive_data).fit(
    cov_type="cluster",
    cov_kwds={"groups": positive_data["STORE_NUM"]},
)
baseline_clusters = positive_data["STORE_NUM"].nunique()
baseline_parameters = int(baseline_model.df_model + 1)
baseline_ci = baseline_model.conf_int().loc["log_shelf_price"]

baseline_elasticity = {
    "coefficient": float(baseline_model.params["log_shelf_price"]),
    "std_error": float(baseline_model.bse["log_shelf_price"]),
    "ci_low": float(baseline_ci.iloc[0]),
    "ci_high": float(baseline_ci.iloc[1]),
    "p_value": float(baseline_model.pvalues["log_shelf_price"]),
    "r_squared": float(baseline_model.rsquared),
    "observations": int(baseline_model.nobs),
    "zero_sales_excluded": zero_sales_excluded,
    "negative_sales_excluded": int((panel_fe[unit_col] < 0).sum()),
    "store_clusters": int(baseline_clusters),
    "estimated_parameters": baseline_parameters,
    "uncertainty": "Store-clustered coefficient covariance",
    "joint_test_note": (
        "The omnibus model F/Wald test is not used: its covariance constraints "
        "can be rank-deficient when the parameter count exceeds independent "
        "cluster information. Interpret the price coefficient interval cautiously."
    ),
}
baseline_model_path = DIRS["artifacts_evaluation"] / "baseline_loglog_model.joblib"
joblib.dump(baseline_model, baseline_model_path)
(DIRS["artifacts_evaluation"] / "baseline_elasticity.json").write_text(
    json.dumps(baseline_elasticity, indent=2), encoding="utf-8"
)
print("Baseline elasticity:", baseline_elasticity)
print("Baseline sample assertion passed:",
      len(positive_data), "rows; excluded zeros:", zero_sales_excluded)
""")

markdown("""# SECTION 9 — Double Machine Learning

This cell uses continuous-treatment `LinearDML` with LightGBM nuisance models and week-grouped cross-fitting. GroupKFold keeps each week in one fold but is not chronological validation. The final-stage effect modifiers are limited to product category and store segment, with the intercept-adjusted matrix rank checked before fitting. Zero-sales rows are excluded explicitly and counted.""")
code("""from econml.dml import LinearDML
from lightgbm import LGBMRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupKFold
import warnings

zero_sales_excluded = int((panel_fe[unit_col] == 0).sum())
dml_data = panel_fe.loc[panel_fe[unit_col] > 0].copy()
dml_data["log_unit_sales"] = np.log(dml_data[unit_col])
assert (dml_data[unit_col] > 0).all()
assert len(dml_data) == len(panel_fe) - zero_sales_excluded
assert dml_data["log_unit_sales"].notna().all()

print("Rows used:", len(dml_data))
print("Unit-sales zeros excluded:", zero_sales_excluded)
print("Unique periods:", dml_data[time_col].nunique())
print("Treatment variation:", dml_data["log_shelf_price"].std())

if dml_data["log_shelf_price"].nunique() < 10 or dml_data["log_shelf_price"].std() < 1e-6:
    raise RuntimeError(
        "Insufficient treatment variation for a credible continuous-treatment DML estimate."
    )

control_columns = [
    "BASE_PRICE", "FEATURE", "DISPLAY", "TPR_ONLY", "week_number", "month", "year"
]
control_columns = [c for c in control_columns if c in dml_data.columns]
W_frame = dml_data[control_columns].copy()
for column in control_columns:
    W_frame[column] = pd.to_numeric(W_frame[column], errors="coerce")
    if W_frame[column].isna().all():
        W_frame[column] = 0.0
    else:
        W_frame[column] = W_frame[column].fillna(W_frame[column].median())
W = W_frame.to_numpy(dtype=float)

T = dml_data["log_shelf_price"].to_numpy()
Y = dml_data["log_unit_sales"].to_numpy()
modifier_columns = [
    c for c in ["CATEGORY", "SEG_VALUE_NAME"] if c in dml_data.columns
]
X = dml_data[modifier_columns].copy()

# Normalize categorical values and encode with reference categories omitted.
for column in modifier_columns:
    X[column] = (
        X[column]
        .astype("string")
        .fillna("__UNKNOWN__")
        .str.strip()
        .replace("", "__UNKNOWN__")
        .astype(str)
    )

preprocessor = ColumnTransformer(
    transformers=[
        ("modifier", OneHotEncoder(
            handle_unknown="ignore",
            drop="first",
            sparse_output=False,
        ),
         modifier_columns)
    ],
    remainder="drop",
)
X_encoded = preprocessor.fit_transform(X)
final_design = np.column_stack([np.ones(len(X_encoded)), X_encoded])
design_rank = int(np.linalg.matrix_rank(final_design))
design_columns = int(final_design.shape[1])
constant_columns = [
    int(i) for i in range(X_encoded.shape[1])
    if np.ptp(X_encoded[:, i]) == 0
]
duplicate_column_pairs = []
for left in range(X_encoded.shape[1]):
    for right in range(left + 1, X_encoded.shape[1]):
        if np.array_equal(X_encoded[:, left], X_encoded[:, right]):
            duplicate_column_pairs.append([left, right])
matrix_condition_number = float(np.linalg.cond(final_design))

if design_rank != design_columns:
    raise RuntimeError(
        "DML final-stage design is rank deficient after adding the intercept: "
        f"rank={design_rank}, columns={design_columns}, "
        f"constant_features={constant_columns}, "
        f"duplicate_pairs={duplicate_column_pairs}. Do not report inference."
    )

model_y = LGBMRegressor(
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    n_jobs=-1,
    verbosity=-1,
)
model_t = LGBMRegressor(
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    n_jobs=-1,
    verbosity=-1,
)

dml = LinearDML(
    model_y=model_y,
    model_t=model_t,
    discrete_treatment=False,
    cv=GroupKFold(n_splits=5),
    random_state=42,
)

# GroupKFold keeps all observations from a week together. It is cross-fitting,
# not chronological holdout; forecasting uses separate chronological periods.
dml.fit(
    Y,
    T,
    X=X_encoded,
    W=W,
    groups=dml_data["time_period_index"].to_numpy(),
)

delta_log_price = np.log(1.01)
reference_price_log = float(dml_data["log_shelf_price"].mean())
T0 = np.full(len(X_encoded), reference_price_log)
T1 = T0 + delta_log_price
with warnings.catch_warnings(record=True) as inference_warnings:
    warnings.simplefilter("always")
    average_effect = float(np.asarray(dml.ate(X=X_encoded, T0=T0, T1=T1)).mean())
    effect_lower, effect_upper = dml.ate_interval(
        X=X_encoded,
        T0=T0,
        T1=T1,
        alpha=0.05,
    )
warning_messages = [str(item.message) for item in inference_warnings]
for message in warning_messages:
    print("DML inference warning:", message)
invalid_inference_warnings = [
    message for message in warning_messages
    if "under-determined" in message.lower()
    or "underdetermined" in message.lower()
    or "inference will be invalid" in message.lower()
]
if invalid_inference_warnings:
    raise RuntimeError(
        "DML covariance inference is underdetermined. Confidence intervals "
        "are not publishable until the specification is repaired."
    )

average_elasticity = average_effect / delta_log_price
elasticity_ci = [
    float(effect_lower) / delta_log_price,
    float(effect_upper) / delta_log_price,
]

treatment_quantiles = dml_data["log_shelf_price"].quantile(
    [0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1]
).to_dict()
dml_elasticity_results = {
    "average_elasticity": average_elasticity,
    "confidence_interval_95": elasticity_ci,
    "price_change": "1 percent",
    "delta_log_price": float(delta_log_price),
    "training_rows": int(len(dml_data)),
    "zero_sales_excluded": zero_sales_excluded,
    "unique_periods": int(dml_data[time_col].nunique()),
    "treatment_std": float(dml_data["log_shelf_price"].std()),
    "treatment_quantiles": {str(k): float(v) for k, v in treatment_quantiles.items()},
    "effect_modifier_columns": modifier_columns,
    "control_columns": control_columns,
    "cross_fitting": "5-fold GroupKFold grouped by time_period_index; not chronological holdout",
    "final_stage_design": {
        "columns_including_intercept": design_columns,
        "matrix_rank": design_rank,
        "condition_number": matrix_condition_number,
        "constant_feature_columns": constant_columns,
        "duplicate_feature_column_pairs": duplicate_column_pairs,
    },
    "inference_warnings": warning_messages,
    "treatment_support": {
        "observed_min": float(dml_data["log_shelf_price"].min()),
        "observed_max": float(dml_data["log_shelf_price"].max()),
        "reference_log_price": reference_price_log,
        "one_percent_price_increase_supported": bool(
            T1.min() >= dml_data["log_shelf_price"].min()
            and T1.max() <= dml_data["log_shelf_price"].max()
        ),
    },
    "identification_limitations": [
        "Conditional exchangeability is not guaranteed.",
        "Common support and positivity must be inspected.",
        "Unobserved confounding may remain.",
        "Positive-sales selection is non-random.",
    ],
}

dml_path = DIRS["artifacts_causal"] / "linear_dml.joblib"
joblib.dump(dml, dml_path)
joblib.dump(preprocessor, DIRS["artifacts_causal"] / "dml_effect_modifier_encoder.joblib")
(DIRS["artifacts_evaluation"] / "dml_elasticity_results.json").write_text(
    json.dumps(dml_elasticity_results, indent=2), encoding="utf-8"
)

print("DML artifact:", dml_path)
print("DML training rows:", len(dml_data))
print("Control variables:", control_columns)
print("Effect-modifier dimensions:", X_encoded.shape[1])
print("Final-stage rank/columns:", design_rank, "/", design_columns)
print("Final-stage condition number:", matrix_condition_number)
print("Average 1-percent elasticity:", average_elasticity)
print("95% confidence interval:", elasticity_ci)
""")

markdown("""# SECTION 10 — Demand Prediction Model

The target is positive unit sales. Splits are chronological, and future-derived features are not used.""")
code("""from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

prediction_data = panel_fe.dropna(
    subset=["lag_unit_sales"]
).copy()
prediction_data = prediction_data.sort_values(time_col)
candidate_zero_sales = int(prediction_data[unit_col].eq(0).sum())

prediction_features = [
    price_col, "BASE_PRICE", "FEATURE", "DISPLAY", "TPR_ONLY",
    "UPC", "STORE_NUM", "CATEGORY", "SEG_VALUE_NAME",
    "week_number", "month", "year", "lag_unit_sales", "lag_shelf_price",
]
prediction_features = [c for c in prediction_features if c in prediction_data.columns]
X_pred = prediction_data[prediction_features].replace([np.inf, -np.inf], np.nan)
Y_pred = prediction_data[unit_col].to_numpy()

usable = X_pred.notna().all(axis=1)
zero_sales_missing_features = int(
    (prediction_data[unit_col].eq(0) & ~usable).sum()
)
feature_missing_rows = int((~usable).sum())
X_pred = X_pred.loc[usable]
prediction_data = prediction_data.loc[usable]
Y_pred = prediction_data[unit_col].to_numpy()

period_values = sorted(prediction_data["time_period_index"].unique())
train_end = int(len(period_values) * 0.70)
validation_end = int(len(period_values) * 0.85)
train_periods = set(period_values[:train_end])
validation_periods = set(period_values[train_end:validation_end])
test_periods = set(period_values[validation_end:])

train_mask = prediction_data["time_period_index"].isin(train_periods)
valid_mask = prediction_data["time_period_index"].isin(validation_periods)
test_mask = prediction_data["time_period_index"].isin(test_periods)

X_train, X_valid, X_test = (
    X_pred.loc[train_mask],
    X_pred.loc[valid_mask],
    X_pred.loc[test_mask],
)
Y_train, Y_valid, Y_test = (
    Y_pred[train_mask.to_numpy()],
    Y_pred[valid_mask.to_numpy()],
    Y_pred[test_mask.to_numpy()],
)

categorical_features = [c for c in ["UPC", "STORE_NUM", "CATEGORY", "SEG_VALUE_NAME"] if c in X_pred.columns]
numeric_features = [c for c in X_pred.columns if c not in categorical_features]
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numeric", "passthrough", numeric_features),
    ],
)

candidate_configs = [
    {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31},
    {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 31},
]
validation_scores = []
for config in candidate_configs:
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LGBMRegressor(
            **config, random_state=42, n_jobs=-1, verbosity=-1
        )),
    ])
    model.fit(X_train, np.log1p(Y_train))
    valid_predictions = np.maximum(np.expm1(model.predict(X_valid)), 0)
    validation_scores.append(mean_absolute_error(Y_valid, valid_predictions))

best_index = int(np.argmin(validation_scores))
best_config = candidate_configs[best_index]
demand_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LGBMRegressor(
        **best_config, random_state=42, n_jobs=-1, verbosity=-1
    )),
])
demand_model.fit(
    pd.concat([X_train, X_valid]),
    np.log1p(np.concatenate([Y_train, Y_valid]))
)
test_predictions = np.maximum(np.expm1(demand_model.predict(X_test)), 0)

mae = mean_absolute_error(Y_test, test_predictions)
rmse = mean_squared_error(Y_test, test_predictions) ** 0.5
wape = np.sum(np.abs(Y_test - test_predictions)) / max(np.sum(np.abs(Y_test)), np.finfo(float).eps)

baseline_predictions = X_test["lag_unit_sales"].to_numpy()
if len(baseline_predictions) == 0:
    baseline_predictions = np.full(len(Y_test), Y_train.mean())
baseline_mae = mean_absolute_error(Y_test, baseline_predictions)
baseline_rmse = mean_squared_error(Y_test, baseline_predictions) ** 0.5

demand_metrics = {
    "MAE": float(mae),
    "RMSE": float(rmse),
    "WAPE": float(wape),
    "baseline_MAE": float(baseline_mae),
    "baseline_RMSE": float(baseline_rmse),
    "validation_MAE_by_configuration": [float(v) for v in validation_scores],
    "selected_configuration": best_config,
    "train_periods": [int(v) for v in sorted(train_periods)],
    "validation_periods": [int(v) for v in sorted(validation_periods)],
    "test_periods": [int(v) for v in sorted(test_periods)],
    "target": "log1p(unit_sales)",
    "zero_sales_retained_in_clean_panel": int((panel[unit_col] == 0).sum()),
    "zero_sales_with_lag_candidate": candidate_zero_sales,
    "zero_sales_excluded_for_missing_features": zero_sales_missing_features,
    "other_rows_excluded_for_missing_features": (
        feature_missing_rows - zero_sales_missing_features
    ),
    "zero_sales_in_model_sample": int(np.sum(Y_train == 0) + np.sum(Y_valid == 0) + np.sum(Y_test == 0)),
}

demand_path = DIRS["artifacts_demand"] / "lightgbm_demand.joblib"
joblib.dump(demand_model, demand_path)
(DIRS["artifacts_evaluation"] / "demand_metrics.json").write_text(
    json.dumps(demand_metrics, indent=2), encoding="utf-8"
)

plt.scatter(Y_test[:5000], test_predictions[:5000], alpha=0.25)
plt.plot(
    [Y_test.min(), Y_test.max()],
    [Y_test.min(), Y_test.max()],
    linestyle="--",
)
plt.xlabel("Actual unit sales")
plt.ylabel("Predicted unit sales")
plt.title("Demand model: actual vs predicted")
plt.tight_layout()
plt.savefig(DIRS["reports"] / "actual_vs_predicted.png", dpi=150)
plt.show()

residuals = Y_test - test_predictions
plt.scatter(test_predictions[:5000], residuals[:5000], alpha=0.25)
plt.axhline(0, color="black", linestyle="--")
plt.xlabel("Predicted unit sales")
plt.ylabel("Residual (actual - predicted)")
plt.title("Demand model residual diagnostic")
plt.tight_layout()
plt.savefig(DIRS["reports"] / "demand_residuals.png", dpi=150)
plt.show()

try:
    encoded_names = demand_model.named_steps["preprocessor"].get_feature_names_out()
    importances = demand_model.named_steps["model"].feature_importances_
    feature_importance = (
        pd.DataFrame({"feature": encoded_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(30)
    )
    feature_importance.plot.barh(x="feature", y="importance")
    plt.gca().invert_yaxis()
    plt.title("LightGBM feature importance")
    plt.tight_layout()
    plt.savefig(DIRS["reports"] / "demand_feature_importance.png", dpi=150)
    plt.show()
    (DIRS["artifacts_evaluation"] / "demand_feature_importance.json").write_text(
        json.dumps(feature_importance.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )
except Exception as exc:
    print("Feature-importance export skipped:", exc)

print("Demand metrics:", demand_metrics)
print("Demand model artifact:", demand_path)
""")

markdown("""# SECTION 11 — Model Evaluation and Comparison

Causal estimation and predictive accuracy answer different questions and must not be merged.""")
code("""comparison = {
    "log_log_baseline": {
        "elasticity": baseline_elasticity,
        "assumption": "Observed controls are sufficient; no unobserved confounding.",
    },
    "linear_dml": {
        "training_rows": len(dml_data),
        "artifact": str(dml_path),
        "elasticity_results": dml_elasticity_results,
        "assumption": "Conditional exchangeability, overlap, correct nuisance models.",
    },
    "lightgbm_demand": {
        "metrics": demand_metrics,
        "artifact": str(demand_path),
        "assumption": "Chronological validation represents future-like conditions.",
    },
}

comparison_path = DIRS["artifacts_evaluation"] / "model_comparison.json"
comparison_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
print(json.dumps(comparison, indent=2))
""")

markdown("""# SECTION 12 — Synthetic Causal Validation

This exercise demonstrates confounding on a known synthetic process. It is not evidence about real retail performance.""")
code("""from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(42)
n_synthetic = 10000
confounder = rng.normal(size=n_synthetic)
treatment = 0.8 * confounder + rng.normal(scale=0.5, size=n_synthetic)
true_elasticity = -1.25
outcome = true_elasticity * treatment + 1.2 * confounder + rng.normal(scale=0.5, size=n_synthetic)

naive = LinearRegression().fit(treatment.reshape(-1, 1), outcome)
naive_estimate = float(naive.coef_[0])

synthetic_dml = LinearDML(
    model_y=LGBMRegressor(n_estimators=200, learning_rate=0.05, random_state=42),
    model_t=LGBMRegressor(n_estimators=200, learning_rate=0.05, random_state=42),
    discrete_treatment=False,
    random_state=42,
)
synthetic_dml.fit(outcome, treatment, X=None, W=confounder.reshape(-1, 1))
synthetic_effect = float(synthetic_dml.const_marginal_effect(None).mean())

synthetic_results = {
    "known_true_elasticity": true_elasticity,
    "naive_regression_estimate": naive_estimate,
    "dml_estimate": synthetic_effect,
    "naive_estimation_error": float(naive_estimate - true_elasticity),
    "dml_estimation_error": float(synthetic_effect - true_elasticity),
}
synthetic_path = DIRS["artifacts_evaluation"] / "synthetic_validation.json"
synthetic_path.write_text(json.dumps(synthetic_results, indent=2), encoding="utf-8")
print("Synthetic causal validation:", synthetic_results)
""")

markdown("""# SECTION 13 — Model Saving

This section verifies that every saved artifact exists and can be loaded. It records versions and a model card.""")
code("""import platform

feature_metadata = {
    "baseline_features": formula_terms,
    "dml_control_features": control_columns,
    "dml_effect_modifier_fields": modifier_columns,
    "demand_features": prediction_features,
    "target": unit_col,
    "treatment": "log_shelf_price",
    "outcome": "log_positive_unit_sales",
}
joblib.dump(feature_metadata, DIRS["artifacts_evaluation"] / "feature_column_metadata.joblib")
joblib.dump(COLUMN_MAPPING, DIRS["metadata"] / "preprocessing_configuration.joblib")
joblib.dump(
    {
        "random_seed": 42,
        "train_fraction": 0.70,
        "validation_fraction": 0.15,
        "test_fraction": 0.15,
        "split_type": "chronological",
    },
    DIRS["metadata"] / "training_configuration.joblib",
)

versions = {
    "python": platform.python_version(),
    "pandas": pd.__version__,
    "numpy": np.__version__,
    "scikit_learn": sklearn.__version__,
    "lightgbm": lightgbm.__version__,
    "econml": econml.__version__,
    "statsmodels": statsmodels.__version__,
    "scipy": scipy.__version__,
    "pyarrow": pyarrow.__version__,
}
(DIRS["metadata"] / "library_versions.json").write_text(
    json.dumps(versions, indent=2), encoding="utf-8"
)

model_card = {
    "name": "Dynamic Pricing - DP Initial Models",
    "intended_use": "Historical elasticity research and demand forecasting.",
    "not_intended_use": "Automated customer-specific pricing or causal claims without stronger identification.",
    "data_source": OFFICIAL_SOURCE_URL,
    "training_data": str(panel_path),
    "limitations": [
        "Observational data cannot remove unobserved confounding.",
        "Missing data and source mapping must be independently audited.",
        "No pricing experiment or instrument is assumed.",
        "Future business performance may differ from historical distributions.",
    ],
}
(DIRS["metadata"] / "model_card.json").write_text(
    json.dumps(model_card, indent=2), encoding="utf-8"
)

saved_artifacts = [
    dml_path,
    DIRS["artifacts_causal"] / "dml_effect_modifier_encoder.joblib",
    demand_path,
    baseline_model_path,
    DIRS["artifacts_evaluation"] / "feature_column_metadata.joblib",
    DIRS["artifacts_evaluation"] / "baseline_elasticity.json",
    DIRS["artifacts_evaluation"] / "dml_elasticity_results.json",
    DIRS["artifacts_evaluation"] / "demand_metrics.json",
    DIRS["artifacts_evaluation"] / "synthetic_validation.json",
    DIRS["artifacts_evaluation"] / "model_comparison.json",
    DIRS["metadata"] / "preprocessing_configuration.joblib",
    DIRS["metadata"] / "training_configuration.joblib",
    DIRS["metadata"] / "model_card.json",
]

joblib_reloaded = {}
for artifact in saved_artifacts:
    if not artifact.exists():
        raise RuntimeError(f"Missing artifact: {artifact}")
    if artifact.suffix == ".joblib":
        joblib_reloaded[str(artifact)] = joblib.load(artifact)

print("Verified artifact count:", len(saved_artifacts))
for artifact in saved_artifacts:
    print("-", artifact)

# Small reload and prediction test for the trained demand model.
reloaded_demand = joblib.load(demand_path)
sample_predictions = np.maximum(
    np.expm1(reloaded_demand.predict(X_test.iloc[:5])), 0
)
print("Reloaded demand-model prediction test:", sample_predictions.tolist())

reloaded_baseline = joblib.load(baseline_model_path)
print("Reloaded baseline coefficient:",
      float(reloaded_baseline.params["log_shelf_price"]))

reloaded_dml = joblib.load(dml_path)
reloaded_encoder = joblib.load(
    DIRS["artifacts_causal"] / "dml_effect_modifier_encoder.joblib"
)
print("Reloaded DML type:", type(reloaded_dml).__name__)
print("Reloaded modifier encoder type:", type(reloaded_encoder).__name__)

inference_sample = dml_data[modifier_columns].head(5).copy()
for column in modifier_columns:
    inference_sample[column] = (
        inference_sample[column].astype("string").fillna("__UNKNOWN__")
        .str.strip().replace("", "__UNKNOWN__").astype(str)
    )
encoded_inference_sample = reloaded_encoder.transform(inference_sample)
sample_t0 = dml_data["log_shelf_price"].head(5).to_numpy()
sample_t1 = sample_t0 + np.log(1.01)
sample_dml_effect = reloaded_dml.effect(
    X=encoded_inference_sample,
    T0=sample_t0,
    T1=sample_t1,
)
sample_baseline_prediction = reloaded_baseline.predict(
    positive_data.head(5)
)
print("Reloaded baseline prediction test:",
      np.asarray(sample_baseline_prediction).tolist())
print("Reloaded DML 1-percent effect test:",
      np.asarray(sample_dml_effect).reshape(-1).tolist())
print("Reloaded encoder transformed shape:",
      encoded_inference_sample.shape)
""")

markdown("""# SECTION 14 — Final Training Report

The report is generated from actual execution state and does not invent successful acquisition or model results.""")
code("""report_lines = [
    "# Dynamic Pricing - DP Training Report",
    "",
    f"Generated: {datetime.now(timezone.utc).isoformat()}",
    "",
    "## Dataset",
    f"- Official source: {OFFICIAL_SOURCE_URL}",
    f"- Raw archive: {RAW_PATH if RAW_PATH.exists() else 'Not acquired'}",
    f"- Processed panel: {panel_path}",
    f"- Processed rows: {len(panel):,}",
    f"- Unique products: {panel[product_col].nunique():,}",
    f"- Unique stores: {panel[store_col].nunique():,}",
    "",
    "## Data quality",
    json.dumps(quality, indent=2),
    "",
    "## Baseline elasticity",
    json.dumps(baseline_elasticity, indent=2),
    "",
    "## DML elasticity",
    json.dumps(dml_elasticity_results, indent=2),
    "",
    "## Demand prediction",
    json.dumps(demand_metrics, indent=2),
    "",
    "## Synthetic validation",
    json.dumps(synthetic_results, indent=2),
    "",
    "## Artifacts",
]
for artifact in saved_artifacts:
    report_lines.append(f"- {artifact}")
report_lines += [
    "",
    "## Limitations",
    "- DML estimates are not experimentally proven causal effects.",
    "- Unobserved confounding, selection, and policy effects may remain.",
    "- Log-sales excludes zero or missing observations unless explicitly modeled.",
    "- Final interpretation requires source-data mapping and econometric review.",
]

report_path = DIRS["reports"] / "DP_training_report.md"
report_path.write_text("\\n".join(report_lines), encoding="utf-8")
print("Final report:", report_path)
print(report_path.read_text(encoding="utf-8"))
""")

NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
notebook.metadata["colab"] = {"name": "DP_01_Model_Training.ipynb"}
notebook.metadata["nbformat"] = 4
notebook.metadata["nbformat_minor"] = 5

# Preserve inspection outputs, but invalidate every result that depends on the
# cleaned panel. Downstream outputs cannot remain valid when cleaning changes.
if NOTEBOOK_PATH.exists():
    previous_notebook = nbf.read(NOTEBOOK_PATH, as_version=4)
    previous_outputs = {}
    for previous_cell in previous_notebook.cells:
        key = (previous_cell.cell_type, previous_cell.source)
        previous_outputs[key] = (
            previous_cell.get("execution_count"),
            copy.deepcopy(previous_cell.get("outputs", [])),
        )
    invalidate_downstream = False
    for current_cell in notebook.cells:
        if (
            current_cell.cell_type == "markdown"
            and current_cell.source.lstrip().startswith("# SECTION 5")
        ):
            invalidate_downstream = True
            continue
        key = (current_cell.cell_type, current_cell.source)
        if not invalidate_downstream and key in previous_outputs:
            execution_count, outputs = previous_outputs[key]
            if current_cell.cell_type == "code":
                current_cell["execution_count"] = execution_count
                current_cell["outputs"] = outputs

with NOTEBOOK_PATH.open("w", encoding="utf-8") as handle:
    nbf.write(notebook, handle)

print(f"Created {NOTEBOOK_PATH}")
