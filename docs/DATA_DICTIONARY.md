# Data Dictionary

This dictionary is intentionally populated only after inspection of the original files. The notebook must not guess source column names.

## Required concept mapping

| Concept | Candidate source fields | Required status | Notes |
|---|---|---|---|
| Product identifier | UPC | Required | Standard unique product code; preserve identifiers as strings |
| Store identifier | STORE_NUM | Required | Unique store identifier; preserve identifiers as strings |
| Time/week | WEEK_END_DATE | Required | Actual week-ending date; 156 weeks |
| Unit quantity/demand | UNITS | Required | Units sold; positive observations for log-demand analysis; zeros retained for prediction |
| Actual/selling/shelf price | PRICE | Required | Actual amount charged at shelf; treatment in DML |
| Base price | BASE_PRICE | Preferred | Base price of item; documented as a source-supported control |
| Promotion indicator | FEATURE | Preferred | Circular feature indicator; 1 if in circular |
| In-store display | DISPLAY | Preferred | Display indicator |
| Temporary price reduction | TPR_ONLY | Preferred | Shelf-tag-only temporary price reduction |
| Product category/characteristics | CATEGORY, SUB_CATEGORY, DESCRIPTION, PRODUCT_SIZE | Preferred | Joined from dh Products Lookup by UPC |
| Store characteristics | SEG_VALUE_NAME, ADDRESS_STATE_PROV_CODE, SALES_AREA_SIZE_NUM | Preferred | Joined from dh Store Lookup by STORE_NUM |

## Transaction sheet

The `dh Transaction Data` sheet contains 524,950 data records at product-store-week grain. Key fields are `WEEK_END_DATE`, `STORE_NUM`, `UPC`, `UNITS`, `PRICE`, `BASE_PRICE`, `FEATURE`, `DISPLAY`, and `TPR_ONLY`.

Zero-sales observations are not missing observations and must be retained in the cleaned panel. They are excluded from positive-demand log elasticity models, with the exclusion reported. The five zero-sales rows in this dataset have missing shelf price, so they cannot enter the current demand model without imputing a predictor.

## Mapping rules

The notebook contains an editable `COLUMN_MAPPING` dictionary. It must be confirmed against every discovered sheet and workbook. Missing or ambiguous required fields raise an explicit error and stop processing.

## Excluded concepts

No competitor prices, manufacturing costs, inventory levels, or causal instruments are assumed unless found in the actual source.

The optimizer requires unit cost and candidate prices as explicit external scenario inputs; neither is inferred from this dataset. Optional inventory is also an external input. The workflow does not impute these absent business quantities.
