# Reports directory

Generated training reports are written to Google Drive under:

`MyDrive/Dynamic_Pricing_DP/reports/`

This directory is only for small local report exports that do not contain sensitive or raw data.

The Colab workflows write durable outputs to separate Google Drive folders:

- `MyDrive/Dynamic_Pricing_DP/reports/demand_backtesting/` for DP_03 historical evaluation.
- `MyDrive/Dynamic_Pricing_DP/reports/demand_calibration/` for DP_04 diagnostics and the separate experimental candidate.

DP_04 must not write to or replace DP_03 outputs.
