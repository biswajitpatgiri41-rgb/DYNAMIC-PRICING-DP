param(
  [string]$Destination = "$env:LOCALAPPDATA\DynamicPricingDP\private\Dynamic_Pricing_DP"
)
$ErrorActionPreference = "Stop"
$paths = @{
  # DP_ARTIFACT_ROOT must be the project root because the registry resolves
  # artifacts/... and reports/... relative to this directory.
  artifact = $Destination
  # The clean product-store-week panel is stored under datasets/processed.
  data = Join-Path $Destination "datasets/processed"
  support = Join-Path $Destination "reports/causal_validation/audited_v2"
  manifest = Join-Path $Destination "reports/causal_validation"
}
foreach ($pair in $paths.GetEnumerator()) {
  if (-not (Test-Path $pair.Value)) { Write-Error "Missing private root '$($pair.Value)'"; exit 1 }
}
$env:DP_ARTIFACT_ROOT = $paths.artifact
$env:DP_DATA_ROOT = $paths.data
$env:DP_SUPPORT_ROOT = $paths.support
$env:DP_MANIFEST_ROOT = $paths.manifest
[Environment]::SetEnvironmentVariable("DP_ARTIFACT_ROOT", $paths.artifact, "User")
[Environment]::SetEnvironmentVariable("DP_DATA_ROOT", $paths.data, "User")
[Environment]::SetEnvironmentVariable("DP_SUPPORT_ROOT", $paths.support, "User")
[Environment]::SetEnvironmentVariable("DP_MANIFEST_ROOT", $paths.manifest, "User")
python (Join-Path $PSScriptRoot "check_production_artifacts.py")
