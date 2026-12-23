param(
  [string]$Destination = "$env:LOCALAPPDATA\DynamicPricingDP\private\Dynamic_Pricing_DP"
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command rclone -ErrorAction SilentlyContinue)) { Write-Error "rclone 1.75.2 or compatible is required."; exit 2 }
$remotes = & rclone listremotes
if ($remotes -notcontains "gdrive:") { Write-Error "The 'gdrive' remote is not configured. Run scripts\configure_drive_remote.ps1."; exit 3 }
Write-Host "Source listing:"
& rclone lsf "gdrive:Dynamic_Pricing_DP/" --dirs-only
New-Item -ItemType Directory -Force $Destination | Out-Null
$folders = @("datasets/processed","artifacts/demand_model","artifacts/causal_model","artifacts/evaluation","metadata","reports/causal_validation/audited_v2","reports/causal_validation")
foreach ($folder in $folders) {
  $source = "gdrive:Dynamic_Pricing_DP/$folder"
  $target = Join-Path $Destination $folder
  New-Item -ItemType Directory -Force $target | Out-Null
  & rclone copy $source $target --drive-skip-gdocs --checksum --transfers 2 --checkers 4
  if ($LASTEXITCODE -ne 0) { throw "rclone copy failed for $source" }
}
Write-Host "Copied privately to $Destination"
