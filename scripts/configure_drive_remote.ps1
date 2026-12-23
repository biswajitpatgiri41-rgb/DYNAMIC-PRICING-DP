param()
$ErrorActionPreference = "Stop"
$rclone = Get-Command rclone -ErrorAction SilentlyContinue
if (-not $rclone) { Write-Error "rclone is not installed or not on PATH."; exit 2 }
$remotes = & rclone listremotes
if ($remotes -contains "gdrive:") {
  Write-Host "The existing rclone remote 'gdrive' was found. It was not modified."
  exit 0
}
Write-Host "No rclone remote named 'gdrive' exists."
Write-Host "Run: rclone config"
Write-Host "Choose: n -> name gdrive -> Google Drive -> application credentials optional -> scope drive.readonly -> no advanced config -> y for authentication"
Write-Host "Complete Google's interactive OAuth flow in the browser. Never provide refresh tokens or client secrets in chat."
exit 3
