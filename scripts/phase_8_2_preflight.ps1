$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
Write-Host "Running research tests..."
python -m unittest discover -s tests -p "test_*.py"
Write-Host "Running API tests..."
python -m unittest discover -s services/api/tests -p "test_*.py"
Write-Host "Running frontend lint..."
Push-Location apps/web
npm run lint
npm run build
Pop-Location
Write-Host "Running artifact preflight..."
python scripts/check_production_artifacts.py
