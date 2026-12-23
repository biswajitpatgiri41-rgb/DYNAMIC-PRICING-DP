# PostgreSQL Backup and Restore

## Backup

```powershell
$env:POSTGRES_PASSWORD="<strong-random-password>"
docker compose exec -T database pg_dump -U dp_app -d dynamic_pricing -Fc > dynamic_pricing.dump
```

## Restore

```powershell
docker compose exec -T database pg_restore -U dp_app -d dynamic_pricing --clean --if-exists < dynamic_pricing.dump
```

Test restoration against a disposable database before production use. Never restore directly over a live database without a maintenance window and a verified backup.

## Migration

```powershell
$env:DP_DATABASE_URL="<postgresql-url>"
$env:PYTHONPATH="$PWD\services\api"
python -m alembic upgrade head
python -m alembic downgrade base
python -m alembic upgrade head
```

## Artifact backup

Back up private artifact storage and trusted checksum manifests using provider-native versioning. The repository must not contain model binaries or raw data.
