# Disaster Recovery

## PostgreSQL

Use environment-provided credentials and a disposable database for restore tests.

Backup (PowerShell-safe binary output; do not redirect a custom-format dump with
PowerShell's `>` operator because Windows PowerShell may transcode native output):

```powershell
@'
from pathlib import Path
import subprocess

target = Path("dynamic_pricing.dump")
partial = target.with_suffix(target.suffix + ".partial")
if target.exists() or partial.exists():
    raise SystemExit("Refusing to overwrite an existing backup or partial file.")
try:
    with partial.open("xb") as output:
        subprocess.run(
            ["docker", "compose", "exec", "-T", "database", "pg_dump", "-U", "dp_app", "-d", "dynamic_pricing", "-Fc"],
            stdout=output,
            check=True,
        )
    if partial.stat().st_size == 0:
        raise RuntimeError("Database dump is empty.")
    partial.replace(target)
except Exception:
    partial.unlink(missing_ok=True)
    raise
print(f"Backup created: {target} ({target.stat().st_size} bytes)")
'@ | python -
```

Restore only into a newly created disposable database:

```powershell
docker compose exec -T database createdb -U dp_app dynamic_pricing_restore
@'
from pathlib import Path
import subprocess

source = Path("dynamic_pricing.dump")
if not source.is_file() or source.stat().st_size == 0:
    raise SystemExit("A non-empty backup file is required.")
with source.open("rb") as backup:
    subprocess.run(
        ["docker", "compose", "exec", "-T", "database", "pg_restore", "-U", "dp_app", "-d", "dynamic_pricing_restore", "--no-owner", "--no-privileges"],
        stdin=backup,
        check=True,
    )
print("Restore command completed. Validate tables and row counts in the disposable database.")
'@ | python -
```

The examples assume the default `DP_DB_USER=dp_app`. If `DP_DB_USER` is changed,
use that configured role in the `pg_dump`, `createdb`, and `pg_restore` argument
lists. Keep the dump encrypted and access-controlled; it may contain sensitive
operational information.

Do not run a destructive restore against an existing production database.

## Private artifacts

Back up the private artifact root using provider-native versioning or encrypted storage. After restoration, rerun the external-manifest and payload hash verifier. Do not restore a partial baseline model or any partial rclone file.

## Status

Backup execution and restore execution are NOT_VERIFIED until performed in a disposable environment.
