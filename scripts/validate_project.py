import ast
import json
from pathlib import Path

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATHS = sorted((PROJECT_ROOT / "notebooks").glob("*.ipynb"))

if not NOTEBOOK_PATHS:
    raise SystemExit(f"No notebooks found in {PROJECT_ROOT / 'notebooks'}.")

for notebook_path in NOTEBOOK_PATHS:
    notebook = nbf.read(notebook_path, as_version=4)
    nbf.validate(notebook)

    syntax_errors = []
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        try:
            ast.parse(cell.source)
        except SyntaxError as exc:
            syntax_errors.append((index, str(exc)))

    if syntax_errors:
        raise SystemExit(f"{notebook_path.name} code syntax errors: {syntax_errors}")

    print(
        f"Validated {notebook_path.name}: "
        f"{len(notebook.cells)} cells, "
        f"{sum(cell.cell_type == 'code' for cell in notebook.cells)} code cells."
    )
