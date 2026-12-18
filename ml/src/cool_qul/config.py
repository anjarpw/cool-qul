"""Settings shared with the Next.js app, from the repo-root .env file.

Values already set in the environment win over the file. Relative RECORDS_DIR is resolved
against the repo root, so Python and Next.js always mean the same folder.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]          # .../cool-qul


def load_env(path: Path = REPO_ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def records_dir() -> Path:
    p = Path(os.environ.get("RECORDS_DIR", "ml/data/records"))
    return p if p.is_absolute() else REPO_ROOT / p
