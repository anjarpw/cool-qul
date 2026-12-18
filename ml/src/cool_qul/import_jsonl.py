"""Copy the rows of RECORDS_DIR/metadata.jsonl into MySQL (for switching from file to MySQL).

    python -m cool_qul.import_jsonl            # shows what it would do
    python -m cool_qul.import_jsonl --apply    # does it

Needs MYSQL_* in the repo-root .env. Creates the tables if needed. Rows already in MySQL
(same record_id) are skipped, so it is safe to run twice. The .jsonl file is not changed.
The prompts table is filled from PROMPTS_FILE when the server first starts with MySQL.
"""

import argparse
import json
import os

from .config import load_env, records_dir
from .storage import COLUMNS, MySQLBackend, ensure_schema


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--apply", action="store_true", help="write to MySQL (default: only report)")
    a = p.parse_args()

    load_env()
    if not os.environ.get("MYSQL_HOST"):
        raise SystemExit("MYSQL_HOST is empty: set the MYSQL_* values in the repo-root .env first")
    path = records_dir() / "metadata.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    ensure_schema()
    mysql = MySQLBackend()
    have = {r["record_id"] for r in mysql.rows()}
    new = [r for r in rows if r["record_id"] not in have]
    missing = [r for r in new if not (records_dir() / r["path_to_wav"]).exists()]
    print(f"{path}: {len(rows)} rows, {len(rows) - len(new)} already in MySQL, {len(new)} to copy")
    if missing:
        print(f"note: {len(missing)} of them have no .wav file on disk (copied anyway)")
    if not a.apply:
        print("nothing written; run again with --apply")
        return
    for r in new:
        mysql.insert({c: r.get(c) for c in COLUMNS})
    print(f"copied {len(new)} rows")


if __name__ == "__main__":
    main()
