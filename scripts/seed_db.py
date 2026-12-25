"""
seed_db.py — Database seed runner
===================================
Runs all SQL seed files in database/seeds/ in filename order.

Usage
-----
  python scripts/seed_db.py           # run all seeds
  python scripts/seed_db.py 01        # run only seeds starting with "01"
"""

import os
import sys
import argparse
import pymysql
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "../.env"))

SEEDS_DIR = os.path.join(os.path.dirname(__file__), "../database/seeds")


def get_connection():
    return pymysql.connect(
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", 3306)),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DATABASE", "smart_attendance"),
        charset="utf8mb4",
        autocommit=True,
    )


def run_seed(cursor, filepath: str):
    print(f"  → Seeding {os.path.basename(filepath)} ...", end=" ")
    with open(filepath, "r", encoding="utf-8") as f:
        sql = f.read()
    for statement in sql.split(";"):
        stmt = statement.strip()
        if stmt and not stmt.startswith("--"):
            cursor.execute(stmt)
    print("done")


def main():
    parser = argparse.ArgumentParser(description="Smart Attendance DB seed runner")
    parser.add_argument("prefix", nargs="?", default=None,
                        help="Run only seeds starting with this prefix (e.g. '01')")
    args = parser.parse_args()

    conn = get_connection()
    cursor = conn.cursor()

    files = sorted(f for f in os.listdir(SEEDS_DIR) if f.endswith(".sql"))
    count = 0
    for filename in files:
        if args.prefix and not filename.startswith(args.prefix):
            continue
        run_seed(cursor, os.path.join(SEEDS_DIR, filename))
        count += 1

    print(f"\n✓ {count} seed file(s) applied.")
    cursor.close()
    conn.close()


if __name__ == "__main__":
    main()
