"""
migrate.py — Database migration runner
=======================================
Applies or rolls back SQL migration files from database/migrations/.

Usage
-----
  python scripts/migrate.py up              # apply all pending migrations
  python scripts/migrate.py up 001          # apply only migration 001
  python scripts/migrate.py status          # show which migrations are applied
  python scripts/migrate.py down 001        # NOT YET IMPLEMENTED

How it works
------------
A `schema_migrations` table tracks which migrations have been applied.
Each migration file is named NNN_description.sql and applied in order.
"""

import os
import sys
import argparse
import pymysql
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "../.env"))

MIGRATIONS_DIR = os.path.join(os.path.dirname(__file__), "../database/migrations")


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


def ensure_migrations_table(cursor):
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version     VARCHAR(10)  NOT NULL,
            filename    VARCHAR(100) NOT NULL,
            applied_at  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (version)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """)


def applied_versions(cursor) -> set:
    cursor.execute("SELECT version FROM schema_migrations")
    return {row[0] for row in cursor.fetchall()}


def apply_migration(cursor, filepath: str, version: str):
    print(f"  → Applying {os.path.basename(filepath)} ...", end=" ")
    with open(filepath, "r", encoding="utf-8") as f:
        sql = f.read()
    # Execute statement-by-statement (skip empty / comment-only blocks)
    for statement in sql.split(";"):
        stmt = statement.strip()
        if stmt and not stmt.startswith("--"):
            cursor.execute(stmt)
    cursor.execute(
        "INSERT IGNORE INTO schema_migrations (version, filename) VALUES (%s, %s)",
        (version, os.path.basename(filepath)),
    )
    print("done")


def cmd_up(target_version: str | None = None):
    conn = get_connection()
    cursor = conn.cursor()
    ensure_migrations_table(cursor)
    applied = applied_versions(cursor)

    files = sorted(
        f for f in os.listdir(MIGRATIONS_DIR)
        if f.endswith(".sql")
    )

    applied_count = 0
    for filename in files:
        version = filename.split("_")[0]
        if target_version and version != target_version:
            continue
        if version in applied:
            continue
        filepath = os.path.join(MIGRATIONS_DIR, filename)
        apply_migration(cursor, filepath, version)
        applied_count += 1

    if applied_count == 0:
        print("  All migrations already applied.")
    else:
        print(f"\n✓ {applied_count} migration(s) applied.")
    cursor.close()
    conn.close()


def cmd_status():
    conn = get_connection()
    cursor = conn.cursor()
    ensure_migrations_table(cursor)
    applied = applied_versions(cursor)

    files = sorted(f for f in os.listdir(MIGRATIONS_DIR) if f.endswith(".sql"))
    print(f"\n{'VERSION':<10} {'STATUS':<12} FILENAME")
    print("-" * 60)
    for filename in files:
        version = filename.split("_")[0]
        status = "applied" if version in applied else "pending"
        print(f"{version:<10} {status:<12} {filename}")
    cursor.close()
    conn.close()


def main():
    parser = argparse.ArgumentParser(description="Smart Attendance DB migration runner")
    parser.add_argument("command", choices=["up", "status", "down"],
                        help="Migration command")
    parser.add_argument("version", nargs="?", default=None,
                        help="Target migration version (e.g. 001)")
    args = parser.parse_args()

    if args.command == "up":
        cmd_up(args.version)
    elif args.command == "status":
        cmd_status()
    elif args.command == "down":
        print("Rollback not yet implemented — run the DOWN section of the SQL file manually.")
        sys.exit(1)


if __name__ == "__main__":
    main()
