"""
init_db.py — One-shot database initialisation
===============================================
Creates the database (if it doesn't exist) and applies all
migrations.  Run this once before starting the application.

Usage
-----
  python scripts/init_db.py
  python scripts/init_db.py --seed          # also run seed files
  python scripts/init_db.py --seed --drop   # drop & recreate (dev only!)
"""

import os
import sys
import argparse
import pymysql
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "../.env"))


def get_connection(with_db: bool = True):
    return pymysql.connect(
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", 3306)),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DATABASE", "smart_attendance") if with_db else None,
        charset="utf8mb4",
        autocommit=True,
    )


def create_database(drop: bool = False):
    db_name = os.getenv("MYSQL_DATABASE", "smart_attendance")
    conn = get_connection(with_db=False)
    cursor = conn.cursor()
    if drop:
        print(f"  ⚠  Dropping database '{db_name}' ...")
        cursor.execute(f"DROP DATABASE IF EXISTS `{db_name}`")
    cursor.execute(
        f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
        "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
    )
    print(f"  ✓ Database '{db_name}' ready.")
    cursor.close()
    conn.close()


def main():
    parser = argparse.ArgumentParser(description="Initialise Smart Attendance database")
    parser.add_argument("--seed", action="store_true", help="Run seed files after migrations")
    parser.add_argument("--drop", action="store_true",
                        help="Drop and recreate the DB (⚠ destructive — dev only)")
    args = parser.parse_args()

    if args.drop:
        confirm = input("⚠  This will ERASE all data. Type 'yes' to confirm: ").strip()
        if confirm.lower() != "yes":
            print("Aborted.")
            sys.exit(0)

    print("\n[1/3] Creating database...")
    create_database(drop=args.drop)

    print("\n[2/3] Applying migrations...")
    # Import and run migrate.cmd_up() directly
    sys.path.insert(0, os.path.dirname(__file__))
    from migrate import cmd_up
    cmd_up()

    if args.seed:
        print("\n[3/3] Running seed files...")
        from seed_db import main as seed_main
        seed_main()
    else:
        print("\n[3/3] Skipping seeds (use --seed to include them).")

    print("\n✓ Database initialisation complete.")


if __name__ == "__main__":
    main()
