"""Build or validate the cleaned SQLite database from the supplied CSV pack."""
from __future__ import annotations

import csv
import os
import sqlite3
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
EXPECTED = {
    "regions": ["region_id", "region_name", "sales_head", "target_2024"],
    "customers": ["customer_id", "company_name", "country", "city", "region_id", "segment", "joined_on"],
    "products": ["product_id", "product_name", "category", "list_price"],
    "orders": ["order_id", "customer_id", "order_date", "status", "sales_channel", "total_amount"],
    "order_items": ["order_item_id", "order_id", "product_id", "quantity", "unit_price", "line_total"],
}
DDL = """
CREATE TABLE regions(region_id TEXT PRIMARY KEY, region_name TEXT NOT NULL, sales_head TEXT NOT NULL, target_2024 REAL);
CREATE TABLE customers(customer_id TEXT PRIMARY KEY, company_name TEXT NOT NULL, country TEXT NOT NULL, city TEXT NOT NULL, region_id TEXT NOT NULL REFERENCES regions(region_id), segment TEXT NOT NULL, joined_on TEXT);
CREATE TABLE products(product_id TEXT PRIMARY KEY, product_name TEXT NOT NULL, category TEXT NOT NULL, list_price REAL NOT NULL);
CREATE TABLE orders(order_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL REFERENCES customers(customer_id), order_date TEXT NOT NULL, status TEXT NOT NULL, sales_channel TEXT NOT NULL, total_amount REAL NOT NULL);
CREATE TABLE order_items(order_item_id INTEGER PRIMARY KEY, order_id TEXT NOT NULL REFERENCES orders(order_id), product_id TEXT NOT NULL REFERENCES products(product_id), quantity INTEGER NOT NULL, unit_price REAL NOT NULL, line_total REAL NOT NULL);
CREATE INDEX idx_orders_date ON orders(order_date);
CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_items_order ON order_items(order_id);
"""


def database_path() -> Path:
    url = make_url(os.getenv("DATABASE_URL", "sqlite:///kaveri.db"))
    if url.get_backend_name() != "sqlite":
        raise ValueError("Midstone 5 database setup currently requires SQLite DATABASE_URL")
    name = url.database or "kaveri.db"
    path = Path(name)
    return path if path.is_absolute() else ROOT / path


def _clean_rows(table: str) -> list[dict[str, str]]:
    path = ROOT / "data" / f"{table}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file is missing: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or [f.strip() for f in reader.fieldnames] != EXPECTED[table]:
            raise ValueError(f"{path.name} headers do not match the required {table} schema")
        unique: dict[tuple[str, ...], dict[str, str]] = {}
        for row in reader:
            cleaned = {key: (value or "").strip() for key, value in row.items()}
            if table == "orders":
                original = cleaned["order_date"]
                for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d"):
                    try:
                        cleaned["order_date"] = datetime.strptime(original, fmt).strftime("%Y-%m-%d")
                        break
                    except ValueError:
                        continue
                else:
                    raise ValueError(f"Unrecognized order_date value in orders.csv: {original!r}")
            key = tuple(cleaned[column] for column in EXPECTED[table])
            unique.setdefault(key, cleaned)
    return list(unique.values())


def validate_database(path: Path | None = None) -> dict[str, int]:
    path = path or database_path()
    if not path.is_file():
        raise FileNotFoundError(f"Database not found: {path}")
    with sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) as con:
        tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if set(EXPECTED) - tables:
            raise ValueError(f"Database is missing required tables: {sorted(set(EXPECTED) - tables)}")
        for table, columns in EXPECTED.items():
            actual = [row[1] for row in con.execute(f'PRAGMA table_info("{table}")')]
            if actual != columns:
                raise ValueError(f"Unexpected columns for {table}: {actual}")
        counts = {table: con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] for table in EXPECTED}
        if counts["customers"] != 128:
            raise ValueError(f"Expected 128 cleaned customers, found {counts['customers']}")
        for table, columns in EXPECTED.items():
            selected = ", ".join(f'"{column}"' for column in columns)
            duplicates = con.execute(f'SELECT COUNT(*) FROM (SELECT {selected}, COUNT(*) n FROM "{table}" GROUP BY {selected} HAVING n > 1)').fetchone()[0]
            if duplicates:
                raise ValueError(f"{table} contains {duplicates} exact duplicate group(s)")
        bad_dates = con.execute("SELECT COUNT(*) FROM orders WHERE order_date NOT GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'").fetchone()[0]
        if bad_dates:
            raise ValueError(f"Found {bad_dates} orders with non-standard dates")
        fk_errors = con.execute("PRAGMA foreign_key_check").fetchall()
        if fk_errors:
            raise ValueError(f"Database has invalid foreign keys: {fk_errors[:5]}")
    return counts


def ensure_database() -> Path:
    path = database_path()
    if path.exists():
        validate_database(path)
        return path
    rows = {table: _clean_rows(table) for table in EXPECTED}
    if len(rows["customers"]) != 128:
        raise ValueError(f"Cleaned input has {len(rows['customers'])} customers; expected exactly 128")
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    try:
        con.execute("PRAGMA foreign_keys=ON")
        con.executescript(DDL)
        for table, columns in EXPECTED.items():
            placeholders = ",".join("?" for _ in columns)
            records = []
            for row in rows[table]:
                values: list[object] = [row[column] for column in columns]
                numeric = {
                    "regions": {"target_2024"}, "products": {"list_price"},
                    "orders": {"total_amount"}, "order_items": {"order_item_id", "quantity", "unit_price", "line_total"},
                }.get(table, set())
                for idx, column in enumerate(columns):
                    if column in numeric:
                        values[idx] = int(values[idx]) if column in {"order_item_id", "quantity"} else float(values[idx])
                records.append(tuple(values))
            con.executemany(f'INSERT INTO "{table}" ({", ".join(columns)}) VALUES ({placeholders})', records)
        con.commit()
    except Exception:
        con.rollback()
        con.close()
        path.unlink(missing_ok=True)
        raise
    finally:
        try:
            con.close()
        except Exception:
            pass
    validate_database(path)
    return path


if __name__ == "__main__":
    print(f"Database ready: {ensure_database()}")
