"""Step 1 - ETL + document processing + data quality.
Reads .txt files -> cleans -> splits into chunks -> checks quality -> loads into SQLite.
Run: python etl.py
"""
import glob
import os
import sqlite3

from common import load_config


def extract(folder):
    """Extract: read every .txt file."""
    docs = []
    for path in glob.glob(os.path.join(folder, "*.txt")):
        with open(path, encoding="utf-8") as f:
            docs.append((os.path.basename(path), f.read()))
    return docs


def transform(docs, size):
    """Transform: clean whitespace and split into chunks of ~size characters."""
    rows = []
    for source, text in docs:
        text = " ".join(text.split())
        for i in range(0, len(text), size):
            rows.append((source, text[i:i + size].strip()))
    return rows


def check_quality(rows):
    """Data quality: drop empty and duplicate chunks."""
    seen, clean = set(), []
    for source, text in rows:
        if text and text not in seen:
            seen.add(text)
            clean.append((source, text))
    print(f"Quality check: kept {len(clean)} of {len(rows)} chunks")
    return clean


def load(rows, db_path):
    """Load: write chunks to SQLite (SQL)."""
    con = sqlite3.connect(db_path)
    con.execute("DROP TABLE IF EXISTS chunks")
    con.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, source TEXT, text TEXT)")
    con.executemany("INSERT INTO chunks (source, text) VALUES (?, ?)", rows)
    con.commit()
    con.close()


if __name__ == "__main__":
    cfg = load_config()
    docs = extract(cfg["docs_folder"])
    rows = check_quality(transform(docs, cfg["chunk_size"]))
    load(rows, cfg["db_path"])
    print(f"Loaded {len(rows)} chunks into {cfg['db_path']}")
