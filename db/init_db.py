"""Initialise a SQLite database for the Taobao dataset.

The schema mirrors the data structures consumed by the sequential
recommendation models configured in:

    configs/taobao_caser.yaml
    configs/taobao_clsr.yaml
    configs/taobao_comi.yaml
    configs/taobao_dfn.yaml

Usage
-----
    python db/init_db.py                        # creates db/taobao.db
    python db/init_db.py --db /tmp/custom.db    # custom path
    python db/init_db.py --load data/taobao     # also load data from flat files

The ``--load`` flag reads the vocabulary pickle files and
the train/valid/test flat files produced by the FRec data pipeline and
populates every table.
"""

import argparse
import os
import pickle
import sqlite3
import sys

_SCHEMA_FILE = os.path.join(os.path.dirname(__file__), "schema.sql")
_DEFAULT_DB = os.path.join(os.path.dirname(__file__), "taobao.db")


def _read_schema() -> str:
    with open(_SCHEMA_FILE, "r") as fh:
        return fh.read()


def init_database(db_path: str) -> sqlite3.Connection:
    """Create (or open) the database and apply the schema."""
    conn = sqlite3.connect(db_path)
    conn.executescript(_read_schema())
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.commit()
    return conn


def _load_vocab(pkl_path: str) -> dict:
    with open(pkl_path, "rb") as fh:
        return pickle.load(fh)


def _populate_vocab_table(
    conn: sqlite3.Connection,
    table: str,
    id_col: str,
    hash_col: str,
    vocab: dict,
) -> None:
    conn.executemany(
        f"INSERT OR IGNORE INTO {table} ({hash_col}, {id_col}) VALUES (?, ?)",
        [(k, v) for k, v in vocab.items()],
    )


def _parse_data_line(line: str, userdict: dict, itemdict: dict, catedict: dict):
    """Parse a single TSV line (same logic as SequentialIterator.parser_one_line)."""
    cols = line.strip().split("\t")
    if len(cols) < 8:
        return None

    label = int(cols[0])
    user_id = userdict.get(cols[1], 0)
    item_id = itemdict.get(cols[2], 0)
    category_id = catedict.get(cols[3], 0)
    operation_time = float(cols[4])

    item_hist = [itemdict.get(i, 0) for i in cols[5].split(",")]
    cate_hist = [catedict.get(c, 0) for c in cols[6].split(",")]
    time_hist = [float(t) for t in cols[7].split(",")]

    return label, user_id, item_id, category_id, operation_time, item_hist, cate_hist, time_hist


def load_data(conn: sqlite3.Connection, data_dir: str) -> None:
    """Load vocabulary files and interaction data into the database."""
    user_vocab_path = os.path.join(data_dir, "user_vocab.pkl")
    item_vocab_path = os.path.join(data_dir, "item_vocab.pkl")
    cate_vocab_path = os.path.join(data_dir, "category_vocab.pkl")

    for path in (user_vocab_path, item_vocab_path, cate_vocab_path):
        if not os.path.exists(path):
            print(f"Warning: {path} not found, skipping vocabulary load.")
            return

    userdict = _load_vocab(user_vocab_path)
    itemdict = _load_vocab(item_vocab_path)
    catedict = _load_vocab(cate_vocab_path)

    _populate_vocab_table(conn, "users", "user_id", "user_hash", userdict)
    _populate_vocab_table(conn, "items", "item_id", "item_hash", itemdict)
    _populate_vocab_table(conn, "categories", "category_id", "category_hash", catedict)
    conn.commit()

    for split in ("train_data", "valid_data", "test_data"):
        fpath = os.path.join(data_dir, split)
        if not os.path.exists(fpath):
            print(f"Warning: {fpath} not found, skipping.")
            continue

        interaction_rows = []
        history_rows = []
        with open(fpath, "r") as fh:
            for line in fh:
                parsed = _parse_data_line(line, userdict, itemdict, catedict)
                if parsed is None:
                    continue
                label, user_id, item_id, cat_id, op_time, item_hist, cate_hist, time_hist = parsed
                interaction_rows.append((label, user_id, item_id, cat_id, op_time))
                for pos, (h_item, h_cate, h_time) in enumerate(
                    zip(item_hist, cate_hist, time_hist)
                ):
                    history_rows.append((user_id, h_item, h_cate, h_time, pos))

        conn.executemany(
            "INSERT INTO interactions (label, user_id, item_id, category_id, operation_time) "
            "VALUES (?, ?, ?, ?, ?)",
            interaction_rows,
        )
        conn.executemany(
            "INSERT INTO user_item_history (user_id, item_id, category_id, timestamp, position) "
            "VALUES (?, ?, ?, ?, ?)",
            history_rows,
        )
        conn.commit()
        print(f"Loaded {len(interaction_rows)} interactions and "
              f"{len(history_rows)} history rows from {split}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialise the Taobao dataset database.")
    parser.add_argument("--db", default=_DEFAULT_DB, help="Path to the SQLite database file.")
    parser.add_argument("--load", default=None, help="Path to the Taobao data directory to load.")
    args = parser.parse_args()

    conn = init_database(args.db)
    print(f"Database initialised at {args.db}")

    if args.load:
        load_data(conn, args.load)

    conn.close()


if __name__ == "__main__":
    main()
