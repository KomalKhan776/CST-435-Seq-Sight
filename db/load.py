"""Load the IMDB corpus into the Supabase `sequences` table.

Source: the Keras-hosted copy of the Large Movie Review Dataset (Maas et al., 2011),
https://storage.googleapis.com/tensorflow/tf-keras-datasets/imdb.npz + imdb_word_index.json.
Each review is stored as lowercased words with punctuation removed (that is how Keras ships it;
the word sequence is otherwise identical to the original). Splits:
  train 22,500 / val 2,500 (seeded shuffle of the official train half) / test 25,000.

Usage:
  python -m db.load                 # migrate + load all 50,000 rows
  python -m db.load --limit 5000    # smaller corpus (per split proportionally), e.g. for CI
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db.conn import connect, migrate  # noqa: E402
from shared.data import build_rows  # noqa: E402


def load(conn, rows, replace: bool = True) -> int:
    if replace:
        conn.execute("truncate public.sequences restart identity")
    with conn.cursor() as cur:
        with cur.copy("copy public.sequences (review_text, label, split, source_idx) from stdin") as cp:
            for r in rows:
                cp.write_row(r)
    return conn.execute("select count(*) from public.sequences").fetchone()[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--append", action="store_true", help="do not truncate the table first")
    args = ap.parse_args()
    rows = build_rows(args.limit)
    with connect() as conn:
        migrate(conn)
        n = load(conn, rows, replace=not args.append)
        by_split = conn.execute("select split, count(*), avg(label)::numeric(4,3) from public.sequences group by 1 order by 1").fetchall()
    print(f"loaded {n} rows")
    for s, c, p in by_split:
        print(f"  {s:5s} {c:6d} rows, {p} positive")


if __name__ == "__main__":
    main()
