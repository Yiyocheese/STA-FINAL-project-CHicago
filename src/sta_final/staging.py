"""Stage bounded batches from the original gzip files as Parquet."""

import csv
import gzip
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

COLUMNS = (
    "event_time", "event_type", "product_id", "category_id", "category_code",
    "brand", "price", "user_id", "user_session",
)
SCHEMA = pa.schema([
    (name, pa.float64() if name == "price" else pa.string())
    for name in COLUMNS
])


def stage_raw(root, config, destination):
    """Rewrite staging files atomically. The raw sources are opened read-only."""
    for filename in config["files"]:
        source = root / config["raw_directory"] / filename
        target = destination / filename.removesuffix(".csv.gz") / "events.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(source, "rt", encoding="utf-8", newline="") as stream:
            header = next(csv.reader(stream))
        if header != list(COLUMNS):
            raise ValueError(f"Unexpected columns in {source}: {header}")

        start = perf_counter()
        rows = 0
        next_log = 5_000_000
        pending = target.with_suffix(".partial")
        with pacsv.open_csv(
            source,
            read_options=pacsv.ReadOptions(block_size=config["csv_block_bytes"]),
            convert_options=pacsv.ConvertOptions(
                column_types=SCHEMA, strings_can_be_null=True, null_values=[""],
            ),
        ) as reader, pq.ParquetWriter(pending, SCHEMA, compression="zstd") as writer:
            for batch in reader:
                writer.write_batch(batch)
                rows += batch.num_rows
                if rows >= next_log:
                    print(f"{filename}: {rows:,} rows staged ({perf_counter() - start:.1f}s)", flush=True)
                    next_log += 5_000_000
        pending.replace(target)
        print(f"{filename}: completed {rows:,} rows ({perf_counter() - start:.1f}s)", flush=True)
