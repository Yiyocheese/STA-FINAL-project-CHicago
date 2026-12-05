"""Additional sampled-event quality diagnostics for the EDA notebook."""

import polars as pl

from .quality import parsed
from .staging import COLUMNS


def event_diagnostics(root):
    source = pl.scan_parquet(root / "data/processed/clean_electronics_events.parquet")
    events = source.collect(engine="streaming")
    unique = events.unique(subset=list(COLUMNS))
    records = []
    for variant, frame in (("retained", events), ("exact_dedup_sensitivity", unique)):
        sessions = frame.drop_nulls("user_session").group_by("user_session").agg(
            (parsed().max() - parsed().min()).dt.total_seconds().alias("duration_seconds")
        )
        timeline = frame.filter(pl.col("event_type").is_in(["cart", "purchase"])).select(
            "user_id", "product_id", "event_time", "event_type"
        ).unique()
        records.append({
            "variant": variant, "event_rows": frame.height, "purchases": frame.filter(pl.col("event_type") == "purchase").height,
            "cart_purchase_timestamp_keys": timeline.height, "users": frame["user_id"].n_unique(),
            "sessions_excluding_missing": sessions.height,
            "session_duration_median_seconds": sessions["duration_seconds"].median(),
            "session_duration_p99_seconds": sessions["duration_seconds"].quantile(.99),
            "sessions_over_24h": (sessions["duration_seconds"] > 86400).sum(),
            "events_missing_session": frame["user_session"].null_count(),
        })
    assert records[0]["cart_purchase_timestamp_keys"] == records[1]["cart_purchase_timestamp_keys"]
    out = root / "reports"
    pl.DataFrame(records).write_csv(out / "duplicate_sensitivity.csv")
    missing = events.with_columns(
        pl.col("event_time").str.slice(0, 7).alias("month"),
        pl.col("event_time").str.slice(0, 10).alias("date"),
        ((pl.col("price") / 100).floor() * 100).alias("price_band_lower"),
    )
    for dim in ("month", "date", "category_code", "brand", "event_type", "price_band_lower"):
        missing.group_by(dim).agg(
            pl.len().alias("events"), *[pl.col(field).null_count().alias(f"missing_{field}") for field in COLUMNS]
        ).sort(dim).write_csv(out / f"missingness_by_{dim}.csv")
    return pl.DataFrame(records)
