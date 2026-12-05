"""Stage optional historical data independently of the modeling cohort."""

import csv
import json

import polars as pl

from .quality import parsed
from .staging import stage_raw
from .targets import EPISODE_SCHEMA, epoch, match_episodes


def history_config(root):
    return json.loads((root / "config/history_data_config.json").read_text(encoding="utf-8"))


def history_paths(root):
    staged = root / "data/intermediate/history"
    return {
        name: staged / name.removesuffix(".csv.gz") / "events.parquet"
        for name in history_config(root)["files"]
    }


def stage_history(root, *, refresh=False):
    settings = json.loads((root / "config/data_selection_config.json").read_text(encoding="utf-8"))
    staged = root / "data/intermediate/history"
    status = []
    for name, path in history_paths(root).items():
        try:
            if refresh or not path.is_file():
                stage_raw(root, {**settings, "files": [name]}, staged)
            status.append({"file": name, "status": "verified", "error": ""})
        except (OSError, ValueError) as exc:
            path.with_suffix(".partial").unlink(missing_ok=True)
            print(f"{name} excluded: {exc}", flush=True)
            status.append({"file": name, "status": "excluded", "error": str(exc)})
    with (root / "reports/historical_source_status.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["file", "status", "error"])
        writer.writeheader()
        writer.writerows(status)
    return pl.DataFrame(status)


def scan_history(root):
    config = history_config(root)
    status = pl.read_csv(root / "reports/historical_source_status.csv")
    accepted = set(status.filter(pl.col("status") == "verified")["file"])
    paths = [path for name, path in history_paths(root).items() if name in accepted]
    if not paths:
        raise ValueError("No historical source passed validation.")
    return pl.scan_parquet(paths).filter(pl.col("event_time").is_between(
        pl.lit(config["start_date"]), pl.lit(config["end_exclusive"]), closed="left"
    ))


def historical_episodes(events, end_exclusive):
    timeline = (
        events.filter(pl.col("event_type").is_in(["cart", "purchase"]))
        .with_columns(parsed().dt.epoch("s").alias("ts"))
        .filter(pl.col("ts").is_not_null() & pl.col("product_id").is_not_null() & pl.col("user_id").is_not_null())
        .group_by("user_id", "product_id", "ts")
        .agg((pl.col("event_type") == "cart").any().alias("has_cart"),
             (pl.col("event_type") == "purchase").any().alias("has_purchase"))
        .sort("user_id", "product_id", "ts").collect(engine="streaming")
    )
    seconds = 86400
    return (
        pl.DataFrame(match_episodes(timeline.iter_rows(), seconds), schema=EPISODE_SCHEMA, orient="row")
        .filter(~pl.col("anchor_timestamp_tie") & (pl.col("cart_epoch") + seconds < epoch(end_exclusive)))
        .with_columns(pl.col("purchase_epoch").is_null().cast(pl.UInt8).alias("y"))
        .select("user_id", "product_id", "cart_epoch", "y")
    )
def historical_overlap(root, cohort, products):
    """Quantify join coverage separately from feature changes."""
    history = scan_history(root).with_columns(pl.col("event_time").str.slice(0, 7).alias("month"))
    users = cohort.select("user_id").unique()
    sampled = products.select("product_id").unique()
    by_users = (history.join(users.lazy(), on="user_id", how="semi")
                .group_by("month").agg(pl.len().alias("cohort_user_events"),
                                      pl.col("user_id").n_unique().alias("cohort_users"))
                .collect(engine="streaming"))
    by_products = (history.join(sampled.lazy(), on="product_id", how="semi")
                   .group_by("month").agg(pl.len().alias("sampled_product_events"),
                                         pl.col("product_id").n_unique().alias("sampled_products"))
                   .collect(engine="streaming"))
    return (by_users.join(by_products, on="month", how="full", coalesce=True)
            .sort("month").with_columns(
                (pl.col("cohort_users") / users.height).alias("cohort_user_fraction"),
                (pl.col("sampled_products") / sampled.height).alias("sampled_product_fraction"),
            ))


def compare_history(baseline, enriched):
    """Compare coverage on exactly the same labels and temporal splits."""
    identifiers = ["user_id", "product_id", "cart_time_utc", "split", "y"]
    assert baseline.sort(identifiers).select(identifiers).equals(enriched.sort(identifiers).select(identifiers))
    measures = [
        "sampled_electronics_customer_history_abandonment_rate",
        "platform_avg_purchase_price_30d",
        "platform_recency_hours",
        "target_product_view_recency_hours",
        "product_history_abandonment_rate",
    ]
    results = []
    for split in ("train", "test"):
        before = baseline.filter(pl.col("split") == split).sort(identifiers)
        after = enriched.filter(pl.col("split") == split).sort(identifiers)
        for measure in measures:
            old = before[measure].is_null()
            new = after[measure].is_null()
            results.append({"split": split, "feature": measure, "rows": before.height,
                            "missing_before": old.sum(), "missing_after": new.sum(),
                            "recovered": (old & ~new).sum(),
                            "missing_pct_before": 100 * old.mean(), "missing_pct_after": 100 * new.mean()})
        field = "sampled_electronics_customer_history_completed"
        print(f"{split}: >=2 completed episodes, {int((before[field] >= 2).sum()):,} before, "
              f"{int((after[field] >= 2).sum()):,} after")
    return pl.DataFrame(results)
