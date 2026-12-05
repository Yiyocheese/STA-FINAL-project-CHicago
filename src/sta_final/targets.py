"""Construct paired abandonment labels from cart and purchase events."""

from datetime import datetime, timezone
from itertools import groupby

import polars as pl

WINDOWS = (24, 72)
MAX_WINDOW_SECONDS = max(WINDOWS) * 3600
UTC = timezone.utc
EPISODE_SCHEMA = {
    "user_id": pl.String,
    "product_id": pl.String,
    "cart_epoch": pl.Int64,
    "purchase_epoch": pl.Int64,
    "anchor_timestamp_tie": pl.Boolean,
}


def match_episodes(events, window_seconds=MAX_WINDOW_SECONDS):
    """Yield user-product episodes from sorted timestamp-level counts."""
    for (user, product), timeline in groupby(events, key=lambda row: row[:2]):
        anchor = None
        anchor_tie = False
        for _, _, timestamp, has_cart, has_purchase in timeline:
            if anchor is not None and timestamp - anchor > window_seconds:
                yield user, product, anchor, None, anchor_tie
                anchor = None
            if anchor is not None and has_purchase:
                yield user, product, anchor, timestamp, anchor_tie
                anchor = None
            elif anchor is None and has_cart:
                anchor = timestamp
                anchor_tie = has_purchase
        if anchor is not None:
            yield user, product, anchor, None, anchor_tie


def epoch(value):
    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp())


def write_parquet(frame, path):
    temporary = path.with_suffix(".partial")
    frame.write_parquet(temporary, compression="zstd")
    temporary.replace(path)


def build_targets(source, processed, reports, config):
    events = pl.scan_parquet(source).filter(pl.col("event_type").is_in(["cart", "purchase"]))
    timeline = (
        events.with_columns(
            pl.col("event_time").str.strptime(
                pl.Datetime("us", "UTC"), "%Y-%m-%d %H:%M:%S UTC"
            ).dt.epoch("s").alias("event_epoch")
        )
        .group_by("user_id", "product_id", "event_epoch")
        .agg(
            (pl.col("event_type") == "cart").any().alias("has_cart"),
            (pl.col("event_type") == "purchase").any().alias("has_purchase"),
        )
        .sort("user_id", "product_id", "event_epoch")
        .collect(engine="streaming")
    )
    assert timeline.select(pl.any_horizontal(pl.all().is_null()).any()).item() is False
    episodes = pl.DataFrame(match_episodes(timeline.iter_rows()), schema=EPISODE_SCHEMA, orient="row")
    end = epoch(config["observation_end_utc"])
    train_start = epoch(config["train_start_utc"])
    train_stop = epoch(config["train_end_exclusive_utc"])
    test_start = epoch(config["test_start_utc"])
    test_stop = epoch(config["test_end_exclusive_utc"])

    anchor = pl.col("cart_epoch")
    events_end = events.select(pl.col("event_time").max()).collect().item()
    assert epoch(events_end.removesuffix(" UTC")) <= end
    episodes = episodes.with_columns(
        pl.from_epoch("cart_epoch", time_unit="s").dt.replace_time_zone("UTC").alias("cart_time_utc"),
        pl.from_epoch("purchase_epoch", time_unit="s").dt.replace_time_zone("UTC").alias("matched_purchase_time_utc"),
        pl.when((anchor >= train_start) & (anchor < train_stop)).then(pl.lit("train"))
        .when((anchor >= test_start) & (anchor < test_stop)).then(pl.lit("test"))
        .otherwise(pl.lit("outside_split")).alias("candidate_period"),
    )
    for hours in WINDOWS:
        deadline = anchor + hours * 3600
        status = (
            pl.when(pl.col("anchor_timestamp_tie")).then(pl.lit("ambiguous_timestamp"))
            .when(deadline > end).then(pl.lit("incomplete_followup"))
            .otherwise(pl.lit("labeled"))
        )
        episodes = episodes.with_columns(status.alias(f"status_{hours}h")).with_columns(
            pl.when(pl.col(f"status_{hours}h") != "labeled").then(None)
            .when(pl.col("purchase_epoch") <= deadline).then(0)
            .otherwise(1).cast(pl.UInt8).alias(f"y_{hours}h")
        )

    paired = (
        episodes.with_columns(
            pl.when(pl.col("y_72h").is_null()).then(None)
            .when((pl.col("candidate_period") == "train") & (anchor + MAX_WINDOW_SECONDS < test_start))
            .then(pl.lit("train"))
            .when(pl.col("candidate_period") == "test").then(pl.lit("test"))
            .otherwise(None).alias("paired_split")
        ).drop("cart_epoch", "purchase_epoch")
    )
    assert paired.filter(pl.col("y_72h") > pl.col("y_24h")).is_empty()
    write_parquet(paired, processed / "cart_episode_labels_audit.parquet")

    cohort = paired.filter(pl.col("paired_split").is_not_null())
    summary = []
    for hours in WINDOWS:
        model = cohort.select(
            "user_id", "product_id", "cart_time_utc",
            pl.col("paired_split").alias("split"), pl.col(f"y_{hours}h").alias("y"),
        )
        write_parquet(model, processed / f"cart_abandonment_{hours}h.parquet")
        summary.append(
            model.group_by("split").agg(
                pl.len().alias("episodes"),
                (pl.col("y") == 0).sum().alias("purchased"),
                (pl.col("y") == 1).sum().alias("abandoned"),
                pl.col("y").mean().alias("abandonment_rate"),
            ).with_columns(pl.lit(hours).alias("window_hours"))
        )
    pl.concat(summary).sort("window_hours", "split").write_csv(reports / "target_label_summary.csv")
    (
        paired.group_by("candidate_period", "status_24h", "status_72h", "paired_split")
        .len(name="episodes").sort("candidate_period", "status_24h", "status_72h", "paired_split")
        .write_csv(reports / "target_followup_audit.csv")
    )

