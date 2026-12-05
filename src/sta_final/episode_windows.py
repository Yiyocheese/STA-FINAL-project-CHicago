"""Window-specific episode construction and a comparable sensitivity cohort."""

import json

import polars as pl

from .quality import parsed
from .targets import EPISODE_SCHEMA, epoch, match_episodes, write_parquet

WINDOWS = (12, 24, 48, 72)
KEYS = ["user_id", "product_id", "cart_time_utc"]


def primary_target_config(root):
    return json.loads((root / "config/primary_target_config.json").read_text(encoding="utf-8"))


def build_window_targets(root):
    config = primary_target_config(root)
    bounds = {k: epoch(v) for k, v in config.items()}
    processed = root / "data/processed"
    source = pl.scan_parquet(processed / "clean_electronics_events.parquet")
    timeline = (source.filter(pl.col("event_type").is_in(["cart", "purchase"]))
                .with_columns(parsed().dt.epoch("s").alias("ts"))
                .group_by("user_id", "product_id", "ts")
                .agg((pl.col("event_type") == "cart").any().alias("cart"),
                     (pl.col("event_type") == "purchase").any().alias("purchase"))
                .sort("user_id", "product_id", "ts").collect(engine="streaming"))
    outputs = {}
    summaries = []
    for hours in WINDOWS:
        seconds = hours * 3600
        episodes = pl.DataFrame(match_episodes(timeline.iter_rows(), seconds), schema=EPISODE_SCHEMA, orient="row")
        t0 = pl.col("cart_epoch")
        fully_observed = t0 + seconds <= bounds["observation_end_utc"]
        episodes = episodes.with_columns(
            pl.from_epoch("cart_epoch", time_unit="s").dt.replace_time_zone("UTC").alias("cart_time_utc"),
            pl.when(pl.col("anchor_timestamp_tie")).then(pl.lit("ambiguous"))
            .when(~fully_observed).then(pl.lit("censored")).otherwise(pl.lit("eligible")).alias("status"),
            pl.when(t0.is_between(bounds["train_start_utc"], bounds["train_end_exclusive_utc"], closed="left"))
            .then(pl.lit("train"))
            .when(t0.is_between(bounds["test_start_utc"], bounds["test_end_exclusive_utc"], closed="left"))
            .then(pl.lit("test")).otherwise(pl.lit("outside")).alias("period"),
        ).with_columns(
            pl.when(pl.col("status") == "eligible").then(pl.col("purchase_epoch").is_null().cast(pl.UInt8)).alias("y"),
            pl.when((pl.col("period") == "train") & (t0 + seconds >= bounds["test_start_utc"]))
            .then(pl.lit("boundary_buffer")).otherwise(pl.col("period")).alias("split"),
        )
        outputs[hours] = episodes
        summaries.append(episodes.group_by("split", "status").agg(
            pl.len().alias("episodes"), pl.col("y").sum().alias("abandoned"),
            (pl.col("y") == 0).sum().alias("converted"), pl.col("y").mean().alias("abandonment_rate"),
        ).with_columns(pl.lit(hours).alias("hours")))
    primary = outputs[24]
    reports = root / "reports"
    write_parquet(primary, processed / "primary_24h_episode_audit.parquet")
    model = primary.filter(pl.col("y").is_not_null() & pl.col("split").is_in(["train", "test"]))
    write_parquet(model.select(*KEYS, "split", "y"), processed / "primary_24h_labels.parquet")
    joint = outputs[72].filter(pl.col("y").is_not_null() & pl.col("split").is_in(["train", "test"])).select(
        *KEYS, "split", pl.col("y").alias("y72")
    )
    for hours in (12, 24, 48):
        joint = joint.join(outputs[hours].filter(pl.col("y").is_not_null()).select(
            *KEYS, pl.col("y").alias(f"y{hours}")
        ), on=KEYS, validate="1:1")
    products = pl.read_csv(reports / "sampled_product_ids.csv", schema_overrides={"product_id": pl.String})
    joint = joint.join(products, on="product_id", validate="m:1")
    sensitivity = []
    for hours in WINDOWS:
        value = pl.col(f"y{hours}")
        for level, groups in (("overall", ["split"]), ("subcategory", ["split", "subcategory"])):
            sensitivity.append(joint.group_by(groups).agg(
                pl.len().alias("common_episodes"), value.mean().alias("abandonment_rate"),
                (1 - value.mean()).alias("conversion_rate"),
                (value == pl.col("y24")).mean().alias("agreement_with_24h"),
            ).with_columns(pl.lit(hours).alias("hours"), pl.lit(level).alias("level")))
    pl.concat(sensitivity, how="diagonal").sort("level", "split", "hours").write_csv(reports / "window_sensitivity.csv")
    pl.concat(summaries).sort("hours", "split", "status").write_csv(reports / "window_episode_counts.csv")
    return model
