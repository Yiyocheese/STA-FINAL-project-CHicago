"""Point-in-time feature construction from full-platform user histories."""

from bisect import bisect_left
from datetime import datetime, timezone
from itertools import groupby
from statistics import median

import polars as pl

from .episode_windows import KEYS, primary_target_config
from .history import historical_episodes, history_config, scan_history
from .staging import COLUMNS
from .quality import parsed, scan_inputs
from .targets import epoch, write_parquet

LOOKBACK = 30 * 86400
DAY = 86400


def mean(values):
    return sum(values) / len(values) if values else None


def history_features(user_events, user_anchors, observation_start=None, older_activity=None):
    if observation_start is None:
        observation_start = epoch("2020-01-01")
    times = [event[1] for event in user_events]
    for user, t0, product in user_anchors:
        right = bisect_left(times, t0)
        left = bisect_left(times, t0 - LOOKBACK)
        after = bisect_left(times, t0 + 1)
        history = user_events[left:right]
        anchor = [row for row in user_events[right:after] if row[2] == "cart" and row[3] == product]
        sessions = {row[4] for row in anchor if row[4]}
        session = next(iter(sessions)) if len(sessions) == 1 else None
        session_events = [row for row in user_events[:right] if session and row[4] == session]
        session_views = [row for row in session_events if row[2] == "view"]
        session_prices = [row[6] for row in session_views if row[6] is not None and row[6] >= 0]
        target_session_views = [row[1] for row in session_views if row[3] == product]
        target_views = [row[1] for row in history if row[2] == "view" and row[3] == product]
        views = [row for row in history if row[2] == "view"]
        purchases = [row for row in history if row[2] == "purchase"]
        brands = {row[7] for row in anchor if row[7]}
        if not brands:
            brands = {row[7] for row in history if row[3] == product and row[7]}
        prices = [row[6] for row in anchor if row[6] is not None and row[6] >= 0]
        prior_prices = [row[6] for row in history if row[3] == product and row[6] is not None and row[6] >= 0]
        recorded = median(prices) if prices else None
        price = recorded if recorded is not None else (prior_prices[-1] if prior_prices else None)
        previous_activity = times[right - 1] if right else older_activity
        yield {
            "user_id": user, "ts": t0, "product_id": product, "price": price,
            "price_missing_at_cart": recorded is None,
            "brand": next(iter(brands)) if len(brands) == 1 else "Unknown",
            "platform_views_30d": len(views),
            "platform_cart_events_30d": sum(row[2] == "cart" for row in history),
            "platform_purchases_30d": len(purchases),
            "platform_avg_purchase_price_30d": mean([row[6] for row in purchases if row[6] is not None and row[6] >= 0]),
            "platform_active_days_30d": len({row[1] // DAY for row in history}),
            "platform_recency_hours": (t0 - previous_activity) / 3600 if previous_activity is not None else None,
            "platform_viewed_products_30d": len({row[3] for row in views if row[3]}),
            "new_to_observation": previous_activity is None,
            "observation_days": min(30, (t0 - observation_start) / DAY),
            "session_missing_or_ambiguous": session is None,
            "session_duration_so_far_seconds": t0 - session_events[0][1] if session_events else (0 if session else None),
            "session_prior_views": len(session_views) if session else None,
            "session_prior_cart_events": sum(row[2] == "cart" for row in session_events) if session else None,
            "session_unique_products_viewed": len({row[3] for row in session_views if row[3]}) if session else None,
            "session_unique_categories_viewed": len({row[5] for row in session_views if row[5]}) if session else None,
            "session_avg_viewed_price": mean(session_prices),
            "session_price_range": max(session_prices) - min(session_prices) if session_prices else None,
            "target_product_views_30d": len(target_views),
            "session_first_target_view_to_cart_seconds": t0 - target_session_views[0] if target_session_views else None,
            "target_product_view_recency_hours": (t0 - target_views[-1]) / 3600 if target_views else None,
            "target_product_purchases_30d": sum(row[3] == product for row in purchases),
        }


def matured_history(base, audit, field, prefix):
    history = (
        audit.filter(pl.col("y").is_not_null())
        .group_by(field, (pl.col("cart_epoch") + DAY).alias("maturity"))
        .agg(pl.len().alias("completed"), pl.col("y").sum().alias("abandoned"))
        .sort("maturity")
        .with_columns(pl.col("completed").cum_sum().over(field), pl.col("abandoned").cum_sum().over(field))
        .with_columns(((pl.col("abandoned") + 1) / (pl.col("completed") + 2)).alias(f"{prefix}_abandonment_rate"))
        .select(field, "maturity", pl.col("completed").alias(f"{prefix}_completed"), f"{prefix}_abandonment_rate")
    )
    return base.sort("ts").join_asof(history, left_on="ts", right_on="maturity", by=field,
                                   allow_exact_matches=False, check_sortedness=False).drop("maturity").with_columns(
        pl.col(f"{prefix}_completed").fill_null(0)
    )


def build_features(root, *, include_prior_history=False):
    processed = root / "data/processed"
    reports = root / "reports"
    labels = pl.read_parquet(processed / "primary_24h_labels.parquet").with_columns(
        pl.col("cart_time_utc").dt.epoch("s").alias("ts")
    )
    users = labels.select("user_id").unique()
    raw = scan_inputs(root)["raw"]
    raw = raw.join(users.lazy(), on="user_id", how="semi")
    previous_activity = {}
    observation_start = epoch("2020-01-01")
    earlier = None
    if include_prior_history:
        config = history_config(root)
        observation_start = epoch(config["start_date"])
        earlier = scan_history(root)
        history_users = earlier.join(users.lazy(), on="user_id", how="semi")
        cutoff = labels["ts"].min() - LOOKBACK
        cutoff_text = datetime.fromtimestamp(cutoff, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        recent = history_users.filter(pl.col("event_time") >= cutoff_text)
        older = (history_users.filter(pl.col("event_time") < cutoff_text)
                 .group_by("user_id").agg(pl.col("event_time").max())
                 .with_columns(parsed().dt.epoch("s").alias("ts"))
                 .select("user_id", "ts").collect(engine="streaming"))
        previous_activity = dict(older.iter_rows())
        raw = pl.concat([recent, raw])
    events = (raw
              .with_columns(parsed().dt.epoch("s").alias("ts")).filter(pl.col("ts").is_not_null())
              .select("user_id", "ts", "event_type", "product_id", "user_session", "category_id", "price", "brand")
              .sort("user_id", "ts").collect(engine="streaming"))
    anchors = {
        user: list(rows) for user, rows in groupby(
            labels.sort("user_id", "ts").select("user_id", "ts", "product_id").iter_rows(), key=lambda row: row[0]
        )
    }
    records = []
    for user, rows in groupby(events.iter_rows(), key=lambda row: row[0]):
        records.extend(history_features(list(rows), anchors[user], observation_start, previous_activity.get(user)))
    features = pl.DataFrame(records, infer_schema_length=None)
    assert features.height == labels.height
    base = labels.join(features, on=["user_id", "product_id", "ts"], validate="1:1")
    products = pl.read_csv(reports / "sampled_product_ids.csv", schema_overrides={"product_id": pl.String})
    base = base.join(products, on="product_id", validate="m:1")
    sampled = pl.scan_parquet(processed / "clean_electronics_events.parquet")
    earlier_sampled = earlier.join(products.lazy().select("product_id"), on="product_id", how="semi").select(*COLUMNS) if earlier is not None else None
    product_events = pl.concat([earlier_sampled, sampled]) if earlier_sampled is not None else sampled
    views = (product_events.filter(pl.col("event_type") == "view")
             .with_columns(parsed().dt.epoch("s").alias("view_ts"))
             .group_by("product_id", "view_ts").len().sort("view_ts")
             .with_columns(pl.col("len").cum_sum().over("product_id").alias("product_prior_views"))
             .select("product_id", "view_ts", "product_prior_views").collect(engine="streaming"))
    base = base.sort("ts").join_asof(views, left_on="ts", right_on="view_ts", by="product_id",
                                    allow_exact_matches=False, check_sortedness=False).drop("view_ts")
    audit = pl.read_parquet(processed / "primary_24h_episode_audit.parquet")
    audit = audit.select("user_id", "product_id", "cart_epoch", "y")
    if earlier_sampled is not None:
        prior_episodes = historical_episodes(earlier_sampled, config["end_exclusive"])
        audit = pl.concat([prior_episodes, audit])
    base = matured_history(base, audit, "product_id", "product_history")
    base = matured_history(base, audit, "user_id", "sampled_electronics_customer_history")
    history_end = primary_target_config(root)["train_start_utc"].split("T")[0]
    category_price = (sampled.filter((pl.col("event_time") < history_end) & (pl.col("price") > 0))
                      .join(products.lazy(), on="product_id")
                      .group_by("subcategory").agg(pl.col("price").median().alias("historical_category_median"))
                      .collect(engine="streaming"))
    base = base.join(category_price, on="subcategory", how="left").with_columns(
        pl.col("price").fill_null(pl.col("historical_category_median")),
        pl.col("product_prior_views").fill_null(0),
        pl.col("cart_time_utc").dt.hour().alias("cart_hour_utc"),
        pl.col("cart_time_utc").dt.weekday().alias("cart_weekday_utc"),
    ).with_columns(
        pl.col("price").log1p().alias("log_price"),
        (pl.col("price") / pl.col("historical_category_median")).alias("relative_category_price"),
    ).drop("ts", "historical_category_median").sort(KEYS)
    assert base.height == labels.height
    filename = "cart_episode_features_24h_extended_history.parquet" if include_prior_history else "cart_episode_features_24h.parquet"
    write_parquet(base, processed / filename)
    return base
