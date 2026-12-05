"""Independently audit the exported target labels and sampling distributions."""

from bisect import bisect_right
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import polars as pl


def main():
    root = Path(__file__).resolve().parents[1]
    processed = root / "data/processed"
    reports = root / "reports"
    labels = [
        pl.read_parquet(processed / f"cart_abandonment_{hours}h.parquet")
        for hours in (24, 72)
    ]
    keys = ["user_id", "product_id", "cart_time_utc", "split"]
    cohort = labels[0].rename({"y": "y24"}).join(
        labels[1].rename({"y": "y72"}), on=keys, how="inner", validate="1:1"
    )
    assert cohort.height == labels[0].height == labels[1].height
    ids = cohort.select("user_id", "product_id").unique()
    raw = pl.scan_parquet(root / "data/intermediate/2020-*/events.parquet")
    events = (
        raw.filter(pl.col("event_type").is_in(["cart", "purchase"]))
        .join(ids.lazy(), on=["user_id", "product_id"], how="semi")
        .select(
            "user_id", "product_id", "event_type",
            pl.col("event_time").str.strptime(
                pl.Datetime("us", "UTC"), "%Y-%m-%d %H:%M:%S UTC"
            ).alias("time"),
        )
        .collect(engine="streaming")
    )
    purchases = defaultdict(list)
    carts = set()
    for user, product, kind, time in events.iter_rows():
        if kind == "purchase":
            purchases[user, product].append(time)
        else:
            carts.add((user, product, time))
    for times in purchases.values():
        times.sort()

    summary = pl.read_csv(reports / "raw_data_summary.csv").row(0, named=True)
    observation_end = datetime.strptime(summary["last_event_time"], "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc)
    config = json.loads((root / "config/target_config.json").read_text(encoding="utf-8"))
    bounds = {key: datetime.fromisoformat(value).replace(tzinfo=timezone.utc) for key, value in config.items()}
    periods = {
        split: (bounds[f"{split}_start_utc"], bounds[f"{split}_end_exclusive_utc"])
        for split in ("train", "test")
    }
    test_start = periods["test"][0]
    matched = set()
    issues = defaultdict(int)
    for user, product, anchor, split, y24, y72 in cohort.select(*keys, "y24", "y72").iter_rows():
        times = purchases.get((user, product), [])
        position = bisect_right(times, anchor)
        next_purchase = times[position] if position < len(times) else None
        issues["missing_cart_anchor"] += (user, product, anchor) not in carts
        issues["ambiguous_anchor"] += position > 0 and times[position - 1] == anchor
        start, stop = periods[split]
        issues["anchor_outside_split"] += not start <= anchor < stop
        deadline = anchor + timedelta(hours=72)
        issues["incomplete_followup"] += deadline > observation_end
        issues["training_crosses_test_start"] += split == "train" and deadline >= test_start
        for hours, actual in ((24, y24), (72, y72)):
            expected = int(next_purchase is None or next_purchase > anchor + timedelta(hours=hours))
            issues[f"incorrect_{hours}h_label"] += actual != expected
        if next_purchase is not None and next_purchase <= deadline:
            key = user, product, next_purchase
            issues["purchase_reused"] += key in matched
            matched.add(key)

    comparison = pl.read_csv(reports / "sampling_comparison.csv")
    drift = (
        comparison.filter(pl.col("share_difference").is_not_null())
        .group_by("dimension")
        .agg((pl.col("share_difference").abs().sum() / 2).alias("total_variation"))
        .sort("total_variation", descending=True)
    )
    audit = pl.DataFrame(
        [{"check": name, "value": value} for name, value in issues.items()]
        + [{"check": "paired_episodes_checked", "value": cohort.height},
           {"check": "episodes_purchased_after_24h_by_72h", "value": cohort.filter(pl.col("y24") > pl.col("y72")).height}]
    )
    audit.write_csv(reports / "target_reliability_checks.csv")
    drift.write_csv(reports / "sampling_distribution_drift.csv")
    print(audit.to_dicts())
    print(drift.to_dicts())
    if any(issues.values()):
        raise ValueError(f"Target audit found mismatches: {dict(issues)}")


if __name__ == "__main__":
    main()
