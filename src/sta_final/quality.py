"""Data quality audits and conservative event cleaning."""

from datetime import date, timedelta
from pathlib import Path

import polars as pl

from .selection import invalid_id, unique_estimate
from .staging import COLUMNS

KINDS = ["view", "cart", "purchase"]
START = "2020-01-01"
END = "2020-03-01"


def scan_inputs(root):
    return {
        "raw": pl.scan_parquet(root / "data/intermediate/2020-*/events.parquet"),
        "electronics": pl.scan_parquet(root / "data/intermediate/historically_eligible_events.parquet").select(*COLUMNS),
        "sampled": pl.scan_parquet(root / "data/processed/electronics_sampled_events.parquet"),
    }


def parsed():
    return pl.col("event_time").str.strptime(
        pl.Datetime("us", "UTC"), "%Y-%m-%d %H:%M:%S UTC", strict=False
    )


def critical_flags():
    time = parsed()
    return {
        "invalid_time": time.is_null(),
        "outside_period": ~pl.col("event_time").is_between(pl.lit(START), pl.lit(END), closed="left"),
        "invalid_type": ~pl.col("event_type").is_in(KINDS).fill_null(False),
        **{f"invalid_{name}": invalid_id(name).fill_null(True) for name in ("user_id", "product_id")},
    }


def count_duplicates(events):
    # The timestamp is part of the duplicate key. UTC days are disjoint.
    start, end = date.fromisoformat(START), date.fromisoformat(END)
    total = 0
    for offset in range((end - start).days):
        day = start + timedelta(days=offset)
        tomorrow = day + timedelta(days=1)
        scope = events.filter(pl.col("event_time").is_between(
            pl.lit(str(day)), pl.lit(str(tomorrow)), closed="left"
        ))
        total += scope.select(pl.len() - pl.struct(COLUMNS).n_unique()).collect(engine="streaming").item()
    outside = events.filter(~pl.col("event_time").is_between(pl.lit(START), pl.lit(END), closed="left").fill_null(False))
    return total + outside.select(pl.len() - pl.struct(COLUMNS).n_unique()).collect(engine="streaming").item()


def summarize(events, scope):
    flags = critical_flags()
    result = events.select(
        pl.len().alias("events"), *[unique_estimate(c) for c in ("user_id", "product_id", "user_session", "category_id")],
        pl.col("event_time").min().alias("first"), pl.col("event_time").max().alias("last"),
        *[expr.sum().alias(name) for name, expr in flags.items()],
        invalid_id("user_session").sum().alias("invalid_session_format"),
        invalid_id("category_id").sum().alias("invalid_category_id"),
        (pl.col("price") < 0).sum().alias("negative_prices"),
        (pl.col("price") == 0).sum().alias("zero_prices"),
        (~pl.col("price").is_finite()).sum().alias("nonfinite_prices"),
        *[pl.col(c).null_count().alias(f"missing_{c}") for c in COLUMNS],
    ).collect(engine="streaming").row(0, named=True)
    return {"stage": scope, **result, "exact_duplicate_excess": count_duplicates(events)}


def run_quality(root):
    sources = scan_inputs(root)
    sampled = sources["sampled"]
    invalid = pl.any_horizontal(critical_flags().values())
    excluded = sampled.filter(invalid).collect(engine="streaming")
    if excluded.filter(pl.col("event_type").is_null() | (pl.col("event_type") == "purchase")).height:
        raise ValueError("Potentially unmatchable purchase events require an episode-level review.")
    cleaned = sampled.filter(~invalid)
    target = root / "data/processed/clean_electronics_events.parquet"
    temporary = target.with_suffix(".partial")
    cleaned.sink_parquet(temporary, engine="streaming")
    temporary.replace(target)
    sources["cleaned"] = pl.scan_parquet(target)
    summary, distributions, missing, schemas, daily, consistency = [], [], [], [], [], []
    reports = root / "reports"
    for scope, events in sources.items():
        print(f"Checking {scope} events and exact duplicates", flush=True)
        row = summarize(events, scope)
        summary.append(row)
        missing.extend(
            {"stage": scope, "variable": c, "count": row[f"missing_{c}"],
             "percent": 100 * row[f"missing_{c}"] / row["events"]} for c in COLUMNS
        )
        distributions.append(events.group_by("event_type").len().collect(engine="streaming")
                             .with_columns(pl.lit(scope).alias("stage")))
        daily.append(events.group_by(pl.col("event_time").str.slice(0, 10).alias("date")).len()
                     .collect(engine="streaming").with_columns(pl.lit(scope).alias("stage")))
        schemas.extend({"stage": scope, "column": c, "dtype": str(t)} for c, t in events.collect_schema().items())
        for attribute in ("category_code", "brand"):
            distinct = (events.select("product_id", attribute).drop_nulls().unique()
                        .group_by("product_id").len().filter(pl.col("len") > 1)
                        .collect(engine="streaming"))
            consistency.append({"stage": scope, "attribute": attribute, "conflicting_products": distinct.height})
    for name, frame in {
        "event_quality_summary": pl.DataFrame(summary), "event_quality_missing": pl.DataFrame(missing),
        "event_quality_types": pl.DataFrame(schemas), "event_quality_event_types": pl.concat(distributions),
        "event_quality_daily": pl.concat(daily), "event_quality_consistency": pl.DataFrame(consistency),
        "cleaning_actions": pl.DataFrame({
            "action": ["exclude_unrecoverable_critical_fields", "retain_exact_duplicate_logs", "retain_missing_optional_fields"],
            "rows_removed": [excluded.height, 0, 0],
            "rows_modified": [0, 0, 0],
        }),
    }.items():
        frame.write_csv(reports / f"{name}.csv")
    return pl.DataFrame(summary)
