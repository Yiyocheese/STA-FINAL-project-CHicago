"""Inspect the full event stream, freeze a historical frame, and validate the sample."""

import math
import os
import random
from time import perf_counter

import polars as pl

from .staging import COLUMNS, SCHEMA

IDS = ("product_id", "category_id", "user_id", "user_session")
MISSING = "(missing)"


def report(frame, reports, name):
    frame.write_csv(reports / f"{name}.csv")


def collect(query):
    return query.collect(engine="streaming")


def invalid_id(name):
    value = pl.col(name)
    if name == "user_session":
        return ~value.str.contains(r"^[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$")
    return value.cast(pl.Int64, strict=False).fill_null(0) <= 0


def unique_estimate(name):
    return pl.col(name).drop_nulls().approx_n_unique().alias(f"approx_unique_{name}")


def price_summary():
    price = pl.col("price").filter(pl.col("price").is_finite())
    return [
        price.count().alias("price_count"), price.min().alias("price_min"),
        price.max().alias("price_max"), price.mean().alias("price_mean"),
        price.std().alias("price_sd"),
    ]


def counts(query, *keys):
    return collect(query.group_by(*keys).len(name="events")).sort(list(keys))


def inspect(scopes, reports):
    summaries, missing, categories, daily, event_types = [], [], [], [], []
    for scope, query in scopes.items():
        print(f"Inspecting {scope}", flush=True)
        summary = collect(query.select(
            pl.len().alias("events"),
            *[unique_estimate(name) for name in IDS],
            pl.col("event_time").min().alias("first_event_time"),
            pl.col("event_time").max().alias("last_event_time"),
            *price_summary(),
            (pl.col("price") < 0).sum().alias("negative_prices"),
            (~pl.col("price").is_finite()).sum().alias("nonfinite_prices"),
            (~pl.col("event_time").str.contains(r"^2020-0[12]-[0-3][0-9] [0-2][0-9]:[0-5][0-9]:[0-5][0-9] UTC$"))
            .sum().alias("timestamp_format_or_period_issues"),
            *[pl.col(name).null_count().alias(f"missing_{name}") for name in COLUMNS],
            *[(invalid_id(name) & pl.col(name).is_not_null()).sum().alias(f"invalid_{name}") for name in IDS],
        )).row(0, named=True)
        for name in COLUMNS:
            nulls = summary.pop(f"missing_{name}")
            missing.append({"scope": scope, "variable": name, "missing": nulls,
                            "missing_pct": 100 * nulls / summary["events"]})
        summaries.append({"scope": scope, **summary})
        category = collect(query.group_by("category_code").agg(
            pl.len().alias("events"), unique_estimate("product_id"), unique_estimate("user_id"),
        )).sort("events", descending=True)
        categories.append(category.with_columns(pl.lit(scope).alias("scope")))
        daily.append(counts(query, "date").with_columns(pl.lit(scope).alias("scope")))
        event_types.append(counts(query, "event_type").with_columns(pl.lit(scope).alias("scope")))

    summary = pl.DataFrame(summaries)
    report(summary.filter(pl.col("scope") == "combined"), reports, "raw_data_summary")
    report(summary.filter(pl.col("scope") != "combined"), reports, "monthly_data_summary")
    report(pl.DataFrame(missing), reports, "missing_value_summary")
    report(pl.concat(categories), reports, "category_distribution")
    report(pl.concat(daily), reports, "daily_event_volume")
    report(pl.concat(event_types), reports, "event_type_distribution")


def product_categories(query):
    return collect(query.filter(
        pl.col("product_id").is_not_null() & ~invalid_id("product_id")
        & pl.col("category_code").is_not_null()
    ).select("product_id", "category_code").unique())


def category_mapping(history, combined, config, reports):
    prefixes = tuple(config["included_prefixes"])
    historical_pairs = product_categories(history)
    all_pairs = product_categories(combined)
    distribution = pl.read_csv(reports / "category_distribution.csv")
    codes = (distribution.filter((pl.col("scope") == "combined") & pl.col("category_code").is_not_null())
             .get_column("category_code").sort().to_list())
    history_codes = set(historical_pairs.get_column("category_code"))
    rules = []
    for code in codes:
        included = code.startswith(prefixes)
        reason = "Consumer electronics or computer equipment under configured prefixes"
        if not included:
            reason = "Outside configured consumer-electronics and computer equipment prefixes"
        levels = code.split(".")
        rules.append({"category_code": code, "level_1": levels[0],
                      "level_2": levels[1] if len(levels) > 1 else None, "included_by_rule": included,
                      "seen_in_history": code in history_codes, "reason": reason})
    rules.append({"category_code": None, "level_1": None, "level_2": None, "included_by_rule": False, "seen_in_history": None,
                  "reason": "No direct classification. Events inherit scope through product_id."})
    mapping = pl.DataFrame(rules)
    report(mapping, reports, "electronics_category_mapping")

    for scope, pairs in (("history", historical_pairs), ("combined", all_pairs)):
        conflicts = pairs.join(
            pairs.group_by("product_id").len().filter(pl.col("len") > 1).select("product_id"),
            on="product_id", how="semi",
        ).sort("product_id", "category_code")
        report(conflicts, reports, f"product_category_conflicts_{scope}")

    allowed = pl.any_horizontal([pl.col("category_code").str.starts_with(prefix) for prefix in prefixes])
    return (
        historical_pairs.with_columns(pl.len().over("product_id").alias("observed_codes"))
        .filter((pl.col("observed_codes") == 1) & allowed)
        .select("product_id", pl.col("category_code").alias("subcategory"))
        .sort("subcategory", "product_id")
    )


def draw_sample(frame, config, reports):
    fraction = config["sampling_fraction"]
    minimum = config["minimum_per_subcategory"]
    if not 0 < fraction <= 1 or minimum < 1 or frame.is_empty():
        raise ValueError("Sampling requires an eligible frame, a fraction in (0, 1], and a positive minimum.")
    rng = random.Random(config["random_seed"])
    samples, summary = [], []
    for group in frame.partition_by("subcategory", maintain_order=True):
        ids = group.get_column("product_id").to_list()
        size = min(len(ids), max(minimum, math.floor(len(ids) * fraction + 0.5)))
        chosen = rng.sample(ids, size)
        samples.append(group.filter(pl.col("product_id").is_in(chosen)))
        summary.append({"subcategory": group["subcategory"][0], "eligible_products": len(ids),
                        "sampled_products": size, "actual_fraction": size / len(ids)})
    sampled = pl.concat(samples)
    report(sampled, reports, "sampled_product_ids")
    report(pl.DataFrame(summary), reports, "sampling_by_subcategory")
    return sampled


def weighted_quantile(frequencies, probability):
    """Compute a linearly interpolated quantile from exact price frequencies."""
    total = frequencies["events"].sum()
    if not total:
        return None
    rank = (total - 1) * probability
    cumulative = frequencies["events"].cum_sum()
    low = frequencies["price"][cumulative.search_sorted(math.floor(rank) + 1)]
    high = frequencies["price"][cumulative.search_sorted(math.ceil(rank) + 1)]
    return low + (high - low) * (rank % 1)


def comparison(query, selected, reports):
    stages = {"eligible": query, "sampled": selected}
    metrics, distributions = {}, {}
    for stage, events in stages.items():
        print(f"Validating {stage} events", flush=True)
        metrics[stage] = collect(events.select(
            pl.len().alias("events"), pl.col("product_id").n_unique().alias("unique_products"),
            unique_estimate("user_id"), unique_estimate("user_session"), *price_summary(),
        )).row(0, named=True)
        prices = counts(events.filter(pl.col("price").is_finite()), "price")
        for label, probability in (("price_q1", .25), ("price_median", .5), ("price_q3", .75)):
            metrics[stage][label] = weighted_quantile(prices, probability)
        distributions[stage] = {
            key: counts(events, key) for key in ("subcategory", "brand", "event_type", "date", "month")
        }
        distributions[stage]["price_bin"] = counts(
            events.filter(pl.col("price").is_finite()).with_columns(
                ((pl.col("price") / 25).floor() * 25).alias("price_bin")
            ), "price_bin",
        )
    rows = [{"dimension": "summary", "value": key, "eligible": value,
             "sampled": metrics["sampled"][key]} for key, value in metrics["eligible"].items()]
    for key, left in distributions["eligible"].items():
        right = distributions["sampled"][key]
        left = left.with_columns(pl.col(key).cast(pl.String).fill_null(MISSING))
        right = right.with_columns(pl.col(key).cast(pl.String).fill_null(MISSING))
        merged = left.join(right, on=key, how="full", coalesce=True).fill_null(0).sort(key)
        totals = (left["events"].sum(), right["events"].sum())
        for value, before, after in merged.iter_rows():
            before_share = before / totals[0] if totals[0] else None
            after_share = after / totals[1] if totals[1] else None
            rows.append({"dimension": key, "value": value, "eligible": before, "sampled": after,
                         "eligible_share": before_share, "sampled_share": after_share,
                         "share_difference": after_share - before_share if totals[0] and totals[1] else None})
    report(pl.DataFrame(rows, infer_schema_length=None), reports, "sampling_comparison")
    return metrics


def run(root, config, *, refresh_inspection=True):
    start = perf_counter()
    reports = root / "reports"
    intermediate = root / "data/intermediate"
    processed = root / "data/processed"
    for directory in (reports, intermediate, processed):
        directory.mkdir(parents=True, exist_ok=True)

    months = {}
    for filename in config["files"]:
        month = filename.removesuffix(".csv.gz")
        months[month] = pl.scan_parquet(intermediate / month / "events.parquet").with_columns(
            pl.col("event_time").str.slice(0, 10).alias("date"),
            pl.col("event_time").str.slice(0, 7).alias("month"),
        )
    combined = pl.concat(months.values())
    scopes = {**months, "combined": combined}
    if refresh_inspection:
        inspect(scopes, reports)

    history = combined.filter(pl.col("date").is_between(
        pl.lit(config["history_start"]), pl.lit(config["history_end_exclusive"]), closed="left"))
    frame = category_mapping(history, combined, config, reports)
    frame.write_parquet(intermediate / "eligible_products.parquet")
    sampled = draw_sample(frame, config, reports)
    print(f"Frozen frame: {frame.height:,} products; sampled: {sampled.height:,}", flush=True)

    eligible = combined.join(frame.lazy(), on="product_id", how="inner")
    print("Materializing eligible electronics events for validation", flush=True)
    eligible_path = intermediate / "historically_eligible_events.parquet"
    eligible_pending = eligible_path.with_suffix(".partial")
    eligible.sink_parquet(eligible_pending, engine="streaming")
    os.replace(eligible_pending, eligible_path)
    eligible = pl.scan_parquet(eligible_path)
    selected = combined.join(sampled.lazy(), on="product_id", how="inner")
    target = processed / "electronics_sampled_events.parquet"
    pending = target.with_suffix(".partial")
    selected.select(*COLUMNS).sink_parquet(pending, engine="streaming")
    os.replace(pending, target)

    actual = pl.scan_parquet(target)
    selected_for_validation = actual.join(sampled.lazy(), on="product_id", how="inner").with_columns(
        pl.col("event_time").str.slice(0, 10).alias("date"),
        pl.col("event_time").str.slice(0, 7).alias("month"),
    )
    metrics = comparison(eligible, selected_for_validation, reports)
    assert collect(actual.select(pl.len())).item() == metrics["sampled"]["events"]
    assert collect(actual.select(pl.col("product_id").n_unique())).item() == sampled.height
    raw_summary = pl.read_csv(reports / "raw_data_summary.csv")
    stages = pl.DataFrame([
        {"stage": "raw", "events": raw_summary["events"][0], "products": raw_summary["approx_unique_product_id"][0],
         "product_count_method": "approximate"},
        {"stage": "historically_eligible", "events": metrics["eligible"]["events"], "products": frame.height,
         "product_count_method": "exact"},
        {"stage": "sampled", "events": metrics["sampled"]["events"], "products": sampled.height,
         "product_count_method": "exact"},
    ])
    report(stages, reports, "data_selection_summary")
    print(stages, flush=True)
    write_dictionary(reports)
    print(f"Selection and validation completed in {perf_counter() - start:.1f}s", flush=True)


def write_dictionary(reports):
    descriptions = [
        "Original event timestamp in UTC", "Original interaction type", "Product identifier",
        "Product category identifier", "Dotted category code", "Reported product brand",
        "Reported product price", "Customer identifier", "Session identifier",
    ]
    report(pl.DataFrame([
        {"variable": field.name, "parquet_type": str(field.type), "description": description}
        for field, description in zip(SCHEMA, descriptions)
    ]), reports, "data_dictionary")

