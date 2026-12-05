"""Define a smaller, interpretable starting feature set for logistic regression."""

import polars as pl

from .targets import write_parquet


def export_reduced_features(features, processed, reports, *, suffix=""):
    train = features.filter(pl.col("split") == "train")
    decisions = [
        {
            "feature": "price",
            "baseline_included": False,
            "reason": "Use log_price as the default price term and keep relative_category_price for category context.",
        },
        {
            "feature": "session_duration_so_far_seconds",
            "baseline_included": False,
            "reason": "Nearly collinear with first target-view-to-cart time where both are observed. Keep duration as an alternative.",
        },
        {
            "feature": "price_missing_at_cart",
            "baseline_included": train["price_missing_at_cart"].n_unique() > 1,
            "reason": "Include only with training variation. Preserve the flag in the full dataset for quality monitoring.",
        },
    ]
    removed = [row["feature"] for row in decisions if not row["baseline_included"]]
    reduced = features.drop(removed)
    assert reduced.height == features.height
    write_parquet(reduced, processed / f"cart_episode_features_24h_reduced{suffix}.parquet")
    audit = pl.DataFrame(decisions)
    audit.write_csv(reports / f"feature_reduction_decisions{suffix}.csv")
    return reduced, audit
