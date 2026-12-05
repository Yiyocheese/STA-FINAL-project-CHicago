"""Descriptive feature analysis and exploratory outcome comparisons."""

import numpy as np
import pandas as pd
from scipy import stats

TARGET = "y"
EXCLUDE = {"user_id", "product_id", "cart_time_utc", "split", TARGET}


def numerical_summary(frame, columns):
    values = frame[columns]
    summary = values.describe(percentiles=[.01, .25, .5, .75, .99]).T
    summary["missing_pct"] = 100 * values.isna().mean()
    summary["iqr"] = summary["75%"] - summary["25%"]
    summary["skew"] = values.skew()
    summary["zeros"] = values.eq(0).sum()
    summary["outside_iqr"] = (
        values.lt(summary["25%"] - 1.5 * summary["iqr"]) |
        values.gt(summary["75%"] + 1.5 * summary["iqr"])
    ).sum()
    return summary


def categorical_summary(frame, columns):
    output = []
    for column in columns:
        counts = frame[column].astype("string").fillna("(missing)").value_counts()
        for value, count in counts.items():
            output.append({"variable": column, "level": value, "count": count,
                           "share": count / len(frame), "rare_under_30": count < 30})
    return pd.DataFrame(output)


def outcome_rates(frame, column):
    rates = frame.groupby(column, dropna=False, observed=True)[TARGET].agg(
        episodes="size", abandoned="sum", abandonment_rate="mean"
    )
    rates["converted"] = rates["episodes"] - rates["abandoned"]
    n, p = rates["episodes"], rates["abandonment_rate"]
    z = 1.959964
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    margin = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return rates.assign(wilson_low=center - margin, wilson_high=center + margin)


def continuous_associations(frame, columns):
    rows = []
    for column in columns:
        pairs = frame[[column, TARGET]].dropna()
        converted = pairs.loc[pairs[TARGET] == 0, column]
        abandoned = pairs.loc[pairs[TARGET] == 1, column]
        if min(len(converted), len(abandoned)) < 2 or pairs[column].nunique() < 2:
            continue
        pooled = np.sqrt((converted.var() + abandoned.var()) / 2)
        effect = stats.pointbiserialr(pairs[TARGET], pairs[column])
        rows.append({
            "variable": column, "observed": len(pairs),
            "mean_converted": converted.mean(), "mean_abandoned": abandoned.mean(),
            "median_converted": converted.median(), "median_abandoned": abandoned.median(),
            "point_biserial": effect.statistic,
            "standardized_mean_difference": (abandoned.mean() - converted.mean()) / pooled if pooled else np.nan,
            "unadjusted_p": effect.pvalue,
        })
    return pd.DataFrame(rows).sort_values("point_biserial", key=abs, ascending=False)


def categorical_associations(frame, columns):
    rows = []
    for column in columns:
        levels = frame[column].astype("string").fillna("(missing)")
        counts = levels.value_counts()
        levels = levels.where(levels.map(counts) >= 30, "(pooled rare)")
        contingency = pd.crosstab(levels, frame[TARGET])
        degrees = min(contingency.shape) - 1
        if degrees < 1:
            continue
        chi, p, _, expected = stats.chi2_contingency(contingency, correction=False)
        rows.append({"variable": column, "cramers_v": np.sqrt(chi / (len(frame) * degrees)),
                     "unadjusted_p": p, "cells_expected_under_5": int((expected < 5).sum())})
    return pd.DataFrame(rows).sort_values("cramers_v", ascending=False)


def correlation_tables(frame, columns):
    correlations = {method: frame[columns].corr(method=method) for method in ("pearson", "spearman")}
    pairs = []
    for method, matrix in correlations.items():
        for index, name in enumerate(columns):
            for other in columns[index + 1:]:
                value = matrix.loc[name, other]
                if abs(value) > .85:
                    pairs.append({"method": method, "predictor": name, "other": other, "correlation": value})
    return correlations, pd.DataFrame(pairs)
