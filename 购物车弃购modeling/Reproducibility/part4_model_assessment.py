"""Team 3, Part 4: diagnostics for the locked cart-abandonment model H.

Place next to _model.py and run: python part4_model_assessment.py
Dependencies: numpy, pandas, scipy, pyarrow, statsmodels (also used by Member 3).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _model import Design, KEYS, PARQUET_PATH, metrics, model_fit, read_data

HERE = Path(__file__).resolve().parent


def test_assessment(test, saved):
    scores = pd.read_csv(HERE / "holdout_predictions.csv", dtype={"user_id": str, "product_id": str}, parse_dates=["cart_time_utc"])
    scores = test[KEYS + ["y"]].merge(scores, on=KEYS + ["y"], how="left",
                                      validate="one_to_one", sort=False)
    p = scores["p_abandon_H"]
    np.testing.assert_allclose(p, saved, atol=1e-10, rtol=0)
    for code in ("B", "H"):
        print("Holdout", code, metrics(scores.y, scores[f"p_abandon_{code}"]))
    print("Counts by observed outcome (rows) and 50% flag (columns)")
    print(pd.crosstab(scores.y, p >= 0.5))
    positive = scores.y.eq(1)
    flagged = p >= 0.5
    print("Recall:", flagged[positive].mean(), "Precision:", positive[flagged].mean())
    groups = pd.qcut(p, 10, labels=range(1, 11))
    calibration = scores.groupby(groups, observed=True).agg(
        n=("y", "size"), predicted=("p_abandon_H", "mean"), observed=("y", "mean"))
    print("Calibration by risk decile")
    print(calibration.assign(gap=calibration.predicted - calibration.observed))


def validation_summary(results):
    folds = pd.DataFrame(results["folds"])[["valid_start", "valid_end_exclusive", "n_valid"]]
    for code in ("B", "H"):
        folds[code] = [row["auc"] for row in results["cv"][code]["folds"]]
        print(code, "size-weighted validation AUC:", np.average(folds[code], weights=folds.n_valid))
    print(folds.to_string(index=False))


def training_diagnostics(train, design, fit):
    matrix = design.matrix(train)
    correlations = matrix.drop(columns="Intercept").corr()
    vifs = pd.Series(np.linalg.inv(correlations).diagonal(), index=correlations.columns)
    print("Variance inflation factors")
    print(vifs.sort_values(ascending=False).round(3))

    p = np.asarray(fit.predict(matrix))
    y = train.y.to_numpy()
    deviance = np.where(y == 1, 1, -1) * np.sqrt(-2 * np.where(y == 1, np.log(p), np.log1p(-p)))
    print("Deviance residuals above +2 / below -2:", sum(deviance > 2), sum(deviance < -2))

    # Diagonal of the weighted hat matrix, without allocating an n-by-n matrix.
    weights = p * (1 - p)
    weighted_x = matrix.to_numpy() * np.sqrt(weights[:, None])
    q, _ = np.linalg.qr(weighted_x, mode="reduced")
    leverage = np.sum(q ** 2, axis=1)
    pearson_sq = (y - p) ** 2 / weights
    cooks = pearson_sq * leverage / (matrix.shape[1] * (1 - leverage) ** 2)
    print("Max leverage:", leverage.max(), "Max Cook's distance:", cooks.max())
    top_users = train.iloc[np.argsort(cooks)[-10:]].user_id.unique()
    removed = train.user_id.isin(top_users)
    missing = train.platform_recency_hours.isna()
    print("Original missing-recency odds ratio:", np.exp(fit.params["missing:platform_recency_hours"]))
    print("Removed users / episodes:", len(top_users), removed.sum())
    for label, subset in [("Original", missing), ("After removal", missing & ~removed)]:
        print(label, "missing-recency outcomes:", train.loc[subset, "y"].value_counts()
              .reindex([0, 1], fill_value=0).to_dict(), "(0 = purchased, 1 = abandoned)")


def main():
    results = json.loads((HERE / "model_results.json").read_text(encoding="utf-8"))
    data, digest = read_data(HERE.parents[1] / PARQUET_PATH)
    if digest != results["dataset_sha256"] or results["chosen"] != "H":
        raise ValueError("Expected the data and locked model documented in the team report.")
    train = data[data.split.eq("train")]
    test = data[data.split.eq("test")]
    design = Design(train, "H")
    fit = model_fit(train, design)
    test_assessment(test, fit.predict(design.matrix(test)))
    validation_summary(results)
    training_diagnostics(train, design, fit)


if __name__ == "__main__":
    main()
