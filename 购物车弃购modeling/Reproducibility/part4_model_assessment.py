"""Team 3, Part 4: diagnostics for the locked cart-abandonment model H.

Place next to _model.py and run: python part4_model_assessment.py
Dependencies: numpy, pandas, scipy, pyarrow, statsmodels and matplotlib.
The script prints diagnostics and saves aggregate CSVs and PNGs in part4_outputs/.
Selection uses pooled forward validation only. Test curves describe stability.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _model import Design, KEYS, PARQUET_PATH, TIMES, WINDOW, metrics, model_fit, read_data

HERE = Path(__file__).resolve().parent


def forward_predictions(train, results):
    """Use the team's four expanding windows, including the 24-hour outcome gap."""
    windows = []
    for i, (start, end) in enumerate(zip(TIMES, TIMES[1:])):
        earlier = train.loc[train.cart_time_utc + WINDOW < start]
        valid = train.loc[train.cart_time_utc.between(start, end, inclusive="left")]
        design = Design(earlier, "H")
        fit = model_fit(earlier, design)
        risk = fit.predict(design.matrix(valid))
        expected = results["cv"]["H"]["folds"][i]
        actual = metrics(valid.y, risk)
        for key in ("n", "auc", "log_loss", "brier"):
            np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-9)
        windows.append(valid[["y"]].assign(p_abandon_H=risk))
    return pd.concat(windows, verify_integrity=True)


def threshold_metrics(scores, cutoff):
    """Class 1 means no purchase within 24 hours. A tie triggers a flag."""
    abandoned = scores.y.eq(1)
    flagged = scores.p_abandon_H.ge(cutoff)
    tp = int((flagged & abandoned).sum())
    fp = int((flagged & ~abandoned).sum())
    fn = int((~flagged & abandoned).sum())
    tn = int((~flagged & ~abandoned).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "cutoff": cutoff, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "flagged": tp + fp, "coverage": flagged.mean(),
        "precision": precision, "recall": recall, "F1": 2 * tp / (2 * tp + fp + fn),
        "specificity": specificity, "Youden_J": recall + specificity - 1,
        "lift": precision / abandoned.mean(),
    }


def sensitivity(scores, grid):
    return pd.DataFrame([threshold_metrics(scores, k / 100) for k in grid]).set_index("cutoff")


def select_cutoff(validation):
    # Give recall and specificity equal weight. Break exact ties toward higher recall.
    low, high = 35, 70
    while True:
        table = sensitivity(validation, range(low, high + 1, 5))
        selected = table.Youden_J.idxmax()
        if selected == low / 100 and low > 0:
            low = max(0, low - 10)
        elif selected == high / 100 and high < 100:
            high = min(100, high + 10)
        else:
            # Refine near the coarse maximum using validation predictions only.
            center = round(selected * 100)
            fine = range(max(0, center - 5), min(100, center + 5) + 1)
            grid = sorted(set(range(low, high + 1, 5)) | set(fine) | {50})
            table = sensitivity(validation, grid)
            return table.Youden_J.idxmax(), table, grid


def report_thresholds(validation_table, test_scores, grid, selected, output):
    test_table = sensitivity(test_scores, grid)
    combined = pd.concat({"validation": validation_table, "test": test_table},
                         names=["period", "cutoff"])
    combined.to_csv(output / "threshold_metrics.csv")
    print("Threshold sensitivity by period")
    print(combined.round(4).to_string())
    print("Test J peak (descriptive only):", test_table.Youden_J.idxmax())
    for cutoff in dict.fromkeys([0.50, selected]):
        row = test_table.loc[cutoff]
        matrix = pd.DataFrame([[row.TN, row.FP], [row.FN, row.TP]],
                              index=["Purchased", "Abandoned"],
                              columns=["Predict purchase", "Predict abandon"]).astype(int)
        print(f"Test confusion matrix at {cutoff:.2f} (actual outcomes in rows)")
        print(matrix)
    delta = test_table.loc[selected] - test_table.loc[0.50]
    print("Change from 0.50 to validation choice:")
    print(delta[["flagged", "FP", "FN"]].astype(int).to_string())
    return test_table


def save_plots(validation, test, scores, calibration, selected, output):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 5), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    series = [("precision", "Precision", "#007D7E"), ("recall", "Recall", "#AD5629"),
              ("F1", "F1", "#657B93"), ("specificity", "Specificity", "#8060A2"),
              ("Youden_J", "Youden’s J", "#142C40")]
    for ax, table, title in zip(axes, [validation, test], ["Temporal validation", "Later test period"]):
        for column, label, color in series:
            ax.plot(table.index, table[column], label=label, color=color, linewidth=2)
        ax.axvline(selected, color="gray", linestyle=":", label=f"Validation choice {selected:.2f}")
        ax.set(title=title, xlabel="Classification threshold", ylim=(0, 1.02), xticks=table.index)
        ax.tick_params(axis="x", labelrotation=45)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(ncol=2, fontsize=9, loc="lower left")
    figure.savefig(output / "threshold_sensitivity.png", dpi=180)

    figure = Figure(figsize=(11, 5), layout="constrained")
    roc, cal = figure.subplots(1, 2)
    for ax in (roc, cal):
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    for code, color in [("H", "#007D7E"), ("B", "#657B93")]:
        risk = scores[f"p_abandon_{code}"]
        # Aggregate equal scores before accumulating true and false positives.
        counts = pd.crosstab(risk, scores.y).sort_index(ascending=False)
        rates = counts.cumsum() / counts.sum()
        auc = metrics(scores.y, risk)["auc"]
        roc.plot(np.r_[0, rates[0]], np.r_[0, rates[1]], color=color, label=f"{code}  AUC {auc:.3f}")
    roc.set(title="Test ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    roc.legend()
    cal.plot(calibration.predicted, calibration.observed, "o-", color="#007D7E")
    cal.set(title="Model H calibration by test decile", xlabel="Predicted risk",
            ylabel="Observed abandonment rate")
    figure.savefig(output / "roc_calibration.png", dpi=180)


def test_assessment(test, saved):
    scores = pd.read_csv(HERE / "holdout_predictions.csv", dtype={"user_id": str, "product_id": str}, parse_dates=["cart_time_utc"])
    scores = test[KEYS + ["y"]].merge(scores, on=KEYS + ["y"], how="left",
                                      validate="one_to_one", sort=False)
    p = scores["p_abandon_H"]
    np.testing.assert_allclose(p, saved, atol=1e-10, rtol=0)
    for code in ("B", "H"):
        print("Holdout", code, metrics(scores.y, scores[f"p_abandon_{code}"]))
    groups = pd.qcut(p, 10, duplicates="drop")
    calibration = scores.groupby(groups, observed=True).agg(
        n=("y", "size"), predicted=("p_abandon_H", "mean"), observed=("y", "mean"))
    print("Calibration by risk decile")
    calibration["gap"] = calibration.predicted - calibration.observed
    print(calibration)
    print("Average predicted risk minus observed rate:", p.mean() - scores.y.mean())
    return scores, calibration


def validation_summary(results):
    folds = pd.DataFrame(results["folds"])[["valid_start", "valid_end_exclusive", "n_valid"]]
    for code in ("B", "H"):
        folds[code] = [row["auc"] for row in results["cv"][code]["folds"]]
        print(code, "size-weighted validation AUC:", np.average(folds[code], weights=folds.n_valid))
    print(folds.to_string(index=False))


def training_diagnostics(train, design, fit, test, output):
    matrix = design.matrix(train)
    correlations = matrix.drop(columns="Intercept").corr()
    vifs = pd.Series(np.linalg.inv(correlations).diagonal(), index=correlations.columns)
    print("Variance inflation factors")
    print(vifs.sort_values(ascending=False).round(3))

    p = np.clip(np.asarray(fit.predict(matrix)), 1e-12, 1 - 1e-12)
    y = train.y.to_numpy()
    deviance = np.where(y == 1, 1, -1) * np.sqrt(-2 * np.where(y == 1, np.log(p), np.log1p(-p)))
    extreme = np.abs(deviance) > 2
    print(f"Absolute deviance residual above 2: {extreme.sum()} ({extreme.mean():.2%})")
    print("Deviance residuals above +2 / below -2:", sum(deviance > 2), sum(deviance < -2))

    # Diagonal of the weighted hat matrix, without allocating an n-by-n matrix.
    weights = p * (1 - p)
    weighted_x = matrix.to_numpy() * np.sqrt(weights[:, None])
    q, _ = np.linalg.qr(weighted_x, mode="reduced")
    leverage = np.sum(q ** 2, axis=1)
    pearson_sq = (y - p) ** 2 / weights
    cooks = pearson_sq * leverage / (matrix.shape[1] * np.maximum(1 - leverage, 1e-12) ** 2)
    print("Max leverage:", leverage.max(), "Max Cook's distance:", cooks.max())
    top_users = train.iloc[np.argsort(cooks)[-10:]].user_id.unique()
    removed = train.user_id.isin(top_users)
    missing = train.platform_recency_hours.isna()
    print("Original missing-recency odds ratio:", np.exp(fit.params["missing:platform_recency_hours"]))
    print("Removed users / episodes:", len(top_users), removed.sum())
    for label, subset in [("Original", missing), ("After removal", missing & ~removed)]:
        print(label, "missing-recency outcomes:", train.loc[subset, "y"].value_counts()
              .reindex([0, 1], fill_value=0).to_dict(), "(0 = purchased, 1 = abandoned)")


    # Keep the original design and model specification fixed for sensitivity checks.
    from scipy.optimize import linprog, minimize
    from scipy.special import expit
    from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

    x_full = matrix.to_numpy(dtype=float)
    y_full = train.y.to_numpy(dtype=float)
    x_test = design.matrix(test).to_numpy(dtype=float)
    terms = list(matrix.columns)
    order = np.argsort(-cooks, kind="stable")
    status_rows, coef_rows, metric_rows = [], [], []

    def separation_status(x, y):
        if np.linalg.matrix_rank(x) < x.shape[1]:
            return "rank deficient"
        signed = x * (2 * y - 1)[:, None]
        # Complete separation: a bounded direction with strictly positive minimum margin.
        p = x.shape[1]
        complete = linprog(np.r_[np.zeros(p), -1.0],
                           A_ub=np.c_[-signed, np.ones(len(y))],
                           b_ub=np.zeros(len(y)), bounds=[(-1, 1)] * p + [(0, None)],
                           method="highs")
        if not complete.success:
            return "complete-separation LP inconclusive"
        if complete.x[-1] > 1e-7:
            return "complete separation detected"
        quasi = linprog(-signed.mean(axis=0), A_ub=-signed,
                        b_ub=np.zeros(len(y)), bounds=[(-1, 1)] * p,
                        method="highs")
        if not quasi.success:
            return "quasi-separation LP inconclusive"
        return ("quasi-complete separation detected" if -quasi.fun > 1e-7
                else "no separation detected at LP tolerance")

    def ridge(x, y, alpha):
        # Mean negative log likelihood + L2 penalty; intercept is unpenalized.
        penalty = np.ones(x.shape[1]); penalty[terms.index("Intercept")] = 0
        def objective(beta):
            z = x @ beta
            loss = np.mean(np.logaddexp(0, z) - y * z)
            grad = x.T @ (expit(z) - y) / len(y)
            return loss + alpha * np.sum(penalty * beta ** 2) / 2, grad + alpha * penalty * beta
        res = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                       options={"maxiter": 3000, "gtol": 1e-8, "ftol": 1e-12})
        if not res.success or not np.isfinite(res.x).all():
            raise ValueError(str(res.message))
        return res.x

    def record(label, method, baseline, refit):
        for term, a, b in zip(terms, baseline, refit):
            coef_rows.append({"scenario": label, "method": method, "term": term,
                              "baseline_beta": a, "refit_beta": b, "beta_change": b-a})
        for version, beta in [("baseline", baseline), ("refit", refit)]:
            metric_rows.append({"scenario": label, "method": method, "version": version,
                                **metrics(test.y, expit(x_test @ beta))})

    alpha = 1e-4  # Prespecified diagnostic penalty, not tuned on the test set.
    try:
        ridge_baseline = ridge(x_full, y_full, alpha)
    except ValueError as exc:
        ridge_baseline = None
        print(f"Ridge baseline unavailable: {exc}")
    for mode in ("observations", "users"):
        for k in (1, 5, 10):
            label = f"top_{k}_{mode}"
            mask = np.ones(len(train), dtype=bool)
            if mode == "observations":
                mask[order[:k]] = False
            else:
                ids = train.iloc[order].user_id.drop_duplicates().iloc[:k]
                mask = ~train.user_id.isin(ids).to_numpy()
            retained = train.iloc[np.flatnonzero(mask)]
            x, y = x_full[mask], y_full[mask]
            rec = {"scenario": label, "removed_rows": int((~mask).sum()),
                   "affected_users": int(train.iloc[np.flatnonzero(~mask)].user_id.nunique()),
                   "mle_status": "ok", "separation_diagnostic": "not needed", "ridge_status": "not run"}
            try:
                refit = model_fit(retained, design, robust=False)
                record(label, "MLE", fit.params.to_numpy(), refit.params.to_numpy())
            except (ValueError, np.linalg.LinAlgError, PerfectSeparationWarning) as exc:
                rec["mle_status"] = str(exc)
                rec["separation_diagnostic"] = separation_status(x, y)
            if ridge_baseline is not None:
                try:
                    beta = ridge(x, y, alpha)
                    record(label, f"ridge_alpha_{alpha}", ridge_baseline, beta)
                    rec["ridge_status"] = "ok"
                except ValueError as exc:
                    rec["ridge_status"] = str(exc)
            status_rows.append(rec)
    # No stale results from earlier runs: write new files, even if no MLE succeeded.
    pd.DataFrame(status_rows).to_csv(output / "influence_refit_status.csv", index=False)
    pd.DataFrame(coef_rows, columns=["scenario", "method", "term", "baseline_beta", "refit_beta", "beta_change"]).to_csv(output / "influence_coefficients.csv", index=False)
    pd.DataFrame(metric_rows, columns=["scenario", "method", "version", "n", "auc", "log_loss", "brier", "actual_rate", "predicted_rate"]).to_csv(output / "influence_holdout_metrics.csv", index=False)
    (output / "influence_refit_status.txt").unlink(missing_ok=True)
    print(pd.DataFrame(status_rows).to_string(index=False))


def main():
    results = json.loads((HERE / "model_results.json").read_text(encoding="utf-8"))
    data, digest = read_data(HERE.parents[1] / PARQUET_PATH)
    if digest != results["dataset_sha256"] or results["chosen"] != "H":
        raise ValueError("Expected the data and locked model documented in the team report.")
    train = data[data.split.eq("train")]
    validation = forward_predictions(train, results)
    selected, validation_table, grid = select_cutoff(validation)
    print(f"Validation episodes: {len(validation):,}")
    print(f"Maximum validation Youden's J: {validation_table.Youden_J.max():.4f} at {selected:.2f}")

    # Lock the cutoff before scoring the later test period.
    test = data[data.split.eq("test")]
    print(f"Abandonment rates: train {train.y.mean():.2%}, test {test.y.mean():.2%}")
    print(f"Drop in percentage points: {100 * (train.y.mean() - test.y.mean()):.2f}")
    design = Design(train, "H")
    fit = model_fit(train, design)
    scores, calibration = test_assessment(test, fit.predict(design.matrix(test)))
    output = HERE / "part4_outputs"
    output.mkdir(exist_ok=True)
    calibration.to_csv(output / "calibration.csv", index_label="risk_bin")
    test_table = report_thresholds(validation_table, scores, grid, selected, output)
    save_plots(validation_table, test_table, scores, calibration, selected, output)
    validation_summary(results)
    training_diagnostics(train, design, fit, test, output)


if __name__ == "__main__":
    main()
