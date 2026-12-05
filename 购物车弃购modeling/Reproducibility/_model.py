"""Member 3 model. Python 3.11+; pip install numpy pandas scipy statsmodels pyarrow.

Run: python member3_model.py --output-dir ./member3_results
Optionally supply the pinned dataset locally with --data PATH.
"""

import argparse
import hashlib
import io
import json
import warnings
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow.parquet as parquet
import statsmodels.api as sm
from scipy.stats import norm, rankdata
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning


COMMIT = "7135d306521e1cc094a8f6631503c5d2dee32271"
REPO = "https://github.com/Yiyocheese/STA-FINAL-project-CHicago"
PARQUET_PATH = "data/processed/cart_episode_features_24h_reduced_extended_history.parquet"
SOURCE = f"https://raw.githubusercontent.com/Yiyocheese/STA-FINAL-project-CHicago/{COMMIT}/{PARQUET_PATH}"
KEYS = ["user_id", "product_id", "cart_time_utc"]
TIMES = pd.to_datetime(["2020-01-29", "2020-02-02", "2020-02-06",
                        "2020-02-10", "2020-02-15"], utc=True)
WINDOW = pd.Timedelta(hours=24)
OTHER = "(Other subcategories)"
BASE = ("log_price", "platform_views_30d", "platform_cart_events_30d",
        "platform_purchases_30d", "platform_active_days_30d", "platform_recency_hours")
HIST = ("sampled_electronics_customer_history_abandonment_rate", "platform_avg_purchase_price_30d")
VARIANTS = {
    "B": ("Baseline", False, False, False),
    "T": ("Transformed behavior", True, False, False),
    "H": ("T + two history features", True, True, False),
    "I": ("T + price by subcategory", True, False, True),
    "HI": ("T + history + interaction", True, True, True),
}
PRACTICAL_MARGIN = 0.001


def read_data(path):
    if path is None:
        with urlopen(SOURCE, timeout=30) as response:
            payload = response.read()
    else:
        payload = Path(path).read_bytes()
    data = parquet.read_table(io.BytesIO(payload)).to_pandas()
    data["cart_time_utc"] = pd.to_datetime(data.cart_time_utc, utc=True)
    data = data.sort_values(KEYS[2:]+KEYS[:2]).reset_index(drop=True)
    assert data.groupby("split").size().to_dict() == {"train": 24652, "test": 10083}
    assert data.y.notna().all() and set(data.y) == {0, 1}
    assert not data[KEYS].isna().any().any() and not data.duplicated(KEYS).any()
    a, b = (data.loc[data.split.eq(split), "cart_time_utc"] for split in ("train", "test"))
    assert a.max() + WINDOW < b.min()
    return data, hashlib.sha256(payload).hexdigest()


class Design:
    def __init__(self, train, variant):
        _, self.transform, self.history, self.interaction = VARIANTS[variant]
        self.names = BASE + (HIST if self.history else ())
        self.numerics = {}
        for name in self.names:
            values = self.numeric(train, name)
            median = values.median()
            filled = values.fillna(median)
            center, scale = float(filled.mean()), float(filled.std(ddof=0))
            if not np.isfinite(scale) or scale == 0:
                raise ValueError(f"No training variation in {name}")
            self.numerics[name] = (float(median), center, scale, bool(values.isna().any()))

        # Stable categories; map rare and unseen levels to a trained pooled group.
        counts = train.subcategory.fillna(OTHER).value_counts().sort_index().sort_values(
            ascending=False, kind="stable")
        self.keep = counts[counts >= 100].drop(OTHER, errors="ignore").index[:12].tolist()
        if not self.keep or sum(counts.loc[self.keep]) == len(train):
            raise ValueError("Expected a reference and a represented pooled subcategory")
        self.reference = self.keep[0]
        self.levels = [*self.keep[1:], OTHER]

    def numeric(self, rows, name):
        values = rows[name].astype(float)
        if self.transform and (name in BASE[1:] or name == HIST[1]):
            values = np.log1p(values)
        return values

    def matrix(self, rows):
        terms = {"Intercept": np.ones(len(rows))}
        for name, (median, center, scale, missing) in self.numerics.items():
            raw = self.numeric(rows, name)
            terms[name] = ((raw.fillna(median) - center) / scale).to_numpy()
            if missing:
                terms[f"missing:{name}"] = raw.isna().to_numpy(dtype=float)
        group = rows.subcategory.where(rows.subcategory.isin(self.keep), OTHER)
        for level in self.levels:
            dummy = group.eq(level).to_numpy(dtype=float)
            terms[f"category:{level}"] = dummy
            if self.interaction:
                terms[f"price_x_category:{level}"] = dummy * terms["log_price"]
        x = pd.DataFrame(terms, index=rows.index)
        if not np.isfinite(x.to_numpy()).all():
            raise ValueError("Invalid design matrix")
        return x


def model_fit(train, design, robust=False):
    x = design.matrix(train)
    y = train.y.astype(float)
    if np.linalg.matrix_rank(x.to_numpy()) != x.shape[1]:
        raise ValueError("Rank-deficient model")
    kwargs = {"cov_type": "cluster", "cov_kwds": {"groups": train.user_id.to_numpy()}} if robust else {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerfectSeparationWarning)
        fit = sm.Logit(y, x).fit(disp=False, maxiter=120, tol=1e-9, **kwargs)
    if (not fit.mle_retvals["converged"] or not np.isfinite(fit.params).all()
            or not np.isfinite(fit.bse).all()):
        raise ValueError("Invalid or nonconverged logistic fit")
    return fit


def metrics(actual, predicted):
    y, p = np.asarray(actual, dtype=float), np.clip(np.asarray(predicted), 1e-12, 1-1e-12)
    pos = y.sum()
    ranks = rankdata(p)
    auc = (ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos))
    return {"n": len(y), "auc": float(auc), "log_loss": float(-np.mean(y*np.log(p) + (1-y)*np.log1p(-p))),
            "brier": float(np.mean((p-y)**2)), "actual_rate": float(y.mean()), "predicted_rate": float(p.mean())}


def time_cv(train):
    results, cutoffs = {}, []
    for code in VARIANTS:
        scores = []
        for i, (start, end) in enumerate(zip(TIMES, TIMES[1:])):
            training = train.loc[train.cart_time_utc + WINDOW < start]
            validation = train.loc[train.cart_time_utc.ge(start) & train.cart_time_utc.lt(end)]
            assert not set(training.index).intersection(validation.index)
            assert training.cart_time_utc.max() + WINDOW < validation.cart_time_utc.min()
            design = Design(training, code)
            fit = model_fit(training, design)
            scores.append(metrics(validation.y, fit.predict(design.matrix(validation))))
            if code == "B":
                cutoffs.append({"n_train": len(training), "n_valid": len(validation),
                                "train_max": training.cart_time_utc.max().isoformat(),
                                "valid_start": str(start.date()), "valid_end_exclusive": str(end.date())})
        results[code] = {
            "folds": scores,
            **{metric: float(np.average([s[metric] for s in scores], weights=[s["n"] for s in scores]))
               for metric in ("log_loss", "auc", "brier")},
        }
        print(f"{code}: forward CV log loss {results[code]['log_loss']:.6f}", flush=True)
    return results, cutoffs


def restriction(fit, weights):
    return np.array([weights.get(name, 0) for name in fit.params.index], dtype=float)


def wald(fit, terms):
    matrix = np.vstack([restriction(fit, {name: 1}) for name in terms])
    test = fit.wald_test(matrix, scalar=True)
    return {"df": len(terms), "chi2": float(test.statistic), "p": float(test.pvalue)}


def contrast(fit, weights):
    a = restriction(fit, weights)
    beta = float(a @ fit.params)
    se = float(np.sqrt(a @ fit.cov_params().to_numpy() @ a))
    margin = 1.959963984540054 * se
    lo, hi = beta-margin, beta+margin
    return dict(beta=beta, se=se, p=float(2*norm.sf(abs(beta/se))),
                or_value=float(np.exp(beta)), low=float(np.exp(lo)), high=float(np.exp(hi)))


def inference(train, fit, design):
    effects = [{**contrast(fit, {name: 1}), "term": name}
               for name in fit.params.index]
    tests = []
    price_terms = ["log_price"] + [name for name in fit.params.index if name.startswith("price_x_category:")]
    category_terms = [name for name in fit.params.index
                      if name.startswith(("category:", "price_x_category:"))]
    tests.extend([{"term": "Price (all price terms)", **wald(fit, price_terms)},
                  {"term": "Subcategory (all subcategory terms)", **wald(fit, category_terms)}])
    for name in design.names[1:]:
        terms = [name] + ([f"missing:{name}"] if f"missing:{name}" in fit.params else [])
        tests.append({"term": name, **wald(fit, terms)})

    examples = []
    price, reference = design.numerics["log_price"], design.reference
    low, high = train.log_price.quantile([.25, .75])
    delta = float((high-low) / price[2])
    compare_levels = [reference, *design.levels[:2]] if design.interaction else [reference]
    for level in compare_levels:
        weights = {"log_price": delta}
        if design.interaction and level != reference:
            weights[f"price_x_category:{level}"] = delta
        examples.append({"label": f"Price P25 to P75 | {level}" if design.interaction
                         else "Price P25 to P75 (all subcategories)", **contrast(fit, weights)})
    for name in ("platform_purchases_30d", "platform_cart_events_30d", "platform_recency_hours"):
        if name == "platform_recency_hours":
            a, b = 1.0, 24.0
        else:
            a, b = train[name].quantile([.25, .75])
            if a == b:
                a, b = train[name].quantile([.25, .95])
        if design.transform:
            change = np.log1p(b)-np.log1p(a)
        else:
            change = b-a
        if change:
            examples.append({"label": f"{name} | {a:.3g} to {b:.3g}",
                             **contrast(fit, {name: float(change/design.numerics[name][2])})})
    return effects, tests, examples, [float(np.expm1(low)), float(np.expm1(high))]


def full_analysis(data, sha):
    train = data.loc[data.split.eq("train")].copy()
    cv, folds = time_cv(train)
    best = min(cv, key=lambda code: cv[code]["log_loss"])
    # Simpler specification if its loss is within the predetermined practical margin.
    chosen = next(code for code in VARIANTS if cv[code]["log_loss"] <= cv[best]["log_loss"] + PRACTICAL_MARGIN)
    print(f"Locked {chosen}; now fitting the full training period.", flush=True)
    designs = {code: Design(train, code) for code in VARIANTS}
    fitted = {code: model_fit(train, designs[code], robust=True) for code in VARIANTS}
    fit, design = fitted[chosen], designs[chosen]
    effects, tests, examples, price_range = inference(train, fit, design)
    interaction = {}
    for code in ("I", "HI"):
        terms = [name for name in fitted[code].params.index if name.startswith("price_x_category:")]
        _, _, examples_i, _ = inference(train, fitted[code], designs[code])
        interaction[code] = {**wald(fitted[code], terms),
                             "price_contrasts": [x for x in examples_i if x["label"].startswith("Price")]}
    history = {}
    for code in ("H", "HI"):
        terms = [name for name in fitted[code].params.index if name in HIST or name.removeprefix("missing:") in HIST]
        history[code] = wald(fitted[code], terms)
    test = data.loc[data.split.eq("test")].copy()
    holdout = {}
    predictions = test[KEYS+["y"]].copy()
    for code in dict.fromkeys(("B", chosen)):
        pred = fitted[code].predict(designs[code].matrix(test)).to_numpy()
        holdout[code] = metrics(test.y, pred)
        predictions[f"p_abandon_{code}"] = pred
    result = {
        "source": SOURCE, "repo": REPO, "commit": COMMIT, "dataset_sha256": sha,
        "train_n": len(train), "test_n": len(test), "train_rate": float(train.y.mean()),
        "test_rate": float(test.y.mean()), "train_users": int(train.user_id.nunique()),
        "folds": folds, "cv": cv, "model_aic": {code: float(obj.aic) for code, obj in fitted.items()},
        "selection_margin": PRACTICAL_MARGIN, "best_cv": best, "chosen": chosen,
        "holdout": holdout, "interaction": interaction, "history": history,
        "terms": effects, "tests": tests, "contrasts": examples, "price_range": price_range,
        "baseline_terms": [{"term": name, **contrast(fitted["B"], {name: 1})}
                           for name in fitted["B"].params.index],
        "reference_subcategory": design.reference, "retained_subcategories": design.keep,
        "design_scalers": design.numerics, "picked_transform": design.transform,
        "picked_history": design.history, "picked_interaction": design.interaction,
        "model_names": {code: spec[0] for code, spec in VARIANTS.items()},
        "design_terms": list(fit.params.index),
    }
    return result, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("member3_results"))
    args = parser.parse_args()
    data, sha = read_data(args.data)
    results, predictions = full_analysis(data, sha)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/"model_results.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    predictions.to_csv(args.output_dir/"holdout_predictions.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
