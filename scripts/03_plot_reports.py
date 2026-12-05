"""Render figures from the full-run CSV reports."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

REPORTS = Path(__file__).resolve().parents[1] / "reports"
FIGURES = REPORTS / "figures"


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def bar_report(file, column, title, top):
    data = pd.read_csv(REPORTS / f"{file}.csv")
    data = data[data["scope"] == "combined"].nlargest(top, "events")
    labels = data[column].fillna("(missing)")
    fig, ax = plt.subplots(figsize=(9, max(3, 0.32 * len(labels))))
    ax.barh(labels, data["events"] / 1e6, color="#246588")
    ax.invert_yaxis()
    ax.set(xlabel="Events (millions)", title=title)
    save(fig, file)


def main():
    FIGURES.mkdir(exist_ok=True)
    bar_report("category_distribution", "category_code", "Most common category codes", 15)
    bar_report("event_type_distribution", "event_type", "Event types in the raw data", 20)
    daily = pd.read_csv(REPORTS / "daily_event_volume.csv")
    daily = daily[(daily["scope"] == "combined") & daily["date"].notna()]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(pd.to_datetime(daily["date"]), daily["events"] / 1e6, color="#246588")
    ax.set(ylabel="Events (millions)", title="Daily event volume (UTC)")
    fig.autofmt_xdate()
    save(fig, "daily_event_volume")

    compare = pd.read_csv(REPORTS / "sampling_comparison.csv")
    prices = compare[compare["dimension"] == "price_bin"].copy()
    prices["bin"] = prices["value"].astype(float)
    prices = prices.sort_values("bin")
    visible = prices[prices["bin"].between(0, 975)]
    fig, ax = plt.subplots(figsize=(9, 4))
    for stage in ("eligible", "sampled"):
        ax.bar(visible["bin"], visible[f"{stage}_share"], width=25, align="edge", alpha=.55, label=stage.title())
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(xlabel="Recorded price (25-unit bins, 0 to <1,000 shown)", ylabel="Share of finite prices",
           title="Price distribution before and after sampling")
    ax.legend()
    save(fig, "price_distribution")

    subcategories = compare[compare["dimension"] == "subcategory"].nlargest(12, "eligible_share")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(subcategories["value"], subcategories["eligible_share"], height=.64, label="Eligible", color="#246588")
    ax.barh(subcategories["value"], subcategories["sampled_share"], height=.28, label="Sampled", color="#ec9a42")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set(xlabel="Share of events", title="Leading subcategories before and after sampling")
    ax.legend()
    save(fig, "before_vs_after_sampling")


if __name__ == "__main__":
    main()
