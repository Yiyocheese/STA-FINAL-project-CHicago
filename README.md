# STA Final presentation

[Bilingual modeling handoff](MODELING_HANDOFF.md)

The modeling-ready Parquet is included in the repository. See the handoff
for a first model and the temporal evaluation rules. Raw event archives are
needed only to regenerate the data and historical features.

Install uv, then run these commands from the project folder.

```sh
uv python install 3.11.9
uv sync --locked
uv run --locked jupyter lab
```

Place `2020-Jan.csv.gz` and `2020-Feb.csv.gz` in the `raw data/` folder under the project root.
Open `notebooks/01_data_preview.ipynb` in JupyterLab and select **Run > Run All Cells**.
The notebook reads the first 5,000 events per file and shows event counts for those rows.
Put reusable Python functions in `src/sta_final/`.

When sharing the project, include `src/`, `scripts/`, `config/`,
`notebooks/`, `pyproject.toml`, `.python-version`, and `uv.lock`. Share the two compressed datasets separately or
include them in the shared folder. Each teammate recreates their own `.venv`
with the commands above.

## Full data selection

This stage prepares shopping-cart abandonment data from the January and February
2020 REES46 multi-category marketplace event files. Attach both gzip source files
under `raw data/` with their original names. The raw files are opened read-only.

From the project root, after `uv sync --locked`, run:

```sh
uv run --locked python scripts/01_stage_raw.py
uv run --locked python scripts/02_select_and_validate.py
uv run --locked python scripts/03_plot_reports.py
```

Open `notebooks/02_data_selection.ipynb` to inspect the generated reports and
figures. To generate them from the notebook, set `RUN_PIPELINE = True` and run
all cells with the project kernel.

The staging step parses gzip CSV in 32 MiB blocks into monthly Zstandard Parquet
files under `data/intermediate/`. It validates the headers, keeps the nine
source fields, represents IDs and timestamp text as strings, parses price as a
double, and represents empty CSV fields as null. Selection uses Polars streaming
queries with two threads by default. Allow several gigabytes of free disk space
for staging and outputs. Staging is reusable when changing sampling rules.

### Inspection and selection

- Raw summaries have exact event totals, missing and invalid ID counts, daily
  counts, category counts, event-type counts and basic finite-price statistics.
  Fields starting with `approx_unique_` are Polars cardinality estimates for
  non-null values. The identifier format checks are diagnostic. Numeric IDs
  should be positive integers, and session IDs should be UUID-shaped.
- `config/data_selection_config.json` specifies the UTC history window, category
  prefixes, sample fraction, minimum stratum size, and seed. The category mapping
  report records all observed codes and the corresponding inclusion decision.
  Consumer electronics and computer equipment use the configured prefixes.
  Household appliances are outside these prefixes.
- The frame uses January 1 through January 14 UTC. A valid product ID must have
  exactly one distinct nonmissing category code in that period, and the code
  must qualify as electronics. History conflicts are excluded from the frame.
  Conflicts observed across the full two months are reported separately and
  cannot change the frozen frame. Products first observed later or seen without
  a category during the history window are outside the study population.
- Sort strata and IDs before drawing with seed 42. The target within each
  subcategory is 10% with nearest-integer rounding and at least one product.
  Use one sampled ID list for both months and keep all matching events,
  including events with a missing category or brand. The full output retains
  the nine source columns and leaves event types and timestamps available for
  the eventual 24-hour outcome window.
- Compare the entire frozen-frame event population against the sampled events
  over the same two months. The comparison includes event shares by category,
  brand, type, day, month and price bin, and exact price quartiles computed from
  frequency tables. Unique user and session counts are approximate. The share
  of events retained can differ from the share of products retained.

### Outputs and later modeling

- `reports/` contains the raw and monthly summaries, distributions, missing
  values, category mapping and conflicts, sampled IDs, validation, retention
  counts, and the data dictionary. Figures are in `reports/figures/`.
- `data/processed/electronics_sampled_events.parquet` contains all January and
  February events for the sampled products. Its row count measures events.
  The number of valid modeling episodes is unknown until labels are constructed.
- The initial paired-window design used January 1-14 for history and the frame, January 15-February 14 for
  training, February 15 for the training outcome buffer, February 16–28 for
  testing, and February 29 for the testing outcome buffer. All dates are UTC.
  Keep buffer events for outcomes and historical feature calculations.
- A later label should link a cart to a strictly later same-user, same-product
  purchase within 24 hours across sessions, handle repeated carts and ambiguous
  timestamp ties, and leave right-censored carts unlabeled. Event-count ratios
  should not be used as cart conversion rates. Customer-wide features need
  pre-prediction events across the original platform, including unsampled products.
- Treat the two-month choice as a design decision to reduce overlap with
  year-end promotions and later pandemic-era changes. Seasonal and promotional
  influences may still be present.

Sources: [Kaggle dataset](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store)
and [REES46 data provider](https://data.rees46.com/).

## Target variables for the model team

After generating the sampled events, open
`notebooks/03_cart_abandonment_targets.ipynb` and run all cells to regenerate
both labels, verify the paired cohorts, and view the summary. The notebook and
CLI both call the implementation in `src/sta_final/targets.py`.

To run from the command line:

```sh
uv run --locked python scripts/04_build_targets.py
```

The two model files in `data/processed/` are `cart_abandonment_24h.parquet`
and `cart_abandonment_72h.parquet`. They use identical keys
(`user_id`, `product_id`, `cart_time_utc`) and identical `split` values.
Use `y` as the binary response. A value of 0 means a strictly later purchase
within the specified window, including the exact deadline. A value of 1 means
complete follow-up with no qualifying purchase. Purchase matching spans sessions.

Both labels share the same episode boundary. The first open cart starts an
episode. Additional carts for the same user and product belong to that episode
until its first subsequent purchase or the end of the 72-hour window. A single
purchase closes at most one episode. If an anchor cart shares a timestamp with
a purchase, its label is ambiguous at both horizons. When a cart and a purchase
share a timestamp that closes an earlier episode, the cart stays with that
earlier episode. Raw event timestamps have second precision.

The export uses complete 72-hour follow-up for both files so the comparison
uses exactly the same cohort. Training labels must mature strictly before the
test start on February 16 UTC, which leaves training anchors through February
12. Test anchors can run through February 26 UTC given observation through
February 29 at 23:59:59 UTC. Outcomes near each cutoff can still use events
after the last eligible anchor date. The UTC source boundaries are in
`config/target_config.json`.

`cart_episode_labels_audit.parquet` records both labels, follow-up status,
and matched purchase time for auditing. Matched purchase time is outcome
information and is excluded from both model exports. Aggregate checks are in
`reports/target_label_summary.csv` and `reports/target_followup_audit.csv`.


## Current EDA and feature-engineering workflow

After running data selection, run these notebooks in order with the project
kernel:

1. `notebooks/04_exploratory_data_analysis.ipynb` audits four event stages,
   writes cleaned events, rebuilds 12/24/48/72-hour episodes, and performs
   descriptive EDA on the 24-hour training cohort. The full raw duplicate
   audit scans UTC-day partitions logically and may take a few minutes.
2. `notebooks/05_feature_engineering.ipynb` regenerates the 24-hour feature
   handoff and checks cohort keys and feature missingness.

The notebooks call reusable functions in `src/sta_final/quality.py`,
`event_eda.py`, `episode_windows.py`, `features.py`, and `eda.py`. Reports are
written to `reports/`. The model handoff is
`data/processed/cart_episode_features_24h.parquet`, keyed by user, product,
and cart timestamp. Use `y` as the response and `split` for time-based evaluation.
Other fields include identifiers, the timestamp, alternative transforms and
missingness flags as well as candidate predictors. Keep identifiers and
split metadata outside the predictor matrix.

The primary episode now closes at the first qualifying purchase or after
24 hours.
The primary split is configured in `config/primary_target_config.json`.
January 1-20 UTC is the history period and January 21-February 14 is the
25-day candidate training period. Testing starts February 15. A training
anchor must have its 24-hour label deadline strictly before February 15,
so February 14 events serve as the training outcome buffer. Testing uses
fully observed anchors through February 28, with February 29 available for
outcomes. The original January 1-14 product sampling frame stays frozen. The earlier paired 24/72-hour files use a common 72-hour episode
boundary and remain available for reproducing earlier results. Sensitivity
results in `window_sensitivity.csv` compare anchors shared by all four
window-specific cohorts. Window-specific counts are in
`window_episode_counts.csv`.

Exact duplicates are counted as rows beyond the first identical nine-field
record. Activity counts retain these records, and the duplicate sensitivity
report checks the effect on purchase volume, session counts and the distinct
cart/purchase timeline used for matching. Zero prices are retained.
Categories for predictors use the frozen historical product mapping. Raw
optional fields are retained. For features, missing recorded prices may use
earlier same-user same-product prices or the January 1-20 category median;
a missing-price flag keeps the original state visible. Brands use a unique
historical value if available, or Unknown. Session ambiguity or absence is
retained as an indicator, and time-to-first-view stays null when no valid
prior session view exists. A known session with its first event at the cart
has a measured duration-so-far of zero.

Raw platform customer and session histories stop strictly before the cart.
Historical abandonment rates use completed episodes from sampled electronics;
they do not measure platform-wide abandonment. January 1 is the start of
observability. No inference about activity before that date is possible.
Rare-category counts, Wilson intervals and unadjusted association tests are
exploratory. No IQR trimming, winsorization, encoding fit, or model training
is performed at this stage.

For a smaller logistic-regression starting set, use
`data/processed/cart_episode_features_24h_reduced.parquet`. Notebook 05 derives
it by applying `src/sta_final/feature_reduction.py` and records the choices
in `reports/feature_reduction_decisions.csv`. The full table preserves the
alternative price and session terms and quality flags for sensitivity analysis.

## Extend history with 2019 events

Run `notebooks/06_extended_history.ipynb` after the standard feature notebook.
Place the October, November, and December gzip files under `raw data/` with
their original names. Staging checks the headers and compressed streams,
records failed files in `reports/historical_source_status.csv`, and uses
successfully staged months. After replacing a damaged file, set
`REFRESH_HISTORY = True` in Notebook 06 and rerun.

The 2019 history enriches the current 2020 cohort, without changing labels,
split dates or the sampled products. Historical rates continue to use the
sampled-electronics definition and require completed 24-hour episodes. The
scope ends on December 31, so 2019 cart episodes whose deadlines reach January
are excluded from the historical episode counts. The comparison reports ID
overlap and missingness on the same 2020 rows. The optional model handoff is
`data/processed/cart_episode_features_24h_reduced_extended_history.parquet`.
