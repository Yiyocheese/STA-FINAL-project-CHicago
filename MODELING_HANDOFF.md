# 建模交接说明 / Modeling handoff

## 中文

使用 [历史增强版特征表](data/processed/cart_episode_features_24h_reduced_extended_history.parquet) 建立电子商品 **24 小时弃购预测**的 Logistic Regression 基线。每行是一次用户–商品加购 episode。预测时点为 `cart_time_utc`。同一用户在加购后 24 小时内购买同一商品记为 `y = 0`，允许跨会话匹配。完整观察 24 小时仍无购买记录记为 `y = 1`。

- **样本切分**。沿用 `split`，训练 **24,652** 条，测试 **10,083** 条。弃购率分别为 **62.27%** 和 **50.81%**。`user_id`、`product_id` 和 `cart_time_utc` 用于索引和核查，`split` 用于切分。
- **历史数据**。2019 年 11 月和 12 月的记录已经用于生成特征。30 天行为计数只使用回看窗口内的事件，累计历史特征可使用更早记录。历史增强前后的 2020 年样本、标签与切分一致。10 月压缩包校验失败，未纳入。
- **首版特征**。从 `log_price`、`subcategory`、`platform_views_30d`、`platform_cart_events_30d`、`platform_purchases_30d`、`platform_active_days_30d` 和 `platform_recency_hours` 开始。客户历史弃购率和平均购买价格留作对照实验，保留这些字段缺失的样本。
- **验证方式**。在训练期内部按时间验证，并确保各训练折的 24 小时标签窗口在验证期开始前结束。填补和类别编码只在训练折拟合，编码需能处理未见品牌。锁定模型后再评估测试集，同时报告区分能力和概率校准。

复现请见 [历史增强 Notebook](notebooks/06_extended_history.ipynb) 和 [README](README.md)。[缺失率对照](reports/extended_history_feature_coverage.csv) 记录了历史增强前后的变化。

## English

Use the [extended-history feature dataset](data/processed/cart_episode_features_24h_reduced_extended_history.parquet) for the **24-hour electronics cart abandonment** logistic regression baseline. Each row represents one user–product cart episode. The prediction time is `cart_time_utc`. A purchase of the same product by the same user within 24 hours gives `y = 0`, including purchases in a different session. No recorded purchase during a complete 24-hour follow-up gives `y = 1`.

- **Temporal split.** Use the existing `split`. There are **24,652** training episodes and **10,083** test episodes, with abandonment rates of **62.27%** and **50.81%**, respectively. Use `user_id`, `product_id`, and `cart_time_utc` for indexing and auditing, and `split` for partitioning.
- **Historical coverage.** Features already incorporate **November and December 2019**. The 30-day counts use events within their lookback window, and cumulative history features can use earlier records. The original and enriched exports share the same 2020 cohort, labels, and split. The October archive was excluded after failing its integrity check.
- **Baseline predictors.** Start with `log_price`, `subcategory`, `platform_views_30d`, `platform_cart_events_30d`, `platform_purchases_30d`, `platform_active_days_30d`, and `platform_recency_hours`. Reserve customer historical abandonment rate and average purchase price for feature comparisons. Retain episodes with missing values.
- **Evaluation.** Validate chronologically within the training period and ensure that each training fold's 24-hour label windows end before its validation period starts. Fit imputation and encoding within each training fold, with a rule for unseen brands. Evaluate on the held-out test split after locking the model and report both discrimination and calibration.

Use the [extended-history notebook](notebooks/06_extended_history.ipynb) and [README](README.md) for reproduction. The [coverage comparison](reports/extended_history_feature_coverage.csv) shows the change in feature missingness.
