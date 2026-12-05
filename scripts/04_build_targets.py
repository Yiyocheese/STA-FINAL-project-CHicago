"""Generate 24- and 72-hour abandonment labels from sampled events."""

import json
from pathlib import Path

from sta_final.targets import build_targets


def main():
    root = Path(__file__).resolve().parents[1]
    processed = root / "data/processed"
    config = json.loads((root / "config/target_config.json").read_text(encoding="utf-8"))
    build_targets(processed / "electronics_sampled_events.parquet", processed, root / "reports", config)
    print((root / "reports/target_label_summary.csv").read_text())


if __name__ == "__main__":
    main()
