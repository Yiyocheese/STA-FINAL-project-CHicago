"""Generate selection reports and the sampled events dataset."""

import argparse
import json
import os
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "config/data_selection_config.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-inspection", action="store_true", help="Reuse completed raw CSV reports.")
    args = parser.parse_args()
    os.environ.setdefault("POLARS_MAX_THREADS", str(config["threads"]))
    from sta_final.selection import run
    run(root, config, refresh_inspection=not args.reuse_inspection)


if __name__ == "__main__":
    main()
