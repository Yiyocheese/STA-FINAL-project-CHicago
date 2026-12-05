"""Load event data for the presentation notebook."""

from pathlib import Path

import pandas as pd


def read_event_sample(path: Path, rows: int = 5_000) -> pd.DataFrame:
    """Read the first rows of a gzip-compressed event CSV."""
    return pd.read_csv(path, nrows=rows)
