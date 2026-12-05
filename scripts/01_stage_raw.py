import json
from pathlib import Path

from sta_final.staging import stage_raw

root = Path(__file__).resolve().parents[1]
config = json.loads((root / "config/data_selection_config.json").read_text())
stage_raw(root, config, root / "data/intermediate")
