"""Validate original CSVs and print their real counts; no model training."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from src.data_validation import validate_review_splits

if __name__ == "__main__":
    try:
        splits = {name: pd.read_csv(ROOT / "data/processed" / f"reviews_{name}.csv",
                                   usecols=["parent_asin", "bert_text", "classical_text", "rating"])
                  for name in ("train", "val", "test")}
        summary = validate_review_splits(splits)
        expected = {"train": 480_000, "val": 60_000, "test": 60_000}
        for name, count in expected.items():
            if summary[name]["reviews"] != count:
                raise ValueError(f"{name}: expected {count:,} original rows, "
                                 f"found {summary[name]['reviews']:,}")
        report = ROOT / "reports/review_split_validation.json"
        report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    except (OSError, ValueError) as exc:
        print(f"Dataset not ready: {exc}", file=sys.stderr)
        raise SystemExit(1)
