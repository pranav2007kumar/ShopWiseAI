"""Audit the original and corrected ABSA splits without training a model."""
import json
import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import split_absa_by_sentence


def sentences(frame):
    return set(frame.text.str.replace(r"\s+", " ", regex=True).str.strip().str.casefold())


if __name__ == "__main__":
    raw = pd.read_csv(ROOT / "data/processed/absa_train.csv")
    data = raw[raw.label.isin(["negative", "neutral", "positive"])].copy()
    old_train, old_val = train_test_split(data, test_size=.15, stratify=data.label,
                                         random_state=42)
    train, val, test = split_absa_by_sentence(data)
    partitions = {"train": train, "validation": val, "test": test}
    result = {"raw_rows": len(raw), "excluded_label_counts":
              raw.loc[~raw.index.isin(data.index), "label"].value_counts().to_dict(),
              "three_class_rows": len(data), "sentence_groups": len(sentences(data)),
              "original_85_15_row_split_reconstruction": {
                  "seed": 42, "train_rows": len(old_train), "validation_rows": len(old_val),
                  "shared_sentence_groups": len(sentences(old_train) & sentences(old_val)),
                  "validation_rows_with_sentence_in_train":
                  int(old_val.text.str.replace(r"\s+", " ", regex=True).str.strip()
                      .str.casefold().isin(sentences(old_train)).sum())},
              "corrected_sentence_grouped_split": {
                  name: {"rows": len(part), "sentence_groups": len(sentences(part)),
                         "class_counts": part.label.value_counts().to_dict()}
                  for name, part in partitions.items()},
              "corrected_shared_sentence_groups": {
                  f"{a}_{b}": len(sentences(partitions[a]) & sentences(partitions[b]))
                  for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))},
              "note": "Split audit only. Corrected model training and test scoring remain pending."}
    path = ROOT / "reports/absa_split_audit.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
