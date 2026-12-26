"""Validate the saved review partitions before training."""
import pandas as pd


def validate_review_splits(splits):
    required = {"parent_asin", "bert_text", "classical_text", "rating"}
    products = {}
    summary = {}
    for name in ("train", "val", "test"):
        frame = splits[name]
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name}: missing columns {sorted(missing)}")
        if frame.empty:
            raise ValueError(f"{name}: empty split")
        ids = frame["parent_asin"]
        if ids.isna().any() or ids.astype(str).str.strip().eq("").any():
            raise ValueError(f"{name}: missing product IDs")
        ratings = pd.to_numeric(frame["rating"], errors="coerce")
        if not ratings.isin([1, 2, 3, 4, 5]).all():
            raise ValueError(f"{name}: ratings must be integers from 1 to 5")
        labels = ratings.map({1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"})
        if labels.nunique() != 3:
            raise ValueError(f"{name}: all three sentiment classes must be represented")
        products[name] = set(ids.astype(str).str.strip())
        summary[name] = {"reviews": len(frame), "products": len(products[name]),
                         "sentiment_counts": labels.value_counts().to_dict(),
                         "empty_bert_text": int(frame["bert_text"].fillna("").astype(str).str.strip().eq("").sum())}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = products[first] & products[second]
        if overlap:
            raise ValueError(f"Product leakage between {first} and {second}: {len(overlap)} products")
    return summary
