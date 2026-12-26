"""Sentence-grouped ABSA partitions with independent model-selection and test sets."""
from sklearn.model_selection import GroupShuffleSplit


def split_absa_by_sentence(frame, seed=42):
    data = frame.copy().reset_index(drop=True)
    if data[["text", "span", "label"]].isna().any().any():
        raise ValueError("ABSA text, span and label must not be missing.")
    groups = data["text"].str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()
    if groups.nunique() < 10:
        raise ValueError("At least 10 distinct sentences are needed for a grouped split.")
    train_idx, held_idx = next(GroupShuffleSplit(n_splits=1, test_size=.30, random_state=seed).split(data, groups=groups))
    held = data.iloc[held_idx]
    held_groups = groups.iloc[held_idx]
    val_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=.50, random_state=seed).split(held, groups=held_groups))
    parts = [data.iloc[train_idx].copy(), held.iloc[val_idx].copy(), held.iloc[test_idx].copy()]
    expected = set(data["label"])
    for name, part in zip(("train", "validation", "test"), parts):
        if set(part["label"]) != expected:
            raise ValueError(f"{name} lacks a class. Review the dataset before training.")
    sentence_sets = [set(groups.loc[part.index]) for part in parts]
    assert not (sentence_sets[0] & sentence_sets[1] or sentence_sets[0] & sentence_sets[2] or sentence_sets[1] & sentence_sets[2])
    return tuple(part.reset_index(drop=True) for part in parts)
