"""
Unit Tests for Shopper Verdict Layer and Explainability Engine
"""

import pandas as pd
from src.verdict import compute_verdict


def test_recommended_verdict():
    """Test clearly positive aspect distribution outputs 'Recommended'."""
    data = [
        {"aspect": "case", "positive": 85, "neutral": 10, "negative": 5, "mentions": 100},
        {"aspect": "fit", "positive": 90, "neutral": 5, "negative": 5, "mentions": 80},
        {"aspect": "quality", "positive": 75, "neutral": 15, "negative": 10, "mentions": 50},
    ]
    res = compute_verdict(data)
    assert res["verdict"] == "Recommended"
    assert res["verdict_score"] > 0.5
    assert len(res["top_positive_drivers"]) > 0
    assert res["confidence"] == "High"


def test_avoid_verdict():
    """Test clearly negative aspect distribution outputs 'Avoid'."""
    data = [
        {"aspect": "battery", "positive": 10, "neutral": 10, "negative": 80, "mentions": 90},
        {"aspect": "charging", "positive": 15, "neutral": 15, "negative": 70, "mentions": 60},
        {"aspect": "cable", "positive": 20, "neutral": 10, "negative": 70, "mentions": 40},
    ]
    res = compute_verdict(data)
    assert res["verdict"] == "Avoid"
    assert res["verdict_score"] < -0.1
    assert len(res["top_negative_drivers"]) > 0


def test_mixed_verdict():
    """Test conflicting positive and negative aspects output 'Mixed'."""
    data = [
        {"aspect": "screen", "positive": 80, "neutral": 10, "negative": 10, "mentions": 50},
        {"aspect": "battery", "positive": 15, "neutral": 15, "negative": 70, "mentions": 50},
    ]
    res = compute_verdict(data)
    assert res["verdict"] == "Mixed"
    assert -0.1 <= res["verdict_score"] < 0.25
    assert len(res["top_positive_drivers"]) >= 1
    assert len(res["top_negative_drivers"]) >= 1


def test_driver_extraction_ranking():
    """Verify top positive and negative drivers are ranked correctly."""
    data = [
        {"aspect": "fit", "positive": 95, "neutral": 3, "negative": 2, "mentions": 100},
        {"aspect": "color", "positive": 80, "neutral": 15, "negative": 5, "mentions": 30},
        {"aspect": "shipping", "positive": 10, "neutral": 10, "negative": 80, "mentions": 40},
    ]
    res = compute_verdict(data)
    assert res["top_positive_drivers"][0]["aspect"] == "Fit"
    assert res["top_negative_drivers"][0]["aspect"] == "Shipping"


def test_empty_verdict():
    """Verify empty input handling."""
    res = compute_verdict(pd.DataFrame())
    assert res["verdict"] == "Mixed"
    assert res["verdict_score"] == 0.0
    assert res["confidence"] == "Low"


def test_raw_counts_are_normalised():
    """Raw mention COUNTS must be turned into shares, not misread as percentages.

    14 positive / 3 negative / 3 neutral mentions = 70% positive, 15% negative.
    (A bug used to read these as 14% / 3% because some value was > 1.)
    """
    data = [
        {"aspect": "case", "positive": 14, "neutral": 3, "negative": 3},
        {"aspect": "fit", "positive": 8, "neutral": 1, "negative": 1},
    ]
    res = compute_verdict(data)
    assert res["verdict"] == "Recommended"
    assert abs(res["verdict_score"] - 0.6) < 1e-6   # (14-3 + 8-1) / 30 = 0.6
