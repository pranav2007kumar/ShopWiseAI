"""
ShopWiseAI - Shopper Verdict Layer Module
Converts a 12-aspect sentiment distribution into an explainable shopper decision:
'Recommended' / 'Mixed' / 'Avoid', identifying top positive drivers and critical detractors.
"""

from typing import Any, Dict, List, Optional, Union
import pandas as pd
import numpy as np


def compute_verdict(aspect_data: Union[pd.DataFrame, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """
    Computes a single explainable shopper decision verdict from an aspect sentiment table.
    
    Args:
        aspect_data: DataFrame or list of dicts with columns/keys:
                     - aspect / span: aspect name (e.g. 'battery', 'fit')
                     - positive: count or percentage of positive mentions (0-1 or 0-100)
                     - negative: count or percentage of negative mentions (0-1 or 0-100)
                     - neutral: count or percentage of neutral mentions (optional)
                     - mentions: total mention count for this aspect
                     
    Returns:
        Dict with:
          - verdict: 'Recommended' | 'Mixed' | 'Avoid'
          - verdict_score: float (-1.0 to 1.0)
          - confidence: 'High' | 'Medium' | 'Low' based on mention volume
          - summary_text: Human-readable explanation of why this verdict was reached
          - top_positive_drivers: List of top positive aspect names with stats
          - top_negative_drivers: List of top negative aspect names with stats
          - aspect_breakdown: Formatted per-aspect metrics dictionary
    """
    if isinstance(aspect_data, list):
        df = pd.DataFrame(aspect_data)
    elif isinstance(aspect_data, pd.DataFrame):
        df = aspect_data.copy()
    else:
        raise ValueError("aspect_data must be a pandas DataFrame or list of dicts.")

    if df.empty:
        return {
            "verdict": "Mixed",
            "verdict_score": 0.0,
            "confidence": "Low",
            "summary_text": "Insufficient aspect mentions to compute a confident decision.",
            "top_positive_drivers": [],
            "top_negative_drivers": [],
            "aspect_breakdown": []
        }

    # Standardize column names
    col_map = {"span": "aspect", "name": "aspect", "count": "mentions", "total": "mentions"}
    df = df.rename(columns=col_map)
    
    if "aspect" not in df.columns:
        if df.index.name in ["aspect", "span"] or (isinstance(df.index[0], str) and len(df.index) > 0):
            df = df.reset_index().rename(columns={"index": "aspect"})

    # Ensure required numeric columns
    for col in ["positive", "negative", "neutral"]:
        if col not in df.columns:
            df[col] = 0.0
            
    if "mentions" not in df.columns:
        df["mentions"] = df["positive"] + df["negative"] + df["neutral"]
        if (df["mentions"] == 0).all():
            df["mentions"] = 1.0

    # Work out which scale the numbers are on by looking at each row's total:
    #   every row sums to ~100 -> percentages, every row sums to ~1 -> shares,
    #   anything else -> raw mention COUNTS (divide by the row total).
    # (Checking only "is any value > 1" would wrongly read counts such as
    #  14 positive / 3 negative as 14% / 3%.)
    row_totals = df["positive"] + df["negative"] + df["neutral"]
    if np.allclose(row_totals, 100.0, atol=1.0):
        pos_ratio = df["positive"] / 100.0
        neg_ratio = df["negative"] / 100.0
        neu_ratio = df["neutral"] / 100.0
    elif np.allclose(row_totals, 1.0, atol=0.01):
        pos_ratio = df["positive"]
        neg_ratio = df["negative"]
        neu_ratio = df["neutral"]
    else:
        safe_totals = row_totals.replace(0, 1)
        pos_ratio = df["positive"] / safe_totals
        neg_ratio = df["negative"] / safe_totals
        neu_ratio = df["neutral"] / safe_totals

    df["pos_share"] = pos_ratio.clip(0.0, 1.0)
    df["neg_share"] = neg_ratio.clip(0.0, 1.0)
    df["neu_share"] = neu_ratio.clip(0.0, 1.0)
    
    # Net polarity score per aspect: ranges from -1.0 to +1.0
    df["aspect_net_score"] = df["pos_share"] - df["neg_share"]

    # Overall product score is weighted by aspect mention frequency
    total_mentions = df["mentions"].sum()
    if total_mentions > 0:
        weights = df["mentions"] / total_mentions
        overall_score = float((df["aspect_net_score"] * weights).sum())
    else:
        overall_score = float(df["aspect_net_score"].mean()) if not df.empty else 0.0

    overall_score = float(np.clip(overall_score, -1.0, 1.0))

    # Map score to Decision Band
    if overall_score >= 0.25:
        verdict = "Recommended"
        verdict_color = "green"
    elif overall_score < -0.10:
        verdict = "Avoid"
        verdict_color = "red"
    else:
        verdict = "Mixed"
        verdict_color = "orange"

    # Confidence rating based on total review evidence
    if total_mentions >= 30:
        confidence = "High"
    elif total_mentions >= 10:
        confidence = "Medium"
    else:
        confidence = "Low"

    # Extract Top Positive and Negative Driver Aspects
    positive_candidates = df[df["aspect_net_score"] > 0.1].sort_values(
        by=["aspect_net_score", "mentions"], ascending=[False, False]
    )
    negative_candidates = df[df["aspect_net_score"] < -0.05].sort_values(
        by=["aspect_net_score", "mentions"], ascending=[True, False]
    )

    top_positive_drivers = []
    for _, row in positive_candidates.head(2).iterrows():
        top_positive_drivers.append({
            "aspect": str(row["aspect"]).title(),
            "positive_share": round(float(row["pos_share"]) * 100, 1),
            "negative_share": round(float(row["neg_share"]) * 100, 1),
            "mentions": int(row["mentions"]),
            "net_score": round(float(row["aspect_net_score"]), 2)
        })

    top_negative_drivers = []
    for _, row in negative_candidates.head(2).iterrows():
        top_negative_drivers.append({
            "aspect": str(row["aspect"]).title(),
            "positive_share": round(float(row["pos_share"]) * 100, 1),
            "negative_share": round(float(row["neg_share"]) * 100, 1),
            "mentions": int(row["mentions"]),
            "net_score": round(float(row["aspect_net_score"]), 2)
        })

    # Generate Human-Readable Explanation
    pos_desc = ", ".join([f"{d['aspect']} (+{d['positive_share']}%)" for d in top_positive_drivers])
    neg_desc = ", ".join([f"{d['aspect']} (-{d['negative_share']}%)" for d in top_negative_drivers])

    if verdict == "Recommended":
        if neg_desc:
            summary_text = f"Strong recommendation driven by high customer praise for {pos_desc}, with minor caveats on {neg_desc}."
        elif pos_desc:
            summary_text = f"Solid recommendation with widespread praise across key aspects including {pos_desc}."
        else:
            summary_text = "Consistently positive sentiment across all evaluated aspects."
    elif verdict == "Avoid":
        if neg_desc:
            summary_text = f"Not recommended due to severe customer dissatisfaction primarily targeting {neg_desc}."
        else:
            summary_text = "Net negative sentiment across critical product dimensions."
    else:
        if pos_desc and neg_desc:
            summary_text = f"Mixed reviews: strong positive satisfaction for {pos_desc}, but noticeable customer complaints regarding {neg_desc}."
        else:
            summary_text = "Even balance of positive and negative feedback across product features. Review specific aspects of interest before purchasing."

    # Build formatted breakdown list
    aspect_breakdown = []
    for _, row in df.sort_values(by="mentions", ascending=False).iterrows():
        aspect_breakdown.append({
            "aspect": str(row["aspect"]).title(),
            "positive_pct": round(float(row["pos_share"]) * 100, 1),
            "neutral_pct": round(float(row["neu_share"]) * 100, 1),
            "negative_pct": round(float(row["neg_share"]) * 100, 1),
            "mentions": int(row["mentions"]),
            "net_score": round(float(row["aspect_net_score"]), 2)
        })

    return {
        "verdict": verdict,
        "verdict_score": round(overall_score, 3),
        "verdict_color": verdict_color,
        "confidence": confidence,
        "total_mentions": int(total_mentions),
        "summary_text": summary_text,
        "top_positive_drivers": top_positive_drivers,
        "top_negative_drivers": top_negative_drivers,
        "aspect_breakdown": aspect_breakdown
    }
