"""
ShopWiseAI Core NLP Source Package
"""
from src.aspects import extract_aspect_mentions, extract_aspect_spans, ASPECT_LEXICON
from src.verdict import compute_verdict

__all__ = ["extract_aspect_mentions", "extract_aspect_spans", "ASPECT_LEXICON", "compute_verdict"]
