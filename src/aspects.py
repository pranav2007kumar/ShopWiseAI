"""
ShopWiseAI - Aspect Lexicon and Span Extraction Module
Defines the 12 target product aspects for phone accessories and provides
regex-based term matching and sentence-aspect pair extraction.
"""

import re
from typing import Dict, List, Optional, Tuple

# 12 Target Product Aspects and their domain synonyms/variants
ASPECT_LEXICON: Dict[str, List[str]] = {
    "battery": [
        "battery", "batteries", "battery life", "battery capacity", "battery health",
        "drain", "draining", "power bank", "holds charge", "standby"
    ],
    "charging": [
        "charge", "charging", "charger", "chargers", "charges", "charged",
        "fast charging", "quick charge", "wireless charging", "magsafe charging"
    ],
    "cable": [
        "cable", "cables", "cord", "cords", "wire", "wires", "lightning cable",
        "usb-c", "type-c", "connector", "plug"
    ],
    "screen": [
        "screen", "display", "screen protector", "glass", "oled", "lcd",
        "touchscreen", "tempered glass", "glare", "touch response"
    ],
    "case": [
        "case", "cases", "cover", "covers", "casing", "bumper", "holster",
        "sleeve", "skin", "shell", "protective case"
    ],
    "price": [
        "price", "cost", "expensive", "cheap", "value", "worth", "deal",
        "affordable", "overpriced", "bargain", "money", "pricing"
    ],
    "quality": [
        "quality", "build quality", "material", "materials", "durability",
        "durable", "sturdy", "flimsy", "premium", "craftsmanship", "rugged"
    ],
    "fit": [
        "fit", "fits", "fitting", "fitted", "snug", "loose", "cutout",
        "cutouts", "alignment", "precise", "tight", "dimensions"
    ],
    "color": [
        "color", "colors", "colour", "colours", "shade", "hue", "look",
        "appearance", "finish", "matte", "glossy", "stylish"
    ],
    "sound": [
        "sound", "audio", "speaker", "speakers", "volume", "microphone",
        "mic", "bass", "clarity", "noise", "loudness", "earpiece"
    ],
    "shipping": [
        "shipping", "delivery", "arrived", "package", "packaging", "shipped",
        "dispatch", "courier", "box", "deliver", "arrival"
    ],
    "magnet": [
        "magnet", "magnets", "magnetic", "magnetism", "magsafe", "magnetic hold",
        "magnetic strength", "suction"
    ]
}

# Precompile regex patterns with word boundaries
ASPECT_PATTERNS: Dict[str, re.Pattern] = {
    aspect: re.compile(
        r"\b(" + "|".join(map(re.escape, sorted(variants, key=len, reverse=True))) + r")\b",
        re.IGNORECASE
    )
    for aspect, variants in ASPECT_LEXICON.items()
}

# Regex for sentence splitting that preserves context
SENTENCE_SPLIT_REGEX = re.compile(r"(?<=[.!?])\s+|\n+")


def extract_aspect_mentions(text: str) -> List[str]:
    """
    Identifies which of the 12 aspects are mentioned in a piece of text.
    
    Args:
        text: Raw review string.
        
    Returns:
        List of unique aspect names mentioned in the text.
    """
    if not text or not isinstance(text, str):
        return []
    
    mentioned_aspects = []
    for aspect, pattern in ASPECT_PATTERNS.items():
        if pattern.search(text):
            mentioned_aspects.append(aspect)
    return sorted(mentioned_aspects)


def extract_aspect_spans(text: str) -> List[Dict[str, str]]:
    """
    Splits review into sentences and builds (sentence, aspect) pairs.
    This replicates the exact input format expected by DistilBERT-ABSA:
    '[CLS] sentence [SEP] aspect [SEP]'.
    
    Args:
        text: Full review text.
        
    Returns:
        List of dicts containing {"sentence": str, "aspect": str, "span_term": str}
    """
    if not text or not isinstance(text, str):
        return []
    
    sentences = [s.strip() for s in SENTENCE_SPLIT_REGEX.split(text) if len(s.strip()) > 3]
    if not sentences:
        sentences = [text.strip()]
        
    pairs = []
    for sent in sentences:
        for aspect, pattern in ASPECT_PATTERNS.items():
            match = pattern.search(sent)
            if match:
                pairs.append({
                    "sentence": sent,
                    "aspect": aspect,
                    "matched_term": match.group(0)
                })
    return pairs
