"""
Unit Tests for Aspect Extraction and Lexicon Matching
"""

from src.aspects import extract_aspect_mentions, extract_aspect_spans, ASPECT_LEXICON


def test_aspect_lexicon_coverage():
    """Verify all 12 target aspects are defined with non-empty variant lists."""
    expected_aspects = {
        "battery", "charging", "cable", "screen", "case", "price",
        "quality", "fit", "color", "sound", "shipping", "magnet"
    }
    assert set(ASPECT_LEXICON.keys()) == expected_aspects
    for aspect, variants in ASPECT_LEXICON.items():
        assert len(variants) > 0, f"Aspect '{aspect}' has empty variants"


def test_single_aspect_extraction():
    """Test extracting a single aspect mention."""
    text = "The battery life on this power bank is incredible."
    mentions = extract_aspect_mentions(text)
    assert "battery" in mentions
    assert len(mentions) == 1


def test_multi_aspect_extraction():
    """Test extracting multiple distinct aspects from a single sentence."""
    text = "The phone case has a snug fit, beautiful color, but the price was too high."
    mentions = extract_aspect_mentions(text)
    assert "case" in mentions
    assert "fit" in mentions
    assert "color" in mentions
    assert "price" in mentions
    assert len(mentions) == 4


def test_word_boundary_matching():
    """Ensure substrings do not falsely match (e.g. 'cover' in 'discovered', 'fit' in 'benefit')."""
    text = "I recently discovered a new benefit of this product."
    mentions = extract_aspect_mentions(text)
    assert "case" not in mentions  # 'discovered' should not trigger 'cover'
    assert "fit" not in mentions   # 'benefit' should not trigger 'fit'


def test_aspect_span_pairs():
    """Test (sentence, aspect) span pair construction for ABSA."""
    review = "The magnetic mount is super strong. However, delivery arrived three days late."
    spans = extract_aspect_spans(review)
    
    aspects_found = [s["aspect"] for s in spans]
    assert "magnet" in aspects_found
    assert "shipping" in aspects_found
    assert len(spans) >= 2


def test_empty_and_null_input():
    """Test robustness against empty or non-string inputs."""
    assert extract_aspect_mentions("") == []
    assert extract_aspect_mentions(None) == []
    assert extract_aspect_spans("") == []
    assert extract_aspect_spans(None) == []
