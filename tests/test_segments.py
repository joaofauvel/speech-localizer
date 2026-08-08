import pytest

from speech_localizer.segments import (
    Segment,
    TranslatedSegment,
    render_translation_text,
    validate_translations,
)


def test_validate_translations_rejects_missing_segment():
    source = [
        Segment(0, 0.0, 60.0, "one"),
        Segment(1, 60.0, 120.0, "two"),
    ]
    translated = [TranslatedSegment(0, 0.0, 60.0, "one", "uno")]
    with pytest.raises(ValueError, match="missing segment 1"):
        validate_translations(source, translated)


def test_validate_translations_rejects_duplicate_segment():
    source = [Segment(0, 0.0, 60.0, "one")]
    translated = [
        TranslatedSegment(0, 0.0, 60.0, "one", "uno"),
        TranslatedSegment(0, 0.0, 60.0, "one", "uno"),
    ]
    with pytest.raises(ValueError, match="duplicate segment 0"):
        validate_translations(source, translated)


def test_validate_translations_rejects_reordered_segment():
    source = [
        Segment(0, 0.0, 60.0, "one"),
        Segment(1, 60.0, 120.0, "two"),
    ]
    translated = [
        TranslatedSegment(1, 60.0, 120.0, "two", "dos"),
        TranslatedSegment(0, 0.0, 60.0, "one", "uno"),
    ]
    with pytest.raises(ValueError, match="reordered segment 1"):
        validate_translations(source, translated)


def test_validate_translations_rejects_empty_text():
    source = [Segment(0, 0.0, 60.0, "one")]
    translated = [TranslatedSegment(0, 0.0, 60.0, "one", " ")]
    with pytest.raises(ValueError, match="empty translation for segment 0"):
        validate_translations(source, translated)


def test_render_translation_text_preserves_order():
    translated = [
        TranslatedSegment(0, 0.0, 60.0, "one", "uno"),
        TranslatedSegment(1, 60.0, 120.0, "two", "dos"),
    ]
    assert render_translation_text(translated) == "uno\n\ndos\n"
