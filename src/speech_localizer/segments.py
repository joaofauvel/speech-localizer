"""Audio segment data structures and translation validation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True, slots=True)
class Segment:
    """A source transcript segment produced from one audio chunk."""

    id: int
    start_seconds: float
    end_seconds: float
    text: str


@dataclass(frozen=True, slots=True)
class TranslatedSegment:
    """A source segment paired with its translated text."""

    id: int
    start_seconds: float
    end_seconds: float
    source_text: str
    target_text: str


def validate_translations(
    source: Sequence[Segment], translated: Sequence[TranslatedSegment]
) -> None:
    """Ensure translated segments match the source IDs and order exactly."""
    source_ids = [segment.id for segment in source]
    translated_ids = [segment.id for segment in translated]
    duplicates = [segment_id for segment_id, count in Counter(translated_ids).items() if count > 1]
    if duplicates:
        raise ValueError(f"duplicate segment {duplicates[0]}")

    missing = [segment_id for segment_id in source_ids if segment_id not in translated_ids]
    if missing:
        raise ValueError(f"missing segment {missing[0]}")

    for expected_id, actual_id in zip(source_ids, translated_ids, strict=True):
        if expected_id != actual_id:
            raise ValueError(f"reordered segment {actual_id}")

    for segment in translated:
        if not segment.target_text.strip():
            raise ValueError(f"empty translation for segment {segment.id}")


def render_translation_text(segments: Sequence[TranslatedSegment]) -> str:
    """Render ordered translated segments as text suitable for local synthesis."""
    texts = [segment.target_text.strip() for segment in segments if segment.target_text.strip()]
    return "\n\n".join(texts) + "\n" if texts else ""
