"""Granite Speech ASR adapter."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from speech_localizer.audio import AudioChunk
    from speech_localizer.models import ModelLoader


def _default_loader(model_id: str) -> tuple[object, object]:
    torch: Any = importlib.import_module("torch")
    transformers: Any = importlib.import_module("transformers")
    processor = transformers.GraniteSpeechProcessor.from_pretrained(model_id)
    model = transformers.GraniteSpeechForConditionalGeneration.from_pretrained(
        model_id,
        device_map="auto",
    )
    del torch
    return processor, model


def _release_cuda_memory() -> None:
    try:
        torch: Any = importlib.import_module("torch")
    except ModuleNotFoundError:
        return
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and cuda.is_available():
        cuda.empty_cache()


class GraniteSpeechBackend:
    """Transcribe normalized WAV chunks with Granite Speech."""

    def __init__(self, model_id: str, loader: ModelLoader | None = None) -> None:
        """Load the processor and model through the supplied or default loader."""
        self._processor, self._model = (loader or _default_loader)(model_id)

    def transcribe(self, chunk: AudioChunk) -> str:
        """Transcribe one 16 kHz mono WAV chunk."""
        soundfile: Any = importlib.import_module("soundfile")
        processor: Any = self._processor
        model: Any = self._model
        samples, sample_rate = soundfile.read(str(Path(chunk.path)), dtype="float32")
        inputs = processor(audio=samples, sampling_rate=sample_rate, return_tensors="pt")
        inputs = inputs.to(model.device)
        torch: Any = importlib.import_module("torch")
        with torch.inference_mode():
            generated_ids = model.generate(**inputs, max_new_tokens=512)
        decoded = processor.batch_decode(generated_ids, skip_special_tokens=True)
        if not decoded:
            raise ValueError(f"Granite returned no transcription for chunk {chunk.index}")
        text = str(decoded[0]).strip()
        if not text:
            raise ValueError(f"Granite returned empty transcription for chunk {chunk.index}")
        return text

    def close(self) -> None:
        """Release model references and available CUDA cache."""
        self._processor = None
        self._model = None
        _release_cuda_memory()
