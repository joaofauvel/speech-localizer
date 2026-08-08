"""Granite Speech 4.1 ASR adapter."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from speech_localizer.audio import AudioChunk
    from speech_localizer.models import ModelLoader


def _default_loader(model_id: str) -> tuple[object, object]:
    torch: Any = importlib.import_module("torch")
    transformers: Any = importlib.import_module("transformers")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = transformers.AutoProcessor.from_pretrained(model_id)
    model = transformers.AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        device_map=device,
        torch_dtype=torch.bfloat16,
    )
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
    """Transcribe normalized WAV chunks with Granite Speech 4.1."""

    def __init__(self, model_id: str, loader: ModelLoader | None = None) -> None:
        """Load the processor and model through the supplied or default loader."""
        self._processor, self._model = (loader or _default_loader)(model_id)

    def transcribe(self, chunk: AudioChunk) -> str:
        """Transcribe one 16 kHz mono WAV chunk with punctuation."""
        soundfile: Any = importlib.import_module("soundfile")
        processor: Any = self._processor
        model: Any = self._model
        samples, sample_rate = soundfile.read(str(chunk.path), dtype="float32")
        tokenizer = processor.tokenizer
        user_prompt = "<|audio|>transcribe the speech with proper punctuation and capitalization."
        chat = [{"role": "user", "content": user_prompt}]
        prompt = tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True,
        )
        device = model.device
        model_inputs = processor(
            prompt,
            samples,
            device=device,
            sampling_rate=sample_rate,
            return_tensors="pt",
        ).to(device)
        input_length = model_inputs["input_ids"].shape[-1]
        torch: Any = importlib.import_module("torch")
        with torch.inference_mode():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=512,
                do_sample=False,
                num_beams=1,
            )
        new_tokens = generated_ids[0][input_length:]
        decoded = tokenizer.batch_decode(
            [new_tokens],
            add_special_tokens=False,
            skip_special_tokens=True,
        )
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
