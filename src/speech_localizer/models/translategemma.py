"""TranslateGemma translation adapter."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import ModelLoader


def _default_loader(model_id: str) -> tuple[object, object]:
    transformers: Any = importlib.import_module("transformers")
    processor = transformers.AutoProcessor.from_pretrained(model_id)
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        model_id,
        device_map="auto",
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


class TranslateGemmaBackend:
    """Translate English text into Spanish with TranslateGemma."""

    def __init__(self, model_id: str, loader: ModelLoader | None = None) -> None:
        """Load the processor and model through the supplied or default loader."""
        self._processor, self._model = (loader or _default_loader)(model_id)

    def build_message(
        self,
        text: str,
        source_lang_code: str,
        target_lang_code: str,
    ) -> list[dict[str, object]]:
        """Build TranslateGemma's single-entry user message."""
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "source_lang_code": source_lang_code,
                        "target_lang_code": target_lang_code,
                        "text": text,
                    }
                ],
            }
        ]

    def translate(
        self,
        text: str,
        source_lang_code: str = "en",
        target_lang_code: str = "es",
    ) -> str:
        """Translate one source segment and return only generated text."""
        if not text.strip():
            message = "translation input must not be empty"
            raise ValueError(message)
        processor: Any = self._processor
        model: Any = self._model
        messages = self.build_message(text, source_lang_code, target_lang_code)
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(model.device)
        input_length = inputs["input_ids"].shape[1]
        torch: Any = importlib.import_module("torch")
        with torch.inference_mode():
            generation = model.generate(**inputs, do_sample=False, max_new_tokens=512)
        decoded = processor.decode(generation[0][input_length:], skip_special_tokens=True)
        result = str(decoded).strip()
        if not result:
            message = "translation model returned empty text"
            raise ValueError(message)
        return result

    def close(self) -> None:
        """Release model references and available CUDA cache."""
        self._processor = None
        self._model = None
        _release_cuda_memory()
