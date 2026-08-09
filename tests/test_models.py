import sys
import types

import pytest

from speech_localizer.audio import AudioChunk
from speech_localizer.models.granite import GraniteSpeechBackend
from speech_localizer.models.translategemma import TranslateGemmaBackend


class FakeInputs(dict):
    def to(self, _device, **_kwargs):
        return self


class FakeInputIds:
    shape = (1, 2)


class FakeTokenizer:
    def apply_chat_template(self, chat, tokenize, add_generation_prompt):
        assert tokenize is False
        assert add_generation_prompt is True
        self.chat = chat
        return "<|audio|>transcribe prompt"

    def batch_decode(self, _generated, add_special_tokens, skip_special_tokens):
        assert add_special_tokens is False
        assert skip_special_tokens is True
        return ["decoded transcript"]


class FakeGraniteProcessor:
    tokenizer = FakeTokenizer()

    def __call__(self, prompt, *, audio, device, return_tensors):
        self.prompt = prompt
        self.audio = audio
        self.device = device
        self.return_tensors = return_tensors
        return FakeInputs(input_ids=FakeInputIds())


class FakeModel:
    device = "cuda"

    def generate(self, **_kwargs):
        return [[1, 2, 3]]


class FakeInferenceMode:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


class FakeTorch:
    @staticmethod
    def inference_mode():
        return FakeInferenceMode()


class FakeSoundFile:
    @staticmethod
    def read(_path, dtype):
        assert dtype == "float32"
        return [0.0, 0.1], 16000


def test_granite_41_passes_audio_to_processor(monkeypatch, tmp_path):
    processor = FakeGraniteProcessor()

    def loader(_model_id):
        return processor, FakeModel()

    monkeypatch.setitem(sys.modules, "soundfile", types.SimpleNamespace(read=FakeSoundFile.read))
    monkeypatch.setitem(sys.modules, "torch", FakeTorch())
    chunk = AudioChunk(0, tmp_path / "chunk.wav", 0.0, 60.0)
    backend = GraniteSpeechBackend("ibm-granite/granite-speech-4.1-2b", loader=loader)

    assert backend.transcribe(chunk) == "decoded transcript"
    assert processor.audio == [0.0, 0.1]
    assert processor.prompt.startswith("<|audio|>")
    backend.close()


class FakeTranslationInputs(dict):
    def to(self, _device):
        return self


class FakeTranslationProcessor:
    def __init__(self, decoded):
        self.decoded = decoded
        self.messages = None

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": True,
            "return_tensors": "pt",
        }
        self.messages = messages
        return FakeTranslationInputs(input_ids=FakeInputIds())

    def decode(self, generated, skip_special_tokens):
        assert generated == [2, 3]
        assert skip_special_tokens is True
        return self.decoded


class FakeTranslationModel:
    device = "cpu"

    def generate(self, **_kwargs):
        return [[0, 1, 2, 3]]


def test_translategemma_translates_and_releases_model(monkeypatch):
    processor = FakeTranslationProcessor("El senado se reunió.")

    def loader(_model_id):
        return processor, FakeTranslationModel()

    monkeypatch.setitem(sys.modules, "torch", FakeTorch())
    backend = TranslateGemmaBackend("google/translategemma-12b-it", loader=loader)

    assert backend.translate("The senate met.") == "El senado se reunió."
    assert processor.messages == backend.build_message("The senate met.", "en", "es")

    backend.close()


def test_translategemma_rejects_empty_generated_text(monkeypatch):
    def loader(_model_id):
        return FakeTranslationProcessor("  "), FakeTranslationModel()

    monkeypatch.setitem(sys.modules, "torch", FakeTorch())
    backend = TranslateGemmaBackend("translation", loader=loader)

    with pytest.raises(ValueError, match="returned empty text"):
        backend.translate("Hello")


def test_translategemma_builds_required_single_entry_message():
    def loader(_model_id):
        return object(), object()

    backend = TranslateGemmaBackend("google/translategemma-12b-it", loader=loader)

    message = backend.build_message("The senate met.", "en", "es")

    assert message == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "source_lang_code": "en",
                    "target_lang_code": "es",
                    "text": "The senate met.",
                }
            ],
        }
    ]
