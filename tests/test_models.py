import sys
import types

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

    def __call__(self, prompt, audio, device, sampling_rate, return_tensors):
        self.prompt = prompt
        self.audio = audio
        self.device = device
        self.sampling_rate = sampling_rate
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
    assert processor.sampling_rate == 16000
    assert processor.prompt.startswith("<|audio|>")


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
