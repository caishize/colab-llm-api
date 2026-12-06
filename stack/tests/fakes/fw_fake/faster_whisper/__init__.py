"""Fake faster_whisper for the offline dry run: returns a fixed Chinese sentence (the TTS round-trip text)."""
import types

TEXT = "大家好，欢迎来到吉隆坡。今晚我们去亚罗街吃沙爹和烤鸡翅。"


class WhisperModel:
    def __init__(self, model_dir, device="cuda", compute_type="float16"):
        self.model_dir, self.device = model_dir, device

    def transcribe(self, path, **kw):
        seg = types.SimpleNamespace(text=TEXT, start=0.0, end=3.0)
        return iter([seg]), types.SimpleNamespace(language="zh", duration=3.0)
