import numpy as np
class _T:
    def __init__(s, a): s.a = a
    def float(s): return s
    def cpu(s): return s
    def numpy(s): return s.a
class _CV:
    sample_rate = 24000
    def inference_zero_shot(s, text, prompt, wav, stream=False, speed=1.0):
        assert prompt.startswith("You are a helpful assistant.<|endofprompt|>")
        n = int(0.15 * len(text) * 24000 / speed)
        yield {"tts_speech": _T((0.1 * np.sin(np.arange(n) / 10)).reshape(1, -1).astype("float32"))}
def AutoModel(model_dir, fp16=False):
    return _CV()
