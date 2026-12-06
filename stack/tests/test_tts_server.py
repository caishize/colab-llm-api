"""Exercise tts_server.py request handling with a fake CosyVoice model and a fake torch (no GPU)."""
import os, sys, types, tempfile, contextlib, json
import numpy as np
tmp = tempfile.mkdtemp()
os.makedirs(f"{tmp}/repo/asset"); open(f"{tmp}/repo/asset/zero_shot_prompt.wav", "wb").write(b"RIFF")
os.environ.update(COSYVOICE_REPO=f"{tmp}/repo", TTS_VOICES_DIR=f"{tmp}/voices")
fake_torch = types.ModuleType("torch"); fake_torch.inference_mode = contextlib.nullcontext
sys.modules["torch"] = fake_torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import tts_server as T
calls = []
class FakeT:
    def __init__(s, a): s.a = a
    def float(s): return s
    def cpu(s): return s
    def numpy(s): return s.a
class FakeCV:
    sample_rate = 24000
    def inference_zero_shot(s, text, prompt, wav, stream, speed):
        calls.append(("zs", text, prompt, wav, speed)); yield {"tts_speech": FakeT(np.zeros((1, 12000), "float32"))}; yield {"tts_speech": FakeT(np.ones((1, 12000), "float32") * .1)}
    def inference_instruct2(s, text, instr, wav, stream, speed):
        calls.append(("ins", text, instr, wav, speed)); yield {"tts_speech": FakeT(np.zeros((1, 24000), "float32"))}
T.load_model = lambda: T.state.update(model=FakeCV())
from fastapi.testclient import TestClient
fails = []
def check(n, c, x=""):
    print(("PASS " if c else "FAIL ") + n, "" if c else x); c or fails.append(n)
with TestClient(T.app) as c:
    import time; time.sleep(0.2)
    check("health ok", c.get("/health").status_code == 200)
    r = c.post("/v1/audio/speech", json={"input": "你好，欢迎来到吉隆坡。", "voice": "alloy", "response_format": "wav", "speed": 1.5})
    check("wav ok", r.status_code == 200 and r.content[:4] == b"RIFF" and r.headers["x-audio-duration"] == "1.00", (r.status_code, r.text[:200]))
    check("cosyvoice3 prompt prefix", calls[-1][2] == "You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。" and calls[-1][4] == 1.5, calls[-1])
    r = c.post("/v1/audio/speech", json={"input": "测试", "response_format": "mp3"})
    check("mp3 default via ffmpeg", r.status_code == 200 and r.headers["content-type"] == "audio/mpeg" and len(r.content) > 100, r.text[:200])
    r = c.post("/v1/audio/speech", json={"input": "测试", "response_format": "pcm"})
    check("pcm int16", r.status_code == 200 and len(r.content) == 24000 * 2)
    r = c.post("/v1/audio/speech", json={"input": "测试", "instructions": "请用欢快的语气说", "response_format": "wav"})
    check("instructions -> instruct2", r.status_code == 200 and calls[-1][0] == "ins" and calls[-1][2] == "You are a helpful assistant. 请用欢快的语气说<|endofprompt|>", calls[-1])
    check("empty input 400", c.post("/v1/audio/speech", json={"input": ""}).status_code == 400)
    check("bad voice 400", c.post("/v1/audio/speech", json={"input": "x", "voice": "zzz"}).status_code == 400)
    check("bad format 400", c.post("/v1/audio/speech", json={"input": "x", "response_format": "ogg"}).status_code == 400)
    # clone a voice
    import subprocess; subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=duration=2", "-y", f"{tmp}/p.mp3"], check=True)
    r = c.post("/v1/audio/voices", data={"name": "alice", "prompt_text": "大家好"}, files={"file": ("p.mp3", open(f"{tmp}/p.mp3", "rb"), "audio/mpeg")})
    check("clone voice", r.status_code == 200 and os.path.exists(f"{tmp}/voices/alice.wav"), r.text)
    r = c.post("/v1/audio/speech", json={"input": "用新声音", "voice": "alice", "response_format": "wav"})
    check("use cloned voice", r.status_code == 200 and calls[-1][3].endswith("alice.wav") and calls[-1][2].endswith("大家好"), calls[-1])
    check("voices list", {"default", "alice"} <= {v["id"] for v in c.get("/v1/audio/voices").json()["data"]})
print("RESULT:", "ALL PASS" if not fails else fails); sys.exit(1 if fails else 0)
