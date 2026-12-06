"""OpenAI-compatible TTS server for Fun-CosyVoice3-0.5B (runs in its own venv).

POST /v1/audio/speech  {"model","input","voice","response_format","speed","instructions"}
GET  /v1/audio/voices  -> registered voices
POST /v1/audio/voices  multipart: name, prompt_text, file (3-15 s clean speech) -> clone a voice
GET  /health           -> 200 when the model is loaded
Env: COSYVOICE_REPO, TTS_MODEL_DIR, TTS_VOICES_DIR, TTS_PORT, TTS_FP16
"""
import asyncio
import io
import json
import os
import re
import subprocess
import sys
import threading

REPO = os.environ.get("COSYVOICE_REPO", "/content/CosyVoice")
sys.path[:0] = [REPO, os.path.join(REPO, "third_party", "Matcha-TTS")]

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from fastapi import FastAPI, File, Form, Request, UploadFile  # noqa: E402
from fastapi.responses import JSONResponse, Response  # noqa: E402

MODEL_DIR = os.environ.get("TTS_MODEL_DIR", "/content/models/Fun-CosyVoice3-0.5B-2512")
VOICES_DIR = os.environ.get("TTS_VOICES_DIR", "/content/stack/voices")
SYS_PREFIX = "You are a helpful assistant."
EOP = "<|endofprompt|>"
OPENAI_VOICES = ["alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse"]
MIME = {"wav": "audio/wav", "mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac",
        "flac": "audio/flac", "pcm": "audio/L16"}

os.makedirs(VOICES_DIR, exist_ok=True)
state = {"model": None, "error": None, "voices": {}}
lock = threading.Lock()


def load_voices():
    voices = {"default": {"prompt_text": "希望你以后能够做的比我还好呦。",
                          "wav": os.path.join(REPO, "asset", "zero_shot_prompt.wav")}}
    f = os.path.join(VOICES_DIR, "voices.json")
    if os.path.exists(f):
        voices.update(json.load(open(f)))
    state["voices"] = voices


def save_voices():
    custom = {k: v for k, v in state["voices"].items() if k != "default"}
    json.dump(custom, open(os.path.join(VOICES_DIR, "voices.json"), "w"), ensure_ascii=False, indent=1)


def load_model():
    try:
        from cosyvoice.cli.cosyvoice import AutoModel
        fp16 = os.environ.get("TTS_FP16", "1") == "1"
        state["model"] = AutoModel(model_dir=MODEL_DIR, fp16=fp16)
        print(f"[tts] CosyVoice3 loaded from {MODEL_DIR} (fp16={fp16}), sr={state['model'].sample_rate}", flush=True)
    except Exception as e:  # keep serving /health with the error
        import traceback
        traceback.print_exc()
        state["error"] = f"{type(e).__name__}: {e}"


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.on_event("startup")
def _startup():
    load_voices()
    threading.Thread(target=load_model, daemon=True).start()


@app.get("/health")
def health():
    if state["model"] is not None:
        return {"status": "ok"}
    return JSONResponse({"status": "error" if state["error"] else "loading", "error": state["error"]},
                        status_code=503)


def oai_err(status, msg, code=None):
    return JSONResponse({"error": {"message": msg, "type": "invalid_request_error", "param": None, "code": code}},
                        status_code=status)


def voice_entry(name):
    name = (name or "default").strip()
    if name in state["voices"]:
        return state["voices"][name]
    if name.lower() in OPENAI_VOICES:
        return state["voices"]["default"]
    return None


def synth(text, voice, speed, instructions):
    cv = state["model"]
    chunks = []
    with lock, torch.inference_mode():
        if instructions:
            instr = f"{SYS_PREFIX} {instructions.strip()}{EOP}"
            gen = cv.inference_instruct2(text, instr, voice["wav"], stream=False, speed=speed)
        else:
            gen = cv.inference_zero_shot(text, f"{SYS_PREFIX}{EOP}{voice['prompt_text']}", voice["wav"],
                                         stream=False, speed=speed)
        for out in gen:
            chunks.append(out["tts_speech"].float().cpu().numpy().reshape(-1))
    if not chunks:
        raise RuntimeError("CosyVoice returned no audio")
    return np.concatenate(chunks), cv.sample_rate


def encode(audio, sr, fmt):
    audio = np.clip(audio, -1.0, 1.0)
    if fmt == "pcm":
        return (audio * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    wav = buf.getvalue()
    if fmt == "wav":
        return wav
    codec = {"mp3": ["-f", "mp3", "-b:a", "128k"], "opus": ["-f", "ogg", "-c:a", "libopus", "-b:a", "64k"],
             "aac": ["-f", "adts", "-c:a", "aac", "-b:a", "128k"], "flac": ["-f", "flac"]}[fmt]
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", *codec, "pipe:1"],
                       input=wav, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg encode failed: " + p.stderr.decode(errors="replace")[-300:])
    return p.stdout


@app.post("/v1/audio/speech")
async def speech(request: Request):
    if state["model"] is None:
        return oai_err(503, "TTS model is not loaded: " + (state["error"] or "still loading"), "model_loading")
    try:
        body = await request.json()
    except Exception:
        return oai_err(400, "body must be JSON")
    text = (body.get("input") or "").strip()
    if not text:
        return oai_err(400, "'input' is required")
    if len(text) > 4096:
        return oai_err(400, "'input' must be at most 4096 characters")
    fmt = (body.get("response_format") or "mp3").lower()
    if fmt not in MIME:
        return oai_err(400, f"response_format must be one of {sorted(MIME)}")
    try:
        speed = float(body.get("speed", 1.0))
    except (TypeError, ValueError):
        return oai_err(400, "speed must be a number")
    if not 0.25 <= speed <= 4.0:
        return oai_err(400, "speed must be between 0.25 and 4.0")
    voice = voice_entry(body.get("voice"))
    if voice is None:
        return oai_err(400, f"unknown voice; available: {sorted(state['voices'])} (OpenAI voice names map to 'default')")
    loop = asyncio.get_running_loop()
    try:
        audio, sr = await loop.run_in_executor(None, synth, text, voice, speed, body.get("instructions"))
        data = await loop.run_in_executor(None, encode, audio, sr, fmt)
    except Exception as e:
        return JSONResponse({"error": {"message": f"{type(e).__name__}: {e}", "type": "server_error",
                                       "param": None, "code": None}}, status_code=500)
    return Response(data, media_type=MIME[fmt], headers={"X-Audio-Duration": f"{len(audio)/sr:.2f}",
                                                         "X-Sample-Rate": str(sr)})


@app.get("/v1/audio/voices")
def list_voices():
    return {"object": "list", "data": [{"id": k, "prompt_text": v["prompt_text"]} for k, v in state["voices"].items()],
            "openai_aliases": OPENAI_VOICES}


@app.post("/v1/audio/voices")
async def add_voice(name: str = Form(...), prompt_text: str = Form(...), file: UploadFile = File(...),
                    model: str = Form(None)):
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,40}", name) or name == "default":
        return oai_err(400, "name must be 1-40 chars of [A-Za-z0-9_-] and not 'default'")
    raw = await file.read()
    dst = os.path.join(VOICES_DIR, f"{name}.wav")
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", "pipe:0", "-ac", "1",
                        "-ar", "24000", "-t", "30", dst], input=raw, capture_output=True)
    if p.returncode != 0:
        return oai_err(400, "could not decode the audio file")
    state["voices"][name] = {"prompt_text": prompt_text.strip(), "wav": dst}
    save_voices()
    return {"id": name, "prompt_text": prompt_text.strip()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("TTS_PORT", "8005")), log_level="info")
