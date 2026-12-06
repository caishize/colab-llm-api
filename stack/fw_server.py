"""Fallback OpenAI-compatible ASR server using faster-whisper large-v3 (own venv).

POST /v1/audio/transcriptions multipart: file, model, language, prompt, response_format(json|text|verbose_json|srt|vtt), temperature
GET  /health
Env: FW_MODEL_DIR (CTranslate2 dir or HF id), FW_PORT, FW_DEVICE (cuda|cpu), FW_COMPUTE (float16|int8_float16|int8)
"""
import os
import tempfile
import threading

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

MODEL_DIR = os.environ.get("FW_MODEL_DIR", "Systran/faster-whisper-large-v3")
state = {"model": None, "error": None}
lock = threading.Lock()
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


def load():
    try:
        from faster_whisper import WhisperModel
        dev = os.environ.get("FW_DEVICE", "cuda")
        comp = os.environ.get("FW_COMPUTE", "float16" if dev == "cuda" else "int8")
        state["model"] = WhisperModel(MODEL_DIR, device=dev, compute_type=comp)
        print(f"[fw] loaded {MODEL_DIR} on {dev}/{comp}", flush=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        state["error"] = f"{type(e).__name__}: {e}"


@app.on_event("startup")
def _startup():
    threading.Thread(target=load, daemon=True).start()


@app.get("/health")
def health():
    if state["model"] is not None:
        return {"status": "ok"}
    return JSONResponse({"status": "error" if state["error"] else "loading", "error": state["error"]}, status_code=503)


def ts(t, sep):
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d}{sep}{int((s % 1) * 1000):03d}"


@app.post("/v1/audio/transcriptions")
def transcribe(file: UploadFile = File(...), model: str = Form(None), language: str = Form(None),
               prompt: str = Form(None), response_format: str = Form("json"), temperature: float = Form(0.0)):
    if state["model"] is None:
        return JSONResponse({"error": {"message": "ASR model not loaded: " + (state["error"] or "loading"),
                                       "type": "server_error", "param": None, "code": None}}, status_code=503)
    suffix = os.path.splitext(file.filename or "a.wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(file.file.read())
        tmp.flush()
        with lock:
            segs, info = state["model"].transcribe(tmp.name, language=language or None, initial_prompt=prompt or None,
                                                   temperature=temperature or 0.0, vad_filter=True, beam_size=5)
            segs = list(segs)
    text = "".join(s.text for s in segs).strip()
    fmt = (response_format or "json").lower()
    if fmt == "text":
        return PlainTextResponse(text)
    if fmt in ("srt", "vtt"):
        sep = "," if fmt == "srt" else "."
        lines = [] if fmt == "srt" else ["WEBVTT", ""]
        for i, s in enumerate(segs, 1):
            if fmt == "srt":
                lines.append(str(i))
            lines += [f"{ts(s.start, sep)} --> {ts(s.end, sep)}", s.text.strip(), ""]
        return PlainTextResponse("\n".join(lines))
    if fmt == "verbose_json":
        return {"task": "transcribe", "language": info.language, "duration": info.duration, "text": text,
                "segments": [{"id": i, "start": s.start, "end": s.end, "text": s.text} for i, s in enumerate(segs)]}
    return {"text": text}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("FW_PORT", "8004")), log_level="info")
