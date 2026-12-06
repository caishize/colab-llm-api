"""Single-key OpenAI-compatible gateway for the Colab model stack.

One public port (exposed through cloudflared). Checks the API key on every route
except /health, then forwards by path + model name to local backends:
  chat   -> vLLM Qwen4 (and Qwen3-ASR via chat with audio_url)
  embed  -> vLLM Qwen3-Embedding
  rerank -> vLLM Qwen3-Reranker (/v1/rerank, /rerank, /v2/rerank, /score)
  asr    -> vLLM Qwen3-ASR or faster-whisper fallback (/v1/audio/transcriptions)
  tts    -> CosyVoice3 server (/v1/audio/speech, /v1/audio/voices)
Config: JSON file at $GATEWAY_CONFIG, re-read whenever its mtime changes.
"""
import asyncio
import hmac
import json
import os
import shutil
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

CONFIG_PATH = os.environ.get("GATEWAY_CONFIG", "/content/stack/gateway_config.json")

PATH_ROLE = {
    "/v1/chat/completions": "chat", "/v1/completions": "chat", "/v1/responses": "chat",
    "/tokenize": "chat", "/detokenize": "chat",
    "/v1/embeddings": "embed", "/v2/embed": "embed",
    "/v1/rerank": "rerank", "/rerank": "rerank", "/v2/rerank": "rerank",
    "/v1/score": "rerank", "/score": "rerank",
    "/v1/audio/transcriptions": "asr", "/v1/audio/translations": "asr",
    "/v1/audio/speech": "tts", "/v1/audio/voices": "tts",
}
# which model roles a path role may target (Qwen3-ASR also answers chat with audio_url)
COMPATIBLE = {"chat": ("chat", "asr_vllm")}
HOP = {"host", "content-length", "authorization", "x-api-key", "connection", "keep-alive",
       "transfer-encoding", "te", "trailer", "upgrade", "proxy-authorization", "cf-connecting-ip",
       "cf-ray", "cf-visitor", "cf-ipcountry", "cdn-loop", "x-forwarded-for", "x-forwarded-proto"}
RESP_DROP = {"content-length", "transfer-encoding", "connection", "keep-alive", "server", "date"}

_state = {"mtime": None, "cfg": None, "key": None, "key_mtime": None}


def load_cfg():
    m = os.path.getmtime(CONFIG_PATH)
    if _state["mtime"] != m:
        with open(CONFIG_PATH) as f:
            _state["cfg"] = json.load(f)
        _state["mtime"] = m
    cfg = _state["cfg"]
    kf = cfg.get("api_key_file")
    if kf:
        km = os.path.getmtime(kf)
        if _state["key_mtime"] != km:
            with open(kf) as f:
                _state["key"] = f.read().strip()
            _state["key_mtime"] = km
    else:
        _state["key"] = (cfg.get("api_key") or os.environ.get("GATEWAY_API_KEY", "")).strip()
    return cfg


def err(status, message, etype="invalid_request_error", code=None):
    return JSONResponse({"error": {"message": message, "type": etype, "param": None, "code": code}},
                        status_code=status)


def models(cfg):
    return [m for m in cfg.get("models", []) if m.get("enabled", True)]


def find_model(cfg, name, path_role):
    allowed = COMPATIBLE.get(path_role, (path_role,))
    cands = [m for m in models(cfg) if m["role"] == path_role or
             (m["role"] == "asr" and m.get("kind") == "vllm" and "asr_vllm" in allowed)]
    if not name:
        for m in cands:
            if m["role"] == path_role:
                return m, None
        return None, err(503, f"no backend is running for '{path_role}'", "service_unavailable", "backend_unavailable")
    for m in cands:
        if name == m["id"] or name in m.get("aliases", []):
            return m, None
    avail = sorted({m["id"] for m in cands} | {a for m in cands for a in m.get("aliases", [])})
    other = [m["id"] for m in models(cfg) if name == m["id"] or name in m.get("aliases", [])]
    if other:
        return None, err(400, f"model '{name}' cannot be used on this route; use one of {avail}", code="model_not_supported")
    return None, err(404, f"model '{name}' not found; available for this route: {avail}", code="model_not_found")


def alias_defaults(m, name):
    d = dict(m.get("defaults", {}))
    d.update(m.get("alias_defaults", {}).get(name, {}))
    return d


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=900.0, write=900.0, pool=30.0),
                           limits=httpx.Limits(max_connections=256, max_keepalive_connections=64))


def normalize_path(p):
    while p.startswith("/v1/v1/"):
        p = p[3:]
    return p.rstrip("/") or "/"


@app.middleware("http")
async def auth(request: Request, call_next):
    path = normalize_path(request.url.path)
    if path == "/health" and request.method in ("GET", "HEAD"):
        return await call_next(request)
    try:
        load_cfg()
    except Exception as e:  # never open the door on a broken config
        return err(503, f"gateway config unavailable: {type(e).__name__}", "service_unavailable")
    key = _state["key"] or ""
    got = request.headers.get("authorization", "")
    tok = got[7:].strip() if got.lower().startswith("bearer ") else request.headers.get("x-api-key", "").strip()
    if not key or not tok or not hmac.compare_digest(tok.encode(), key.encode()):
        return err(401, "Invalid or missing API key", "invalid_request_error", "invalid_api_key")
    return await call_next(request)


async def ping(m):
    try:
        r = await client.get(f"http://127.0.0.1:{m['port']}{m.get('health_path', '/health')}", timeout=3.0)
        return r.status_code == 200
    except Exception:
        return False


@app.get("/health")
async def health():
    try:
        cfg = load_cfg()
    except Exception:
        return JSONResponse({"status": "starting"}, status_code=503)
    ms = models(cfg)
    oks = await asyncio.gather(*(ping(m) for m in ms))
    services = {m["id"]: ("up" if ok else "down") for m, ok in zip(ms, oks)}
    core = [m["id"] for m in ms if m.get("core")]
    healthy = all(services[c] == "up" for c in core)
    return JSONResponse({"status": "ok" if healthy else "degraded", "services": services},
                        status_code=200 if healthy else 503)


@app.get("/v1/models")
async def list_models():
    cfg = load_cfg()
    now = int(time.time())
    data = []
    for m in models(cfg):
        for mid in [m["id"]] + list(m.get("aliases_public", [])):
            item = {"id": mid, "object": "model", "created": now, "owned_by": "colab-stack",
                    "root": m.get("root", m["id"]), "role": m["role"], "endpoint": m.get("endpoint")}
            if m.get("max_model_len"):
                item["max_model_len"] = m["max_model_len"]
            if mid != m["id"]:
                item["alias_of"] = m["id"]
            data.append(item)
    return {"object": "list", "data": data}


async def transcode_to_wav(data: bytes):
    if not shutil.which("ffmpeg") or data[:4] == b"RIFF":
        return None
    p = await asyncio.create_subprocess_exec(
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000",
        "-f", "wav", "pipe:1", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE)
    out, _ = await p.communicate(data)
    return out if p.returncode == 0 and out[:4] == b"RIFF" else None


async def forward(method, url, headers, params, **kw):
    req = client.build_request(method, url, headers=headers, params=params, **kw)
    try:
        r = await client.send(req, stream=True)
    except httpx.HTTPError as e:
        return err(502, f"backend unreachable: {type(e).__name__}", "service_unavailable", "backend_unreachable")
    hdrs = {k: v for k, v in r.headers.items() if k.lower() not in RESP_DROP}
    return StreamingResponse(r.aiter_raw(), status_code=r.status_code, headers=hdrs,
                             background=BackgroundTask(r.aclose))


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def proxy(full_path: str, request: Request):
    cfg = load_cfg()
    path = normalize_path("/" + full_path)
    if path == "/v1/models":
        return await list_models()
    role = PATH_ROLE.get(path)
    if role is None:
        return err(404, f"unknown route {path}", code="not_found")
    fwd_headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    params = dict(request.query_params)
    ctype = request.headers.get("content-type", "")

    if request.method == "GET" or not (await request.body()):
        m, e = find_model(cfg, params.get("model"), role)
        if e:
            return e
        return await forward(request.method, f"http://127.0.0.1:{m['port']}{path}", fwd_headers, params)

    if ctype.startswith("multipart/form-data"):
        form = await request.form()
        fields, files = {}, {}
        for k, v in form.multi_items():
            if hasattr(v, "read"):
                files[k] = (v.filename or "audio", await v.read(), v.content_type or "application/octet-stream")
            elif k in fields:   # repeated field (e.g. timestamp_granularities[]): keep every value
                fields[k] = (fields[k] if isinstance(fields[k], list) else [fields[k]]) + [v]
            else:
                fields[k] = v
        mname = fields.get("model")
        m, e = find_model(cfg, mname[0] if isinstance(mname, list) else mname, role)
        if e:
            return e
        fields["model"] = m["backend_model"]
        if role == "asr" and "file" in files and cfg.get("transcode_audio", True):
            wav = await transcode_to_wav(files["file"][1])
            if wav is not None:
                base = os.path.splitext(files["file"][0])[0] or "audio"
                files["file"] = (base + ".wav", wav, "audio/wav")
        fwd_headers.pop("content-type", None)
        return await forward("POST", f"http://127.0.0.1:{m['port']}{path}", fwd_headers, params,
                             data=fields, files=files)

    raw = await request.body()
    try:
        body = json.loads(raw)
    except Exception:
        return err(400, "request body must be JSON or multipart/form-data")
    if not isinstance(body, dict):
        return err(400, "request body must be a JSON object")
    name = body.get("model")
    m, e = find_model(cfg, name, role)
    if e:
        return e
    if m["role"] != "chat" or path == "/v1/chat/completions":
        for k, v in alias_defaults(m, name or m["id"]).items():
            body.setdefault(k, v)
    body["model"] = m["backend_model"]
    fwd_headers["content-type"] = "application/json"
    return await forward("POST", f"http://127.0.0.1:{m['port']}{path}", fwd_headers, params,
                         content=json.dumps(body, ensure_ascii=False).encode())


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("GATEWAY_HOST", "127.0.0.1"),
                port=int(os.environ.get("GATEWAY_PORT", "8000")), log_level="info",
                proxy_headers=False, timeout_keep_alive=75)
