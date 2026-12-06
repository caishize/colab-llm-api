"""Dry-run of gateway.py against stub backends (no GPU). Run: python test_gateway.py"""
import json, os, subprocess, sys, time, tempfile, signal
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
tmp = tempfile.mkdtemp()
import secrets
KEY = "clk-" + secrets.token_hex(8)   # random per run; never a real key
open(f"{tmp}/key", "w").write(KEY)
P = {"chat": 18001, "embed": 18002, "rerank": 18003, "asr": 18004, "tts": 18005}
cfg = {"api_key_file": f"{tmp}/key", "transcode_audio": True, "models": [
    {"id": "qwen4-35b-a3b", "role": "chat", "port": P["chat"], "backend_model": "qwen4-35b-a3b", "core": True,
     "aliases": ["qwen4-35b-a3b-fast"], "aliases_public": ["qwen4-35b-a3b-fast"],
     "alias_defaults": {"qwen4-35b-a3b-fast": {"reasoning_effort": "none", "temperature": 0.7}}, "max_model_len": 131072},
    {"id": "qwen3-embedding-4b", "role": "embed", "port": P["embed"], "backend_model": "qwen3-embedding-4b", "core": True,
     "aliases": ["text-embedding-3-small"]},
    {"id": "qwen3-reranker-4b", "role": "rerank", "port": P["rerank"], "backend_model": "qwen3-reranker-4b", "core": True},
    {"id": "qwen3-asr-1.7b", "role": "asr", "kind": "vllm", "port": P["asr"], "backend_model": "qwen3-asr-1.7b",
     "aliases": ["whisper-1"]},
    {"id": "cosyvoice3-0.5b", "role": "tts", "port": P["tts"], "backend_model": "cosyvoice3-0.5b", "aliases": ["tts-1"]},
    {"id": "dead-svc", "role": "tts", "port": 18099, "backend_model": "x", "enabled": True},
]}
json.dump(cfg, open(f"{tmp}/cfg.json", "w"))
procs = [subprocess.Popen([PY, f"{HERE}/stub_backend.py", str(p), n]) for n, p in P.items()]
env = dict(os.environ, GATEWAY_CONFIG=f"{tmp}/cfg.json", GATEWAY_PORT="18000")
gw = subprocess.Popen([PY, f"{HERE}/../gateway.py"], env=env)
procs.append(gw)
B = "http://127.0.0.1:18000"
H = {"Authorization": f"Bearer {KEY}"}
fails = []
def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name, extra if not cond else "")
    if not cond: fails.append(name)
try:
    for _ in range(60):
        try:
            requests.get(f"{B}/health", timeout=1)   # gateway up, and every stub backend up (avoids a startup race)
            for p in P.values():
                requests.get(f"http://127.0.0.1:{p}/health", timeout=1)
            break
        except Exception: time.sleep(0.3)
    r = requests.get(f"{B}/health"); check("health no auth -> 200/503 json", r.status_code in (200, 503) and "services" in r.json(), r.text)
    check("health core ok", r.json()["status"] == "ok", r.text)
    check("health shows dead svc down", r.json()["services"]["dead-svc"] == "down")
    # 401s
    for meth, path in [("GET", "/v1/models"), ("POST", "/v1/chat/completions"), ("POST", "/v1/embeddings"),
                       ("POST", "/v1/rerank"), ("POST", "/rerank"), ("POST", "/v1/audio/speech"),
                       ("POST", "/v1/audio/transcriptions"), ("GET", "/"), ("GET", "/docs"), ("GET", "/nonexistent")]:
        r1 = requests.request(meth, B + path, json={"model": "x"})
        r2 = requests.request(meth, B + path, json={"model": "x"}, headers={"Authorization": "Bearer sk-wrong"})
        check(f"401 {meth} {path}", r1.status_code == 401 and r2.status_code == 401, f"{r1.status_code}/{r2.status_code}")
    r = requests.get(f"{B}/v1/models", headers={"x-api-key": KEY}); check("x-api-key header accepted", r.status_code == 200)
    ids = [m["id"] for m in r.json()["data"]]
    check("/v1/models lists all", {"qwen4-35b-a3b", "qwen4-35b-a3b-fast", "qwen3-embedding-4b", "qwen3-reranker-4b", "qwen3-asr-1.7b", "cosyvoice3-0.5b"} <= set(ids), ids)
    # chat routing + alias defaults + auth not leaked
    r = requests.post(f"{B}/v1/chat/completions", headers=H, json={"model": "qwen4-35b-a3b-fast", "messages": []}).json()
    check("chat -> chat backend", r["backend"] == "chat" and r["path"] == "/v1/chat/completions", r)
    check("alias rewritten + defaults", r["body"]["model"] == "qwen4-35b-a3b" and r["body"]["reasoning_effort"] == "none" and r["body"]["temperature"] == 0.7, r)
    check("key not forwarded to backend", r["auth"] is None, r)
    r = requests.post(f"{B}/v1/chat/completions", headers=H, json={"model": "qwen4-35b-a3b-fast", "messages": [], "temperature": 0.1, "reasoning_effort": "high"}).json()
    check("client values win over alias defaults", r["body"]["temperature"] == 0.1 and r["body"]["reasoning_effort"] == "high", r)
    r = requests.post(f"{B}/v1/chat/completions", headers=H, json={"model": "qwen4-35b-a3b", "messages": []}).json()
    check("main model no defaults injected", "reasoning_effort" not in r["body"], r)
    r = requests.post(f"{B}/v1/v1/chat/completions", headers=H, json={"model": "qwen4-35b-a3b", "messages": []}).json()
    check("/v1/v1 normalized", r.get("path") == "/v1/chat/completions", r)
    r = requests.post(f"{B}/v1/chat/completions", headers=H, json={"model": "qwen3-asr-1.7b", "messages": []}).json()
    check("chat with ASR model -> asr backend", r.get("backend") == "asr", r)
    r = requests.post(f"{B}/v1/chat/completions", headers=H, json={"model": "nope", "messages": []})
    check("unknown model 404", r.status_code == 404 and r.json()["error"]["code"] == "model_not_found", r.text)
    r = requests.post(f"{B}/v1/embeddings", headers=H, json={"model": "qwen4-35b-a3b", "input": "x"})
    check("wrong-route model 400", r.status_code == 400, r.text)
    # streaming
    t0 = time.time(); chunks = []
    with requests.post(f"{B}/v1/chat/completions", headers=H, json={"model": "qwen4-35b-a3b", "messages": [], "stream": True}, stream=True) as resp:
        ctype = resp.headers.get("content-type", "")
        for line in resp.iter_lines():
            if line: chunks.append((round(time.time() - t0, 2), line[:40]))
    check("streaming passthrough (SSE, 4 events, incremental)", ctype.startswith("text/event-stream") and len(chunks) == 4 and chunks[-1][0] - chunks[0][0] > 0.08, (ctype, chunks))
    # client disconnect mid-stream must close the upstream request (so vLLM aborts the generation)
    with requests.post(f"{B}/v1/chat/completions", headers=H, json={"model": "qwen4-35b-a3b", "messages": [], "slow": True}, stream=True) as resp:
        next(resp.iter_lines())
    time.sleep(1.5)
    st = requests.get(f"http://127.0.0.1:{P['chat']}/_state").json()
    check("client disconnect closes upstream stream", st["slow_open"] == 1 and st["slow_closed"] == 1, st)
    # embeddings default + alias
    r = requests.post(f"{B}/v1/embeddings", headers=H, json={"input": ["a"]}).json()
    check("embeddings default model", r["backend"] == "embed" and r["body"]["model"] == "qwen3-embedding-4b", r)
    r = requests.post(f"{B}/v1/embeddings", headers=H, json={"model": "text-embedding-3-small", "input": ["a"]}).json()
    check("embeddings OpenAI alias", r["body"]["model"] == "qwen3-embedding-4b", r)
    for p in ("/v1/rerank", "/rerank", "/v2/rerank", "/v1/score"):
        r = requests.post(B + p, headers=H, json={"model": "qwen3-reranker-4b", "query": "q", "documents": ["d"]}).json()
        check(f"rerank route {p}", r["backend"] == "rerank" and r["path"] == p, r)
    # multipart ASR + transcode (mp3 -> wav)
    mp3 = os.path.join(tmp, "a.mp3")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-y", mp3], check=True)
    r = requests.post(f"{B}/v1/audio/transcriptions", headers=H, files={"file": ("a.mp3", open(mp3, "rb"), "audio/mpeg")},
                      data={"model": "whisper-1", "language": "zh"}).json()
    check("ASR multipart routed + model rewritten", r["backend"] == "asr" and r["fields"]["model"] == "qwen3-asr-1.7b" and r["fields"]["language"] == "zh", r)
    check("ASR mp3 transcoded to wav", r["file"]["magic"] == "RIFF" and r["file"]["name"] == "a.wav", r)
    r = requests.post(f"{B}/v1/audio/transcriptions", headers=H, files={"file": ("a.mp3", open(mp3, "rb"), "audio/mpeg")},
                      data={"model": "whisper-1", "timestamp_granularities[]": ["word", "segment"]}).json()
    check("repeated multipart fields are preserved", [v for k, v in r["fields_multi"] if k == "timestamp_granularities[]"] == ["word", "segment"], r)
    # TTS
    r = requests.post(f"{B}/v1/audio/speech", headers=H, json={"model": "tts-1", "input": "你好", "voice": "alloy", "response_format": "wav"})
    check("TTS audio passthrough", r.status_code == 200 and r.content[:4] == b"RIFF" and r.headers["content-type"].startswith("audio/wav"), r.headers)
    r = requests.get(f"{B}/v1/audio/voices", headers=H).json()
    check("GET voices -> tts", r["backend"] == "tts", r)
    # unknown route with key
    r = requests.get(f"{B}/v1/files", headers=H); check("unknown route with key -> 404", r.status_code == 404)
    # backend down -> 502
    cfg["models"][4]["port"] = 18098; json.dump(cfg, open(f"{tmp}/cfg.json", "w")); time.sleep(0.05)
    os.utime(f"{tmp}/cfg.json", (time.time() + 5, time.time() + 5))
    r = requests.post(f"{B}/v1/audio/speech", headers=H, json={"input": "x"})
    check("backend down -> 502 JSON (config hot reload)", r.status_code == 502 and "error" in r.json(), r.text)
    # key rotation via file
    open(f"{tmp}/key", "w").write("clk-new"); os.utime(f"{tmp}/key", (time.time() + 10, time.time() + 10))
    check("key file reload", requests.get(f"{B}/v1/models", headers=H).status_code == 401 and
          requests.get(f"{B}/v1/models", headers={"Authorization": "Bearer clk-new"}).status_code == 200)
finally:
    for p in procs: p.send_signal(signal.SIGTERM)
print("\nRESULT:", "ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
