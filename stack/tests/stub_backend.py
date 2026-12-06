"""Stub backend: echoes what the gateway forwarded. Usage: python stub_backend.py PORT NAME"""
import json, sys, asyncio
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, Response
import uvicorn

PORT, NAME = int(sys.argv[1]), sys.argv[2]
app = FastAPI()
STATE = {"slow_open": 0, "slow_closed": 0}


@app.get("/_state")
def state():
    return STATE

@app.get("/health")
def h():
    return {"ok": True}

@app.api_route("/{p:path}", methods=["GET", "POST"])
async def any_(p: str, request: Request):
    ct = request.headers.get("content-type", "")
    info = {"backend": NAME, "path": "/" + p, "auth": request.headers.get("authorization"),
            "query": dict(request.query_params)}
    if ct.startswith("multipart/"):
        form = await request.form()
        info["fields"] = {k: v for k, v in form.items() if not hasattr(v, "read")}
        info["fields_multi"] = [[k, v] for k, v in form.multi_items() if not hasattr(v, "read")]
        f = form.get("file")
        if f is not None:
            data = await f.read()
            info["file"] = {"name": f.filename, "ctype": f.content_type, "len": len(data), "magic": data[:4].decode("latin1")}
        return info
    raw = await request.body()
    body = json.loads(raw) if raw else None
    info["body"] = body
    if body and body.get("slow"):   # never-ending SSE stream: lets tests check the gateway closes upstream on client disconnect
        async def slow():
            STATE["slow_open"] += 1
            try:
                while True:
                    yield b"data: {}\n\n"
                    await asyncio.sleep(0.1)
            finally:
                STATE["slow_closed"] += 1
        return StreamingResponse(slow(), media_type="text/event-stream")
    if body and body.get("stream"):
        async def gen():
            for i in range(3):
                yield f"data: {json.dumps({'choices':[{'delta':{'content':f'tok{i}'}}]})}\n\n".encode()
                await asyncio.sleep(0.05)
            yield b"data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    if p == "v1/audio/speech":
        return Response(b"RIFF" + b"\0" * 100, media_type="audio/wav")
    return info

uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
