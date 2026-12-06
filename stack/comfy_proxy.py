"""Key-protected reverse proxy in front of a local ComfyUI (HTTP + WebSocket), for an optional public tunnel.

ComfyUI has no login, so it must never be exposed directly. Open  https://<tunnel>/?key=<KEY>  once: the proxy
checks the key, sets an HttpOnly cookie and redirects to the UI. API clients can send  Authorization: Bearer <KEY>.
Everything else gets 401. Env: COMFY_UPSTREAM (default http://127.0.0.1:8188), PROXY_PORT (8189), KEY_FILE.
"""
import asyncio
import hmac
import os

import aiohttp
from aiohttp import web

UPSTREAM = os.environ.get("COMFY_UPSTREAM", "http://127.0.0.1:8188").rstrip("/")
PORT = int(os.environ.get("PROXY_PORT", "8189"))
KEY_FILE = os.environ.get("KEY_FILE", "/content/stack/COMFY_KEY.txt")
COOKIE = "clk_comfy"
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding",
       "upgrade", "host", "content-length", "content-encoding"}


def key():
    return open(KEY_FILE).read().strip()


def authorized(req):
    k = key()
    auth = req.headers.get("Authorization", "")
    if auth.startswith("Bearer ") and hmac.compare_digest(auth[7:].strip(), k):
        return True
    return hmac.compare_digest(req.cookies.get(COOKIE, ""), k)


async def handle(req):
    if req.path == "/health":
        return web.json_response({"status": "ok"})
    q = req.query.get("key")
    if q is not None:
        if hmac.compare_digest(q, key()):
            resp = web.HTTPFound("/")
            resp.set_cookie(COOKIE, q, httponly=True, secure=req.secure or req.headers.get("X-Forwarded-Proto") == "https",
                            samesite="Strict", max_age=12 * 3600)
            return resp
        return web.Response(status=401, text="wrong key")
    if not authorized(req):
        return web.Response(status=401, text="unauthorized: open /?key=<KEY> once, or send Authorization: Bearer <KEY>")
    sess = req.app["session"]
    url = UPSTREAM + req.rel_url.path_qs
    if req.headers.get("Upgrade", "").lower() == "websocket":
        ws_client = web.WebSocketResponse()
        await ws_client.prepare(req)
        async with sess.ws_connect(url.replace("http", "ws", 1)) as ws_up:
            async def pump(src, dst):
                async for msg in src:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        await dst.send_str(msg.data)
                    elif msg.type == aiohttp.WSMsgType.BINARY:
                        await dst.send_bytes(msg.data)
                    else:
                        break
            t1 = asyncio.ensure_future(pump(ws_client, ws_up))
            t2 = asyncio.ensure_future(pump(ws_up, ws_client))
            await asyncio.wait([t1, t2], return_when=asyncio.FIRST_COMPLETED)
            t1.cancel(); t2.cancel()
        return ws_client
    headers = {k: v for k, v in req.headers.items() if k.lower() not in HOP and k.lower() not in ("authorization", "cookie")}
    body = await req.read()
    async with sess.request(req.method, url, headers=headers, data=body or None, allow_redirects=False) as up:
        data = await up.read()
        out_headers = {k: v for k, v in up.headers.items() if k.lower() not in HOP}
        return web.Response(status=up.status, body=data, headers=out_headers)


async def on_start(app):
    app["session"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None))


async def on_stop(app):
    await app["session"].close()


def make_app():
    app = web.Application(client_max_size=1024 ** 3)
    app.on_startup.append(on_start)
    app.on_cleanup.append(on_stop)
    app.router.add_route("*", "/{tail:.*}", handle)
    return app


if __name__ == "__main__":
    web.run_app(make_app(), host="127.0.0.1", port=PORT)
