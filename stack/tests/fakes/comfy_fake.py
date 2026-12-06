"""Fake ComfyUI HTTP API for offline tests: /system_stats /prompt /history/<id> /upload/image /free /queue /interrupt.
SaveImage outputs are real PNGs made by ffmpeg (1 frame for an image graph, `length` frames for a video graph).
  python comfy_fake.py PORT OUTPUT_DIR INPUT_DIR
Env: FAKE_COMFY_CRASH_ON=<substring of a SaveImage prefix> -> the server exits when it gets that job (simulates a
dropped Colab runtime); FAKE_COMFY_LOG=<file> -> one line per executed graph."""
import json, os, re, subprocess, sys, threading, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, OUT, INP = int(sys.argv[1]), sys.argv[2], sys.argv[3]
KNOWN = {"UNETLoader", "CLIPLoader", "VAELoader", "ModelSamplingAuraFlow", "ModelSamplingSD3", "CLIPTextEncode",
         "ConditioningZeroOut", "EmptySD3LatentImage", "KSampler", "KSamplerAdvanced", "VAEDecode", "SaveImage",
         "LoraLoaderModelOnly", "LoadImage", "WanImageToVideo"}
HIST, LOCK = {}, threading.Lock()
os.makedirs(OUT, exist_ok=True); os.makedirs(INP, exist_ok=True)


def execute(pid, g):
    save = next(n for n in g.values() if n["class_type"] == "SaveImage")
    prefix = save["inputs"]["filename_prefix"]
    if os.environ.get("FAKE_COMFY_CRASH_ON") and os.environ["FAKE_COMFY_CRASH_ON"] in prefix:
        os._exit(3)
    lat = next((n for n in g.values() if n["class_type"] in ("EmptySD3LatentImage", "WanImageToVideo")), None)
    w, h = lat["inputs"]["width"], lat["inputs"]["height"]
    n = lat["inputs"].get("length", 1)
    if lat["class_type"] == "WanImageToVideo":
        img = g[lat["inputs"]["start_image"][0]]["inputs"]["image"]
        assert os.path.exists(os.path.join(INP, img)), f"start image {img} was not uploaded"
    sub, base = os.path.split(prefix)
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    tag = uuid.uuid4().hex[:6]
    pat = os.path.join(OUT, sub, f"{base}_{tag}_%05d_.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=size={w}x{h}:rate=16", "-frames:v", str(n), pat], check=True)
    imgs = [{"filename": f"{base}_{tag}_{i:05d}_.png", "subfolder": sub, "type": "output"} for i in range(1, n + 1)]
    if os.environ.get("FAKE_COMFY_LOG"):
        with open(os.environ["FAKE_COMFY_LOG"], "a") as f:
            f.write(json.dumps({"prefix": prefix, "w": w, "h": h, "frames": n, "classes": sorted({x["class_type"] for x in g.values()})}) + "\n")
    with LOCK:
        HIST[pid] = {"status": {"status_str": "success", "completed": True, "messages": []}, "outputs": {"10": {"images": imgs}}}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/system_stats":
            return self.send(200, {"system": {"comfyui_version": "fake"}, "devices": []})
        m = re.match(r"^/history/(\w+)$", self.path)
        if m:
            with LOCK:
                return self.send(200, {m.group(1): HIST[m.group(1)]} if m.group(1) in HIST else {})
        self.send(404, {})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path == "/prompt":
            g = json.loads(body)["prompt"]
            bad = {k: n["class_type"] for k, n in g.items() if n["class_type"] not in KNOWN}
            if bad:
                return self.send(400, {"error": "unknown node", "node_errors": bad})
            pid = uuid.uuid4().hex
            threading.Thread(target=execute, args=(pid, g), daemon=True).start()
            return self.send(200, {"prompt_id": pid, "number": 1, "node_errors": {}})
        if self.path == "/upload/image":
            m = re.search(rb'filename="([^"]+)"\r\nContent-Type: [^\r]+\r\n\r\n(.*?)\r\n--', body, re.S)
            name = m.group(1).decode()
            open(os.path.join(INP, name), "wb").write(m.group(2))
            return self.send(200, {"name": name, "subfolder": "", "type": "input"})
        if self.path in ("/free", "/queue", "/interrupt"):
            if self.path == "/free" and os.environ.get("FAKE_COMFY_LOG"):
                with open(os.environ["FAKE_COMFY_LOG"], "a") as f:
                    f.write(json.dumps({"free": True}) + "\n")
            return self.send(200, {})
        self.send(404, {})


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
