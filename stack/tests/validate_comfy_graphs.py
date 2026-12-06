"""Validate the API graphs in video_pipeline.py against a REAL ComfyUI checkout (CPU is enough, no weights needed).

Starts ComfyUI with empty placeholder model files, POSTs the keyframe and video graphs to /prompt and checks that
ComfyUI accepts them (node names, input names, combo values, links). Execution is then cancelled: placeholders
can't load. Optional (needs a ComfyUI checkout + its requirements, e.g. torch CPU):
  COMFYUI_DIR=/path/to/ComfyUI COMFY_PY=/path/to/venv/bin/python python validate_comfy_graphs.py
"""
import json, os, shutil, subprocess, sys, tempfile, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import video_pipeline as vp   # noqa: E402

COMFY = os.environ.get("COMFYUI_DIR")
PY = os.environ.get("COMFY_PY", sys.executable)
if not COMFY:
    print("SKIP: set COMFYUI_DIR (and COMFY_PY) to run this check")
    sys.exit(0)
PORT = 18288
base = tempfile.mkdtemp(prefix="comfy-validate-")
for key, (repo, path, folder, _) in list(vp.MODEL_FILES.items()) + list(vp.LORA_FALLBACK.items()):
    os.makedirs(f"{base}/models/{folder}", exist_ok=True)
    open(f"{base}/models/{folder}/{os.path.basename(path)}", "wb").close()
os.makedirs(f"{base}/input", exist_ok=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=gray:s=64x64", "-frames:v", "1", f"{base}/input/kf.png"], check=True)
log = open(f"{base}/comfy.log", "w")
p = subprocess.Popen([PY, "main.py", "--cpu", "--base-directory", base, "--listen", "127.0.0.1", "--port", str(PORT),
                      "--disable-auto-launch", "--preview-method", "none"], cwd=COMFY, stdout=log, stderr=subprocess.STDOUT)
fails = []


def post(graph):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/prompt", data=json.dumps({"prompt": graph}).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


try:
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/system_stats", timeout=2); break
        except Exception:
            time.sleep(1)
    else:
        print(open(f"{base}/comfy.log").read()[-3000:]); sys.exit("ComfyUI did not start")
    graphs = {
        "keyframe (Z-Image-Turbo)": vp.keyframe_graph("a test prompt", 123, 1344, 768, "clk/test/kf"),
        "video (Wan 2.2 I2V + lightx2v)": vp.video_graph("kf.png", "she smiles", "blurry", 456, 832, 480, 81, "clk/test/clip"),
        "video, cfg_high 2.5, 720p": vp.video_graph("kf.png", "she smiles", "blurry", 456, 1280, 720, 81, "clk/test/clip", cfg_high=2.5),
        "video, fallback LoRA files": vp.video_graph("kf.png", "x", "y", 1, 832, 480, 49, "clk/test/clip",
                                                     files=dict(vp.MODEL_FILES, **vp.LORA_FALLBACK)),
    }
    for name, g in graphs.items():
        code, res = post(g)
        ok = code == 200 and "prompt_id" in res and not res.get("node_errors")
        print(("PASS " if ok else "FAIL ") + f"ComfyUI accepts {name}" + ("" if ok else f": {code} {json.dumps(res)[:1500]}"))
        if not ok:
            fails.append(name)
    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/queue", data=b'{"clear": true}',
                                                  headers={"Content-Type": "application/json"}), timeout=10)
    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/interrupt", data=b"{}",
                                                  headers={"Content-Type": "application/json"}), timeout=10)
    # the pipeline's client must surface ComfyUI execution errors (placeholder weights cannot load)
    c = vp.Comfy(f"http://127.0.0.1:{PORT}", output_dir=f"{base}/output", timeout_s=180)
    try:
        c.run(vp.keyframe_graph("x", 1, 64, 64, "clk/test/err"), poll_s=0.5)
        ok = False
    except vp.ComfyError as e:
        ok = "execution error" in str(e)
    print(("PASS " if ok else "FAIL ") + "client reports a ComfyUI execution error")
    if not ok:
        fails.append("execution error")
    c.free()
    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/queue", data=b'{"clear": true}',
                                                  headers={"Content-Type": "application/json"}), timeout=10)
    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/interrupt", data=b"{}",
                                                  headers={"Content-Type": "application/json"}), timeout=10)
    ver = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/system_stats").read())["system"].get("comfyui_version")
    print("ComfyUI version:", ver)
finally:
    p.terminate()
    try:
        p.wait(20)
    except Exception:
        p.kill()
    shutil.rmtree(base, ignore_errors=True)
print("GRAPH VALIDATION:", "PASS" if not fails else f"FAIL {fails}")
sys.exit(1 if fails else 0)
