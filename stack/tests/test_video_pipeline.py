"""Offline tests for stack/video_pipeline.py + comfy_proxy.py (no GPU, no ComfyUI): shot lists, sharding, seeds,
graphs, rendering against a fake ComfyUI (incl. crash + resume across shards), ffmpeg stitching. Needs ffmpeg.
Plain script: python test_video_pipeline.py"""
import glob, json, os, shutil, socket, subprocess, sys, tempfile, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import video_pipeline as vp   # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  -- {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, text=""):
    try:
        fn()
    except Exception as e:
        return text in str(e)
    return False


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


SL_DIR = os.path.join(HERE, "..", "video_shotlists")
SLS = [vp.load_shotlist(p) for p in sorted(glob.glob(os.path.join(SL_DIR, "*.json")))]

# ---------------------------------------------------------------- 1. demo shot lists
check("four demo themes", sorted(s["id"] for s in SLS) == ["jiangnan_watertown", "modern_city", "mountain_lake", "teahouse_bookstore"])
for sl in SLS:
    secs = [s["seconds"] for s in sl["shots"]]
    clip_s = [vp.frames_for(x) / vp.FPS for x in secs]
    full = sum(clip_s) - 0.5 * (len(secs) - 1)
    check(f"{sl['id']}: 24-30 shots, ~2 min after crossfades", 24 <= len(secs) <= 30 and 110 <= full <= 130, (len(secs), full))
    pv = vp.stage_shots(sl, "preview")
    pvs = sum(vp.frames_for(s["seconds"]) / vp.FPS for s in pv) - 0.5 * (len(pv) - 1)
    check(f"{sl['id']}: preview 3-4 shots, 15-20 s", 3 <= len(pv) <= 4 and 14 <= pvs <= 21, (len(pv), pvs))
    check(f"{sl['id']}: Chinese / East-Asian character + natural-skin wording", "Chinese woman" in sl["character"] and "pores" in sl["style"])
    check(f"{sl['id']}: negative prompt targets plastic skin / bad hands / identity drift",
          all(w in sl["negative"] for w in ("塑料感皮肤", "多余的手指", "人物身份变化", "慢动作")))
    kp = vp.keyframe_prompt(sl, sl["shots"][0])
    check(f"{sl['id']}: keyframe prompt = character, outfit, scene, style", kp.startswith(sl["character"][:30]) and "She wears" in kp and sl["style"][:20] in kp)

# ---------------------------------------------------------------- 2. validation, seeds, frames, sharding, profiles
base = {"id": "t", "character": "c", "shots": [{"scene": "a", "motion": "m"}]}
check("minimal shot list loads, gets ids/seconds/preview", vp.load_shotlist(base)["shots"][0]["id"] == "s01" and vp.load_shotlist(base)["preview"] == ["s01"])
check("JSON text accepted", vp.load_shotlist(json.dumps(base))["id"] == "t")
check("missing character rejected", raises(lambda: vp.load_shotlist({"id": "t", "shots": base["shots"]}), "character"))
check("missing motion rejected", raises(lambda: vp.load_shotlist(dict(base, shots=[{"scene": "a"}])), "motion"))
check("duplicate shot id rejected", raises(lambda: vp.load_shotlist(dict(base, shots=[{"id": "a", "scene": "x", "motion": "m"}] * 2)), "duplicate"))
check("seconds > 6 rejected", raises(lambda: vp.load_shotlist(dict(base, shots=[{"scene": "a", "motion": "m", "seconds": 9}])), "seconds"))
check("unknown preview id rejected", raises(lambda: vp.load_shotlist(dict(base, preview=["zz"])), "preview"))
check("bad theme id rejected", raises(lambda: vp.load_shotlist(dict(base, id="a/b")), "id"))
check("init_image allows no scene", vp.load_shotlist(dict(base, shots=[{"init_image": "/x.png", "motion": "m"}]))["shots"][0]["init_image"] == "/x.png")
check("bad stage rejected", raises(lambda: vp.stage_shots(SLS[0], "draft"), "STAGE"))
sl = SLS[0]
check("seeds deterministic", vp.shot_seed(sl, sl["shots"][0]) == vp.shot_seed(vp.load_shotlist(os.path.join(SL_DIR, sl["id"] + ".json")), sl["shots"][0]))
check("seeds differ per shot and per kind", len({vp.shot_seed(sl, s) for s in sl["shots"]}) == len(sl["shots"]) and vp.shot_seed(sl, sl["shots"][0]) != vp.shot_seed(sl, sl["shots"][0], "video"))
check("explicit shot seed honoured", vp.shot_seed(sl, {"id": "x", "seed": 7}) == 7)
check("frames 4k+1 at 16 fps", (vp.frames_for(5), vp.frames_for(3), vp.frames_for(1)) == (81, 49, 17))
jobs = vp.jobs_for(SLS, "full")
for n in (1, 2, 3, 4):
    parts = [vp.shard_jobs(jobs, i, n) for i in range(n)]
    flat = [(a["id"], b["id"]) for p in parts for a, b in p]
    check(f"{n} shard(s): disjoint, complete, balanced", sorted(flat) == sorted((a["id"], b["id"]) for a, b in jobs)
          and len(set(flat)) == len(flat) and max(map(len, parts)) - min(map(len, parts)) <= 1)
check("bad shard index rejected", raises(lambda: vp.shard_jobs(jobs, 2, 2), "SHARD_INDEX"))
check("L4 -> 480p, ~240 s/clip", (vp.pick_profile("L4")["width"], vp.pick_profile("L4")["sec_per_clip"]) == (832, 240))
check("A100 -> 720p", vp.pick_profile("A100-80GB")["height"] == 720)
check("L4 forced 720p is slower", vp.pick_profile("L4", "720p")["sec_per_clip"] > 240 and vp.pick_profile("L4", "720p")["width"] == 1280)
check("bad resolution rejected", raises(lambda: vp.pick_profile("L4", "4k"), "RESOLUTION"))
est = vp.estimate(SLS[:1], "full", 240, 4)
check("estimate: 26 clips over 4 shards = 7 per shard", est["clips_per_shard"] == 7 and est["render_min"] == 28, est)

# ---------------------------------------------------------------- 3. graphs are well-formed
for name, g in (("keyframe", vp.keyframe_graph("p", 1, 1344, 768, "x")), ("video", vp.video_graph("k.png", "p", "n", 1, 832, 480, 81, "x"))):
    links_ok = all(v[0] in g for n in g.values() for v in n["inputs"].values() if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str))
    check(f"{name} graph: every link points at an existing node", links_ok)
    check(f"{name} graph: ends in SaveImage", sum(n["class_type"] == "SaveImage" for n in g.values()) == 1)
vg = vp.video_graph("k.png", "p", "n", 1, 832, 480, 81, "x", files=dict(vp.MODEL_FILES, **vp.LORA_FALLBACK))
check("fallback LoRA names used when asked", vg["3"]["inputs"]["lora_name"].startswith("wan2.2_i2v_lightx2v"))
check("high expert steps 0-2, low expert 2-end", vg["13"]["inputs"]["end_at_step"] == 2 and vg["14"]["inputs"]["start_at_step"] == 2)

# ---------------------------------------------------------------- 4. render against a fake ComfyUI, 2 shards, crash + resume
TMP = tempfile.mkdtemp(prefix="vp-test-")
OUT = os.path.join(TMP, "drive_run")
CO, CI, LOG = os.path.join(TMP, "comfy_out"), os.path.join(TMP, "comfy_in"), os.path.join(TMP, "comfy.log")
PROFILE = dict(vp.pick_profile("L4"), width=160, height=96, kf_width=192, kf_height=112)   # tiny frames: fast test
port = free_port()


def start_fake(crash_on=None):
    env = dict(os.environ, FAKE_COMFY_LOG=LOG)
    if crash_on:
        env["FAKE_COMFY_CRASH_ON"] = crash_on
    p = subprocess.Popen([sys.executable, os.path.join(HERE, "fakes", "comfy_fake.py"), str(port), CO, CI], env=env)
    c = vp.Comfy(f"http://127.0.0.1:{port}", output_dir=CO, timeout_s=120, log=lambda *a: None)
    for _ in range(100):
        if c.ready():
            break
        time.sleep(0.1)
    return p, c


def log_lines():
    return [json.loads(x) for x in open(LOG)] if os.path.exists(LOG) else []


two = [s for s in SLS if s["id"] in ("jiangnan_watertown", "modern_city")]
msgs = []
p, c = start_fake(crash_on="clip_s05")   # modern_city preview has s05, owned by one of the shards
try:
    r0 = vp.render_shard(c, two, "preview", OUT, PROFILE, 0, 2, workdir=os.path.join(TMP, "w0"), log=msgs.append)
    check("shard 1/2 finished its 4 clips", r0["finished"] and len(r0["jobs"]) == 4, r0)
    try:
        vp.render_shard(c, two, "preview", OUT, PROFILE, 1, 2, workdir=os.path.join(TMP, "w1"), log=msgs.append)
        crashed = False
    except Exception:
        crashed = True
    check("shard 2/2 dies mid-way (simulated runtime loss)", crashed)
finally:
    p.kill(); p.wait()
miss = vp.missing_clips(OUT, two, "preview")
check("after the crash some clips are missing", 0 < len(miss) < 8, miss)
check("stitch refuses while clips are missing (names them)", raises(lambda: vp.stitch_all(OUT, two, "preview", wait_min=0, log=msgs.append), miss[0]))
n_before = len(log_lines())
p, c = start_fake()
try:
    r1 = vp.render_shard(c, two, "preview", OUT, PROFILE, 1, 2, workdir=os.path.join(TMP, "w1"), log=msgs.append)
    rerun0 = vp.render_shard(c, two, "preview", OUT, PROFILE, 0, 2, workdir=os.path.join(TMP, "w0"), log=msgs.append)
finally:
    p.kill(); p.wait()
new = [x for x in log_lines()[n_before:] if "prefix" in x]
check("re-run of the crashed shard renders only what is missing", r1["finished"] and len([x for x in new if "/clip_" in x["prefix"]]) == len(miss),
      ([x["prefix"] for x in new], miss))
check("re-running a finished shard renders nothing", rerun0["finished"] and not [x for x in new if x["prefix"].split("/")[-1].split("_")[1] in ("s01", "s08", "s02", "s09")],
      [x["prefix"] for x in new])
check("no clips missing now", vp.missing_clips(OUT, two, "preview") == [])
kfs = glob.glob(os.path.join(OUT, "*", "keyframes", "*.png"))
check("8 keyframes saved (shared folder)", len(kfs) == 8, kfs)
vids = [x for x in log_lines() if x.get("frames", 1) > 1]
check("clips rendered with 81 frames at 160x96", vids and all(x["frames"] == 81 and (x["w"], x["h"]) == (160, 96) for x in vids))
check("ComfyUI /free between keyframe and video phases", any("free" in x for x in log_lines()))
d = vp.ffprobe_duration(vp.clip_path(OUT, two[0], vp.stage_shots(two[0], "preview")[0]))
check("clip is 81 frames @16 fps (~5.06 s)", abs(d - 81 / 16) < 0.1, d)
prog = json.load(open(os.path.join(OUT, "progress", "preview_shard1of2.json")))
check("progress file per shard, all done", prog["finished"] and all(v == "done" for v in prog["jobs"].values()))

# ---------------------------------------------------------------- 5. stitch
LOCAL = os.path.join(TMP, "content_output")
res = vp.stitch_all(OUT, two, "preview", local_dir=LOCAL, width=320, height=180, fps=24, xfade=0.5, log=msgs.append)
for tid, path in res.items():
    dur = vp.ffprobe_duration(path)
    want = 4 * 81 / 16 - 3 * 0.5
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path], capture_output=True, text=True).stdout)
    v = [s for s in info["streams"] if s["codec_type"] == "video"][0]
    check(f"{tid}: preview_final.mp4 ~{want:.2f}s with crossfades", abs(dur - want) < 0.25, dur)
    check(f"{tid}: 320x180 @24fps h264, no audio", (v["width"], v["height"], v["r_frame_rate"], v["codec_name"]) == (320, 180, "24/1", "h264")
          and not [s for s in info["streams"] if s["codec_type"] == "audio"], v)
    check(f"{tid}: local copy written", os.path.exists(os.path.join(LOCAL, f"{tid}_preview_final.mp4")))
amb = vp.stitch_theme(OUT, two[0], "preview", width=320, height=180, audio="ambient", log=msgs.append)
info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", amb], capture_output=True, text=True).stdout)
check("ambient audio track option", any(s["codec_type"] == "audio" for s in info["streams"]))
cli = subprocess.run([sys.executable, os.path.join(HERE, "..", "video_pipeline.py"), "stitch", "--out", OUT, "--stage", "preview",
                      "--width", "320", "--height", "180", "--shotlists"] + [os.path.join(SL_DIR, f"{s['id']}.json") for s in two],
                     capture_output=True, text=True)
check("CLI stitch (CPU runtime path)", cli.returncode == 0, cli.stderr[-500:])
os.remove(vp.clip_path(OUT, two[1], vp.stage_shots(two[1], "preview")[2]))
t0 = time.time()
miss = vp.wait_for_clips(OUT, two, "preview", wait_min=0.02, poll_s=0.3, log=msgs.append)
check("wait_for_clips waits then reports the missing clip", len(miss) == 1 and time.time() - t0 >= 1.0, miss)

# ---------------------------------------------------------------- 6. comfy_proxy: key required on every route
import importlib.util
have_aiohttp = importlib.util.find_spec("aiohttp") is not None
if have_aiohttp:
    kf = os.path.join(TMP, "key")
    KEY = "clk-" + os.urandom(8).hex()   # random per run; never a real key
    open(kf, "w").write(KEY)
    port2 = free_port()
    p, c = start_fake()
    px = subprocess.Popen([sys.executable, os.path.join(HERE, "..", "comfy_proxy.py")],
                          env=dict(os.environ, COMFY_UPSTREAM=f"http://127.0.0.1:{port}", PROXY_PORT=str(port2), KEY_FILE=kf))

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    op = urllib.request.build_opener(NoRedirect)

    def get(path, headers=None):
        try:
            r = op.open(urllib.request.Request(f"http://127.0.0.1:{port2}{path}", headers=headers or {}), timeout=10)
            return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read()
    try:
        for _ in range(100):
            try:
                if get("/health")[0] == 200:
                    break
            except Exception:
                time.sleep(0.1)
        check("proxy: /health open", get("/health")[0] == 200)
        for path in ("/", "/system_stats", "/history/x", "/ws", "/view?filename=a.png", "/api/prompt"):
            check(f"proxy: {path} without key -> 401", get(path)[0] == 401)
        check("proxy: wrong key -> 401", get("/?key=nope")[0] == 401)
        code, hdr, _ = get(f"/?key={KEY}")
        cookie = hdr.get("Set-Cookie", "")
        check("proxy: ?key=<KEY> -> 302 + HttpOnly cookie", code == 302 and "HttpOnly" in cookie and "SameSite=Strict" in cookie, (code, cookie))
        check("proxy: cookie grants access", get("/system_stats", {"Cookie": cookie.split(";")[0]})[0] == 200)
        check("proxy: Bearer key grants access", get("/system_stats", {"Authorization": f"Bearer {KEY}"})[0] == 200)
        check("proxy: wrong Bearer -> 401", get("/system_stats", {"Authorization": "Bearer clk-wrong"})[0] == 401)
    finally:
        px.kill(); p.kill(); px.wait(); p.wait()
else:
    print("SKIP proxy tests (aiohttp not installed)")

shutil.rmtree(TMP, ignore_errors=True)
print("\nVIDEO PIPELINE TESTS:", "PASS" if not FAILS else f"FAIL ({len(FAILS)}): {FAILS}")
sys.exit(1 if FAILS else 0)
