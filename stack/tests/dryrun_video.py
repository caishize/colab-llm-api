"""Run notebooks/deploy_comfyui_video.ipynb end to end WITHOUT a GPU or ComfyUI, once per scenario.

Fakes: nvidia-smi (tests/fakes), a fake ComfyUI HTTP API (tests/fakes/comfy_fake.py, makes real PNG frames with
ffmpeg), google.colab (drive.mount just creates the folder). Install and download cells are skipped; /content is
redirected to a temp dir. Real: video_pipeline.py, the shot lists, ffmpeg encoding and stitching.

  python dryrun_video.py              # all scenarios (cpu-stitch reuses the output of l4-preview-2shards)
"""
import json, os, shutil, socket, subprocess, sys, tempfile, time, traceback, types

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
FAKES = os.path.join(HERE, "fakes")
NB = os.path.join(HERE, "..", "..", "notebooks", "deploy_comfyui_video.ipynb")
sys.path.insert(0, os.path.join(HERE, ".."))
import video_pipeline as vp   # noqa: E402

GPUS = {"T4": ("Tesla T4", 15360, "7.5"), "L4": ("NVIDIA L4", 23034, "8.9"), "A100-80GB": ("NVIDIA A100-SXM4-80GB", 81920, "8.0")}
TMP = tempfile.mkdtemp(prefix="video-dryrun-")
ROOT = os.path.join(TMP, "content")
CUSTOM = {"id": "custom_demo", "character": "A 25-year-old Chinese woman with a soft oval face", "outfit": "a white linen shirt",
          "shots": [{"scene": "by a lake", "motion": "she smiles"}, {"scene": "in a tea field", "motion": "she walks", "seconds": 4},
                    {"scene": "at sunset", "motion": "she turns", "seconds": 3}]}


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def fake_colab():
    g = types.ModuleType("google"); c = types.ModuleType("google.colab")
    drive = types.SimpleNamespace(mount=lambda p: os.makedirs(os.path.join(p, "MyDrive"), exist_ok=True))
    c.drive, c.runtime, c.userdata = drive, types.SimpleNamespace(unassign=lambda: None), types.SimpleNamespace(get=lambda k: "")
    g.colab = c
    sys.modules.update({"google": g, "google.colab": c})


def run_nb(gpu, overrides, label):
    """Execute the notebook; returns (ns, error_text, fake-ComfyUI log lines, printed lines)."""
    os.makedirs(ROOT, exist_ok=True)
    env_backup = dict(os.environ)
    fake_colab()
    log = os.path.join(TMP, f"comfy-{label}.log")
    port = free_port()
    if gpu:
        n, mib, cc = GPUS[gpu]
        os.environ.update(FAKE_GPU_NAME=n, FAKE_GPU_MIB=str(mib), FAKE_GPU_CC=cc, FAKE_GPU_DIR=os.path.join(TMP, "gpu"),
                          PATH=FAKES + ":" + env_backup["PATH"])
        os.makedirs(os.path.join(TMP, "gpu"), exist_ok=True)
    else:   # CPU runtime: no nvidia-smi at all
        os.environ["PATH"] = ":".join(p for p in env_backup["PATH"].split(":") if not os.path.exists(os.path.join(p, "nvidia-smi")))
    open(f"{TMP}/meminfo", "w").write("MemTotal:       55000000 kB\n")
    fake = None
    ns, err, printed = {"__name__": "__main__"}, "", []

    def tee(*a, **k):
        printed.append(" ".join(str(x) for x in a)); print(*a, **k)
    ns["print"] = tee
    try:
        for i, c in enumerate(nbformat.read(NB, as_version=4).cells):
            if c.cell_type != "code":
                continue
            src = c.source.replace("/content", ROOT).replace("/proc/meminfo", f"{TMP}/meminfo")
            if src.startswith("%%writefile"):
                first, body = src.split("\n", 1)
                os.makedirs(os.path.dirname(first.split()[1]), exist_ok=True)
                open(first.split()[1], "w").write(body); continue
            if "\"git\", \"clone\"" in src:         # install cell
                continue
            if "hf_hub_download" in src:            # download cell
                ns["FILES"] = dict(vp.MODEL_FILES); continue
            if "main.py" in src:                    # start ComfyUI -> fake ComfyUI
                if ns.get("NEED_RENDER"):
                    cdir = ns["COMFY_DIR"]
                    fake = subprocess.Popen([sys.executable, os.path.join(FAKES, "comfy_fake.py"), str(port), f"{cdir}/output", f"{cdir}/input"],
                                            env=dict(os.environ, FAKE_COMFY_LOG=log))
                    ns["COMFY"] = ns["vp"].Comfy(f"http://127.0.0.1:{port}", output_dir=f"{cdir}/output", timeout_s=300)
                    for _ in range(100):
                        if ns["COMFY"].ready():
                            break
                        time.sleep(0.1)
                continue
            exec(compile(src, f"cell{i}", "exec"), ns)
            if "MODE = \"all\"" in src:
                ns.update(overrides)
                ns["RUN_ID"] = overrides.get("RUN_ID") or f"{ns['STAGE']}-v1"
    except Exception:
        err = traceback.format_exc()
    finally:
        if fake:
            fake.kill(); fake.wait()
        os.environ.clear(); os.environ.update(env_backup)
    lines = [json.loads(x) for x in open(log)] if os.path.exists(log) else []
    return ns, err, lines, printed


def drive_out(run_id):
    return os.path.join(ROOT, "drive", "MyDrive", "colab-llm-api", "video", run_id)


def frames_lines(lines):
    return [x for x in lines if "frames" in x]


def scenario(name):
    res = {}
    two = ["jiangnan_watertown", "modern_city"]
    if name == "l4-preview-2shards":
        common = dict(STAGE="preview", THEMES=two, SHARD_COUNT=2, STITCH_WAIT_MIN=0.2, RUN_ID="dry-preview")
        ns1, e1, l1, o1 = run_nb("L4", dict(common, SHARD_INDEX=1), "s1")
        res["shard 2/2 ran without error"] = not e1
        res["shard 2/2 rendered 4 clips at 832x480, 81 frames"] = len([x for x in l1 if x.get("frames") == 81 and (x["w"], x["h"]) == (832, 480)]) == 4
        res["shard 2/2 did not stitch (not shard 0)"] = not ns1.get("FINALS")
        ns0, e0, l0, o0 = run_nb("L4", dict(common, SHARD_INDEX=0), "s0")
        res["shard 1/2 ran without error"] = not e0
        res["shard 1/2 rendered the other 4 clips"] = len([x for x in l0 if x.get("frames") == 81]) == 4
        res["keyframes at 1344x768"] = all((x["w"], x["h"]) == (1344, 768) for x in frames_lines(l0 + l1) if x["frames"] == 1)
        out = drive_out("dry-preview")
        for t in two:
            d = vp.ffprobe_duration(os.path.join(out, t, "preview_final.mp4"))
            res[f"{t}: preview_final.mp4 on Drive, ~18.75 s"] = abs(d - (4 * 81 / 16 - 1.5)) < 0.3
        res["'ALL DONE' printed by shard 0"] = any("ALL DONE" in x for x in o0)
        res["local copies in /content/output"] = all(os.path.exists(os.path.join(ROOT, "output", f"{t}_preview_final.mp4")) for t in two)
        if e0 or e1:
            print(e0 or e1)
    elif name == "cpu-stitch":
        os.remove(os.path.join(drive_out("dry-preview"), "jiangnan_watertown", "preview_final.mp4"))
        ns, e, lines, o = run_nb(None, dict(MODE="stitch", STAGE="preview", THEMES=two, SHARD_COUNT=2, RUN_ID="dry-preview"), "cpu")
        res["stitch on a CPU runtime ran without error"] = not e
        res["no ComfyUI started, nothing rendered"] = not lines and ns.get("COMFY") is None
        res["final rebuilt on Drive"] = vp.ffprobe_duration(os.path.join(drive_out("dry-preview"), "jiangnan_watertown", "preview_final.mp4")) > 18
        if e:
            print(e)
    elif name == "t4-custom-single":
        p = os.path.join(TMP, "custom.json"); json.dump(CUSTOM, open(p, "w"))
        ns, e, lines, o = run_nb("T4", dict(STAGE="full", SHOT_LIST=p, USE_DRIVE=False, AUDIO="ambient", RUN_ID="t4"), "t4")
        res["T4 single runtime ran without error"] = not e
        res["frames per clip follow seconds (81/65/49)"] = sorted(x["frames"] for x in frames_lines(lines) if x["frames"] > 1) == [49, 65, 81]
        f = os.path.join(ROOT, "output", "final.mp4")
        res["/content/output/final.mp4 written (~11.2 s)"] = abs(vp.ffprobe_duration(f) - ((81 + 65 + 49) / 16 - 1.0)) < 0.3
        info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", f], capture_output=True, text=True).stdout or "{}")
        vs = [s for s in info.get("streams", []) if s["codec_type"] == "video"]
        res["1280x720 @24 fps with ambient audio"] = bool(vs) and (vs[0]["width"], vs[0]["height"], vs[0]["r_frame_rate"]) == (1280, 720, "24/1") \
            and any(s["codec_type"] == "audio" for s in info["streams"])
        res["no High-RAM warning at 55 GB"] = not any("高 RAM" in x for x in o)
        if e:
            print(e)
    elif name == "a100-720p":
        p = os.path.join(TMP, "custom2.json"); json.dump(dict(CUSTOM, id="a100_demo", shots=CUSTOM["shots"][:2]), open(p, "w"))
        ns, e, lines, o = run_nb("A100-80GB", dict(STAGE="full", SHOT_LIST=p, USE_DRIVE=True, RUN_ID="a100"), "a100")
        fl = frames_lines(lines)
        res["A100 ran without error"] = not e
        res["A100 renders 1280x720, keyframes 1536x864"] = len(fl) == 4 and all((x["w"], x["h"]) == ((1280, 720) if x["frames"] > 1 else (1536, 864)) for x in fl)
        ns2, e2, lines2, o2 = run_nb("A100-80GB", dict(STAGE="full", SHOT_LIST=p, USE_DRIVE=True, RUN_ID="a100"), "a100b")
        res["re-run skips everything already rendered"] = not e2 and not frames_lines(lines2) and not ns2.get("NEED_RENDER")
        if e or e2:
            print(e or e2)
    elif name == "shards-need-drive":
        ns, e, lines, o = run_nb("L4", dict(SHARD_COUNT=2, USE_DRIVE=False), "nodrive")
        res["SHARD_COUNT>1 without Drive is refused"] = "USE_DRIVE=True" in e
    elif name == "render-needs-gpu":
        ns, e, lines, o = run_nb(None, dict(MODE="render", THEMES=["modern_city"], RUN_ID="nogpu"), "nogpu")
        res["render on a CPU runtime is refused with a hint"] = "没有 GPU" in e and not lines
    return res


ORDER = ["l4-preview-2shards", "cpu-stitch", "t4-custom-single", "a100-720p", "shards-need-drive", "render-needs-gpu"]
if __name__ == "__main__":
    names = sys.argv[1:] or ORDER
    allok = True
    for n in names:
        print(f"\n==================== {n} ====================", flush=True)
        r = scenario(n)
        good = bool(r) and all(r.values())
        allok &= good
        for k, v in r.items():
            print(("  PASS " if v else "  FAIL ") + k)
        print("SCENARIO", n, "PASS" if good else "FAIL", flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
    print("\nDRYRUN RESULT:", "PASS" if allok else "FAIL")
    sys.exit(0 if allok else 1)
