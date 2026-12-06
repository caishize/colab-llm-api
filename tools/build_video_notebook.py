"""Build notebooks/deploy_comfyui_video.ipynb: ComfyUI + Z-Image-Turbo keyframes + Wan 2.2 I2V (4-step) on a
Colab GPU, shot list -> clips -> crossfaded mp4 on Google Drive, optionally split across several runtimes.

Usage: python tools/build_video_notebook.py
video_pipeline.py, comfy_proxy.py, planner.py (GPU detection) and the demo shot lists are embedded as %%writefile
cells. Offline tests: stack/tests/test_video_pipeline.py, stack/tests/dryrun_video.py,
stack/tests/validate_comfy_graphs.py (needs a ComfyUI checkout).
"""
import glob
import hashlib
import os
import sys

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STACK_SRC = os.path.join(ROOT, "stack")
NB_NAME = "deploy_comfyui_video.ipynb"
sys.path.insert(0, STACK_SRC)
import video_pipeline as vp  # noqa: E402

SL_FILES = sorted(glob.glob(os.path.join(STACK_SRC, "video_shotlists", "*.json")))
SLS = [vp.load_shotlist(p) for p in SL_FILES]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


def writefile(src_path, dst):
    body = open(src_path, encoding="utf-8").read().rstrip("\n")
    cells.append(nbf.v4.new_code_cell(f"%%writefile {dst}\n{body}\n"))


THEMES_MD = "\n".join(f"| `{s['id']}` | {s['title_zh']} / {s['title']} | {len(s['shots'])} | {', '.join(s['preview'])} |" for s in SLS)
L4 = vp.pick_profile("L4")["sec_per_clip"]


def est_row(label, sls, stage):
    return f"| {label} | " + " | ".join(f"~{vp.estimate(sls, stage, L4, n)['total_min']} min" for n in (1, 2, 3, 4)) + " |"


EST_MD = "\n".join([
    "| 任务 job | 1× L4 | 2× L4 | 3× L4 | 4× L4 |", "|---|---|---|---|---|",
    est_row("预览：4 个主题 × 4 镜 / preview, 4 themes × 4 shots (16 clips)", SLS, "preview"),
    est_row("完整：1 个主题 26 镜 / full, 1 theme (26 clips, ~2 min)", SLS[:1], "full"),
    est_row("完整：2 个主题 / full, 2 themes (52 clips)", SLS[:2], "full"),
])

md(rf"""
# ComfyUI 视频生成：分镜表 → 自然的东方美女短片（可多张卡并行）/ ComfyUI video: shot list → clips → one mp4

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caishize/colab-llm-api/blob/main/notebooks/{NB_NAME})

**流程：** 每个镜头先用 **Z-Image-Turbo** 生成一张写实关键帧（固定人物描述 + 固定种子），再用 **Wan 2.2 I2V A14B（fp8）+ lightx2v 4 步 LoRA** 把关键帧变成 5 秒视频，最后用 ffmpeg 交叉淡化拼成一个 mp4，存到 Google Drive。
镜头之间互不依赖，所以可以开几个 Colab 运行时，各渲染一部分（`SHARD_INDEX` / `SHARD_COUNT`），片段写到同一个 Drive 文件夹，最后拼接。

**用法：** 运行时类型选 **L4**（T4 也能跑但慢 3–4 倍，需高 RAM）→ 改 ① → `全部运行 / Run all`：安装 → 下载模型（约 57 GB）→ 渲染 → 拼接 → 存到 Drive。
② 会弹出 Google Drive 授权。完成时最后会打印 `✅ 全部完成 / ALL DONE` 和视频路径。

**两阶段：** 先 `STAGE="preview"`（每个主题 4 镜，约 19 秒）比较自然度 → 再对最好的 1–2 个主题跑 `STAGE="full"`（26 镜，约 2 分钟）。

| 主题 theme | 内容 | 镜头 | 预览镜头 |
|---|---|---|---|
{THEMES_MD}

**并行：** 开 N 个标签页（每个一个运行时，同一个 Google 账号），① 里 `RUN_ID`、`STAGE`、`THEMES` 相同，`SHARD_COUNT=N`，`SHARD_INDEX` 分别为 0…N−1。
`SHARD_INDEX=0` 那个渲染完会等其它分片（最多 `STITCH_WAIT_MIN` 分钟）再拼接；也可以之后在任何运行时（CPU 即可）用 `MODE="stitch"` 拼接。哪个分片断了，原样重跑它即可（已完成的片段会跳过）。

**预计耗时（L4，480p 渲染、拼接时放大到 720p；每 5 秒片段约 {L4 // 60} 分钟是根据社区数据的估算，含约 20 分钟安装+下载，未在真卡上测过）：**

{EST_MD}

> ⚠️ 这个 Notebook 只在**假 GPU / 假 ComfyUI** 上完整演练过（`stack/tests/dryrun_video.py`），ComfyUI 图在真实 ComfyUI v0.47.0（CPU）上做过校验（`validate_comfy_graphs.py`），**还没有在真卡上生成过视频**。人物一致性靠同一段人物描述 + 固定种子，接近但不保证完全一致。
> 模型许可：Wan 2.2、Z-Image-Turbo 为 Apache-2.0；lightx2v LoRA 来自 Kijai/WanVideo_comfy 的重打包（原始发布为 Apache-2.0）。请勿生成真实人物的肖像或不当内容。
""")

md("## ① 配置（只需改这里）")
code(r'''
import os, sys, re, json, time, shutil, secrets, signal, subprocess, urllib.request

MODE = "all"            # "all" = 渲染本分片，然后（如果片段齐了）拼接 | "render" = 只渲染 | "stitch" = 只拼接（CPU 运行时也行）
STAGE = "preview"       # "preview" = 每个主题 4 镜（约 19 秒）| "full" = 每个主题 26 镜（约 2 分钟）
THEMES = ["jiangnan_watertown", "modern_city", "teahouse_bookstore", "mountain_lake"]   # 内置主题，见上表
SHOT_LIST = ""          # 可选：自己的分镜表 JSON 路径或 URL（会替换 THEMES），格式见 docs/video.md
RUN_ID = ""             # 留空 = f"{STAGE}-v1"；并行的几个运行时必须一样；换个名字 = 从头重新生成
SHARD_INDEX, SHARD_COUNT = 0, 1   # 并行：N 个运行时，SHARD_COUNT=N，SHARD_INDEX=0..N-1
RESOLUTION = "auto"     # auto（T4/L4 480p，A100/H100/G4 720p）| "480p" | "720p"
USE_DRIVE = True        # 片段和成片写到 Google Drive（并行时必须 True）
DRIVE_DIR = "/content/drive/MyDrive/colab-llm-api/video"
STITCH_WAIT_MIN = 120   # 拼接前最多等其它分片多少分钟（MODE="stitch"，以及 MODE="all" 时的 SHARD_INDEX=0）
OUTPUT_W, OUTPUT_H, OUTPUT_FPS = 1280, 720, 24
XFADE = 0.5             # 镜头间交叉淡化秒数
AUDIO = "none"          # "none" = 无声 | "ambient" = 生成一段很轻的环境底噪（无版权问题）
STEPS, CFG_HIGH = 4, 1.0  # 4 步 LoRA 的默认值；CFG_HIGH>1 让负面提示词在高噪声阶段生效（更慢）
EXPOSE_UI = False       # True = 用 Key 保护的 Cloudflare 隧道打开 ComfyUI 界面（默认不开放）
COMFY_TAG = "v0.47.0"   # ComfyUI 版本（图在这个版本上校验过）

RUN_ID = RUN_ID or f"{STAGE}-v1"
VIDEO, COMFY_DIR, LOCAL_OUT = "/content/video", "/content/ComfyUI", "/content/output"
for d in (VIDEO, f"{VIDEO}/shotlists", f"{VIDEO}/logs", LOCAL_OUT):
    os.makedirs(d, exist_ok=True)
COMFY_PORT, PROXY_PORT = 8188, 8189
PROCS = {}
HF_TOKEN = os.environ.get("HF_TOKEN", "")
try:
    from google.colab import userdata
    HF_TOKEN = userdata.get("HF_TOKEN") or HF_TOKEN
except Exception:
    pass

def run(cmd, check=True, cwd=None):
    print("$", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)))
    p = subprocess.Popen(cmd, shell=isinstance(cmd, str), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=cwd)
    for line in p.stdout:
        print(line, end="")
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"命令失败 (exit {rc}): {cmd}")
    return rc

def tail(path, n=60):
    try:
        return "".join(open(path, errors="replace").readlines()[-n:])
    except FileNotFoundError:
        return f"(找不到 {path})"

assert MODE in ("all", "render", "stitch"), "MODE 必须是 all / render / stitch"
assert 0 <= SHARD_INDEX < SHARD_COUNT, "需要 0 <= SHARD_INDEX < SHARD_COUNT"
print(f"MODE={MODE} STAGE={STAGE} RUN_ID={RUN_ID} shard {SHARD_INDEX + 1}/{SHARD_COUNT}")
''')

md("## ② 挂载 Google Drive（片段、关键帧和成片都存这里，几个运行时共享）")
code(r'''
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = f"{DRIVE_DIR}/{RUN_ID}"
else:
    if SHARD_COUNT > 1:
        raise RuntimeError("并行（SHARD_COUNT>1）需要 USE_DRIVE=True：各运行时只能通过 Drive 共享片段")
    OUT = f"{LOCAL_OUT}/{RUN_ID}"
os.makedirs(OUT, exist_ok=True)
print("输出目录 / output dir:", OUT)
''')

md("## ③ 写入流水线脚本和内置分镜表")
writefile(os.path.join(STACK_SRC, "planner.py"), "/content/video/planner.py")
writefile(os.path.join(STACK_SRC, "video_pipeline.py"), "/content/video/video_pipeline.py")
writefile(os.path.join(STACK_SRC, "comfy_proxy.py"), "/content/video/comfy_proxy.py")
for p in SL_FILES:
    writefile(p, f"/content/video/shotlists/{os.path.basename(p)}")

md("## ④ 读分镜表、识别 GPU、估算时间")
code(r'''
sys.path.insert(0, VIDEO)
import importlib, planner, video_pipeline as vp
importlib.reload(planner); importlib.reload(vp)

if SHOT_LIST:
    _src = SHOT_LIST
    if re.match(r"https?://", SHOT_LIST):
        _src = urllib.request.urlopen(SHOT_LIST, timeout=30).read().decode("utf-8")
    SHOTLISTS = [vp.load_shotlist(_src)]
else:
    SHOTLISTS = [vp.load_shotlist(f"{VIDEO}/shotlists/{t}.json") for t in THEMES]
ALL_JOBS = vp.jobs_for(SHOTLISTS, STAGE)
MY_JOBS = vp.shard_jobs(ALL_JOBS, SHARD_INDEX, SHARD_COUNT)
TODO = [(sl, s) for sl, s in MY_JOBS if not vp.clip_ok(vp.clip_path(OUT, sl, s))]
print(f"主题 themes: {[s['id'] for s in SHOTLISTS]} | 本阶段共 {len(ALL_JOBS)} 个片段 | 本分片 {len(MY_JOBS)} 个，其中待渲染 {len(TODO)} 个")

GPU_LABEL, PROFILE = None, None
NEED_RENDER = MODE in ("all", "render") and bool(TODO)
if MODE in ("all", "render"):
    try:
        _o = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        _o = ""
    if not _o:
        raise RuntimeError("没有 GPU：代码执行程序 → 更改运行时类型 → 选 L4（或 T4）。只想拼接可设 MODE='stitch'。")
    _f = [x.strip() for x in _o.splitlines()[0].split(",")]
    _name, _mib, _cc = _f[0], _f[1], _f[-1]
    GPU_LABEL = planner.gpu_label({"name": _name, "total_gib": int(_mib) / 1024})
    PROFILE = vp.pick_profile(GPU_LABEL, RESOLUTION)
    _ram = int(open("/proc/meminfo").read().split()[1]) / 1024 ** 2
    print(f"GPU: {_name} ({GPU_LABEL}, {int(_mib) / 1024:.0f} GiB, sm_{_cc.replace('.', '')}) | 主机内存 {_ram:.0f} GiB")
    print(f"渲染 {PROFILE['width']}x{PROFILE['height']}，关键帧 {PROFILE['kf_width']}x{PROFILE['kf_height']}；{PROFILE['note']}")
    if _ram < 40:
        print("⚠️ 主机内存 < 40 GiB：Wan 14B 两个专家模型要在内存里换入换出，可能被系统杀掉。请在「更改运行时类型」里打开高 RAM。")
    e = vp.estimate([sl for sl in SHOTLISTS], STAGE, PROFILE["sec_per_clip"], SHARD_COUNT)
    print(f"估算：本分片约 {len(TODO)} × {PROFILE['sec_per_clip'] // 60} 分钟 ≈ {len(TODO) * PROFILE['sec_per_clip'] / 60:.0f} 分钟渲染 + 约 20 分钟安装/下载（社区数据估算，未实测）")
''')

md("## ⑤ 安装 ComfyUI（只拼接时跳过）")
code(r'''
if NEED_RENDER:
    if not os.path.exists(f"{COMFY_DIR}/main.py"):
        run(["git", "clone", "--depth", "1", "--branch", COMFY_TAG, "https://github.com/Comfy-Org/ComfyUI.git", COMFY_DIR])
    _req = [l for l in open(f"{COMFY_DIR}/requirements.txt").read().splitlines()
            if l.strip() and not l.startswith("#") and not re.match(r"^(torch|torchvision|torchaudio)\b", l)]
    open(f"{VIDEO}/comfy-req.txt", "w").write("\n".join(_req) + "\n")
    run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{VIDEO}/comfy-req.txt", "huggingface_hub[hf_xet]"])
    import torch
    print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU OK:", torch.cuda.is_available())
if shutil.which("ffmpeg") is None:
    run("apt-get -qq update && apt-get -qq install -y ffmpeg")
''')

md("## ⑥ 下载模型到 ComfyUI/models（约 57 GB，Colab 本地盘；中断重跑会续传）")
code(r'''
FILES = dict(vp.MODEL_FILES)
if NEED_RENDER:
    from huggingface_hub import hf_hub_download
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    _free = shutil.disk_usage("/content").free / 1e9
    _need = sum(v[3] for v in FILES.values())
    print(f"本地盘剩余 {_free:.0f} GB，需要约 {_need:.0f} GB")
    def fetch(key, spec):
        repo, path, folder, size = spec
        dst = f"{COMFY_DIR}/models/{folder}/{os.path.basename(path)}"
        if os.path.exists(dst) and os.path.getsize(dst) > size * 0.9e9:
            return dst
        t0 = time.time()
        p = hf_hub_download(repo, path, local_dir=f"{VIDEO}/hf", token=HF_TOKEN or None)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(p, dst)
        print(f"  {key}: {os.path.basename(path)} ({size:.1f} GB, {time.time() - t0:.0f}s)")
        return dst
    for key, spec in list(FILES.items()):
        try:
            fetch(key, spec)
        except Exception as e:
            if key in vp.LORA_FALLBACK:
                print(f"  {key}: 下载失败（{e}），改用 Comfy-Org 的 v1 版 LoRA")
                FILES[key] = vp.LORA_FALLBACK[key]
                fetch(key, FILES[key])
            else:
                raise
    print("✅ 模型就绪")
''')

md("## ⑦ 启动 ComfyUI（只监听 127.0.0.1；`EXPOSE_UI=True` 时才经 Key 保护的隧道开放界面）")
code(r'''
COMFY = None
if NEED_RENDER:
    _log = f"{VIDEO}/logs/comfyui.log"
    if not vp.Comfy(f"http://127.0.0.1:{COMFY_PORT}").ready():
        PROCS["comfyui"] = subprocess.Popen([sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(COMFY_PORT),
                                             "--disable-auto-launch", "--preview-method", "none"],
                                            cwd=COMFY_DIR, stdout=open(_log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    COMFY = vp.Comfy(f"http://127.0.0.1:{COMFY_PORT}", output_dir=f"{COMFY_DIR}/output", timeout_s=3600)
    for _ in range(300):
        if COMFY.ready():
            break
        if "comfyui" in PROCS and PROCS["comfyui"].poll() is not None:
            print(tail(_log)); raise RuntimeError("ComfyUI 启动失败，见上方日志")
        time.sleep(2)
    else:
        print(tail(_log)); raise TimeoutError("ComfyUI 10 分钟内没有就绪")
    print("✅ ComfyUI 就绪:", json.loads(urllib.request.urlopen(f"http://127.0.0.1:{COMFY_PORT}/system_stats").read())["system"].get("comfyui_version"))
    if EXPOSE_UI:
        KEY_FILE = f"{VIDEO}/COMFY_KEY.txt"
        if not os.path.exists(KEY_FILE):
            fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.write(fd, ("clk-" + secrets.token_urlsafe(24)).encode()); os.close(fd)
        _env = dict(os.environ, COMFY_UPSTREAM=f"http://127.0.0.1:{COMFY_PORT}", PROXY_PORT=str(PROXY_PORT), KEY_FILE=KEY_FILE)
        PROCS["proxy"] = subprocess.Popen([sys.executable, f"{VIDEO}/comfy_proxy.py"], env=_env, stdout=open(f"{VIDEO}/logs/proxy.log", "w"),
                                          stderr=subprocess.STDOUT, start_new_session=True)
        if shutil.which("cloudflared") is None:
            run("curl -fsSL -o /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared")
        PROCS["tunnel"] = subprocess.Popen(["cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PROXY_PORT}"],
                                           stdout=open(f"{VIDEO}/logs/tunnel.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
        _url = None
        for _ in range(60):
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", tail(f"{VIDEO}/logs/tunnel.log", 200))
            if m:
                _url = m.group(0); break
            time.sleep(2)
        print("ComfyUI 界面（只在这里打印 Key，勿外传）:", f"{_url}/?key={open(KEY_FILE).read().strip()}" if _url else "隧道没起来，见 logs/tunnel.log")
''')

md("## ⑧ 渲染本分片（先关键帧，再视频；已存在的跳过，断了重跑本 Cell 即可）")
code(r'''
RENDER_RESULT = None
if NEED_RENDER:
    t0 = time.time()
    RENDER_RESULT = vp.render_shard(COMFY, SHOTLISTS, STAGE, OUT, PROFILE, SHARD_INDEX, SHARD_COUNT, files=FILES,
                                    workdir=f"{VIDEO}/work", video_opts={"steps": STEPS, "split": STEPS // 2, "cfg_high": CFG_HIGH})
    print(f"✅ 本分片渲染完成 / shard {SHARD_INDEX + 1}/{SHARD_COUNT} rendered in {(time.time() - t0) / 60:.0f} min")
elif MODE in ("all", "render"):
    print("本分片没有需要渲染的片段（都已存在）")
''')

md("## ⑨ 拼接成片（交叉淡化，统一分辨率/帧率），复制到 Drive 和 /content/output")
code(r'''
FINALS = {}
_miss = vp.missing_clips(OUT, SHOTLISTS, STAGE)
_wait = STITCH_WAIT_MIN if (MODE == "stitch" or (MODE == "all" and SHARD_INDEX == 0)) else 0
if MODE == "render":
    print("MODE=render：不拼接。")
elif _miss and _wait == 0:
    print(f"还缺 {len(_miss)} 个片段（其它分片在渲染）。SHARD_INDEX=0 的运行时会等它们；或之后用 MODE='stitch' 拼接。")
else:
    FINALS = vp.stitch_all(OUT, SHOTLISTS, STAGE, wait_min=_wait, local_dir=LOCAL_OUT, width=OUTPUT_W, height=OUTPUT_H,
                           fps=OUTPUT_FPS, xfade=XFADE, audio=AUDIO)
    if len(FINALS) == 1:
        shutil.copyfile(next(iter(FINALS.values())), f"{LOCAL_OUT}/final.mp4")
    print("\n✅ 全部完成 / ALL DONE")
    for tid, p in FINALS.items():
        print(f"   {tid}: {p}")
    print(f"   本地副本 local copies: {LOCAL_OUT}/")
''')

md("## ⑩ 停止与清理（单独运行；把 `STOP_NOW` 改成 `True`）")
code(r'''
STOP_NOW = False
UNASSIGN_RUNTIME = True
if not STOP_NOW:
    print("已锁定：确认片段/成片都在 Drive 之后，把 STOP_NOW 改成 True 再单独运行本 Cell。")
else:
    for name, p in list(PROCS.items()):
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM); print("stopped", name)
        except Exception as e:
            print("stop failed", name, e)
    if UNASSIGN_RUNTIME:
        from google.colab import runtime
        runtime.unassign()
''')

nb = nbf.v4.new_notebook()
for _i, _c in enumerate(cells):
    _c["id"] = hashlib.sha1(f"{NB_NAME}:{_i}".encode()).hexdigest()[:8]
nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"name": NB_NAME, "provenance": [], "machine_shape": "hm", "gpuType": "L4"},
                  "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}
nbf.validate(nb)
out = os.path.join(ROOT, "notebooks", NB_NAME)
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
