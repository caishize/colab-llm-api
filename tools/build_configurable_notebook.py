"""Build notebooks/deploy_configurable.ipynb: pick models by config/preset; stack/planner.py fits them to the GPU.

Usage: python tools/build_configurable_notebook.py
The planner (stack/planner.py), gateway and service scripts are embedded as %%writefile cells, so the notebook is
self-contained in Colab. Offline tests: stack/tests/test_planner.py, stack/tests/dryrun_configurable.py.
"""
import hashlib
import os
import sys

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STACK_SRC = os.path.join(ROOT, "stack")
NB_NAME = "deploy_configurable.ipynb"
sys.path.insert(0, STACK_SRC)
import planner  # noqa: E402

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


def writefile(src_name, dst):
    body = open(os.path.join(STACK_SRC, src_name)).read().rstrip("\n")
    cells.append(nbf.v4.new_code_cell(f"%%writefile {dst}\n{body}\n"))


_rows = planner.fit_table()
_gpus = list(planner.COLAB_GPUS)
FIT_MD = "| 预设 preset | " + " | ".join(_gpus) + " |\n|---|" + "---|" * len(_gpus) + "\n" + "\n".join(
    "| `" + r[0] + "` | " + " | ".join("❌" if c == "no" else c for c in r[1:]) + " |" for r in _rows)
PRESET_MD = "\n".join(f"| `{k}` | {v['description']} |" for k, v in planner.PRESETS.items())

md(rf"""
# 可配置部署：选模型 → 自动适配分到的 GPU → 一个 OpenAI 兼容 API

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caishize/colab-llm-api/blob/main/notebooks/{NB_NAME})

**用法：** 在 ① 选一个 `PRESET`（或写自己的 `CONFIG`）→ 运行时类型选一张 GPU（建议勾「高 RAM」）→ `代码执行程序 / Runtime → 全部运行 / Run all`。
② 会先识别 GPU（型号、显存、计算能力），用 `planner.py` 算出每个服务用哪个量化版本、多少显存、多长上下文；**放不下会在下载之前直接停下**，并告诉你哪个模型太大、哪些预设能放进这张卡、换哪张卡可以。
倒数第二个 Cell（保活）会一直运行；用完把最底部 `STOP_NOW` 改成 `True` 单独运行（`runtime.unassign()`，停止扣计算单元）。

**预设：**

| 预设 | 内容 |
|---|---|
{PRESET_MD}

**预设 × GPU（规划器的估算，只在假 GPU 上演练过；单元格里是大模型、量化、起始上下文）：**

{FIT_MD}

所有服务只监听 `127.0.0.1`，对外只有一个网关端口 → 一条 Cloudflare 临时隧道 → 一把 `clk-...` Key；除 `/health` 外所有路由不带 Key 都返回 401。
> ⚠️ 这个 Notebook 和规划器只在**假 GPU**上完整演练过（`stack/tests/dryrun_configurable.py`）。显存估算按一次真实 A100 运行校准，真卡上仍可能需要调 `memory` / `context`；运行时还保留了上下文降级、KV 档位降级、向量/重排 FP8 重试、可选服务跳过等兜底。
""")

md("## ① 配置：要部署什么（只需改这里）")
code(r'''
import os, sys, re, json, time, shutil, secrets, signal, difflib, subprocess, urllib.request, urllib.parse

# ---------------- 选预设，或写自己的 CONFIG ----------------
PRESET = "decision-auto"   # full-stack / decision-llm / decision-auto / voice / rag-mid / rag-small / llm-small / auto
CONFIG = None              # 自定义时填 dict，会覆盖 PRESET，例如：
# CONFIG = {"services": [
#     {"role": "llm",    "model": "qwen3-8b", "name": "decision", "context": 32768},   # 目录里的模型名，或 HF 仓库 id
#     {"role": "embed",  "model": "qwen3-embedding-0.6b"},
#     {"role": "rerank", "model": "qwen3-reranker-0.6b"},
#     {"role": "asr",    "model": "qwen3-asr-1.7b"},        # T4 上自动换 faster-whisper
#     {"role": "tts",    "model": "cosyvoice3-0.5b", "optional": True},
#     {"role": "llm",    "model": "someorg/some-model-AWQ", "quant": "awq"},  # 目录外的模型：从 HF API 估算大小
# ]}
CONFIG_SOURCE = ""         # 可选：JSON/YAML 配置文件的路径或 URL（优先级最高），格式同 CONFIG
ALLOW_H100 = True          # False = 分到 H100 就停（H100 约 18 CU/小时）
EXTRA_VLLM_ARGS = {}       # 按服务 key 追加 vllm serve 参数，例如 {"llm": ["--max-num-seqs", "8"]}
VLLM_WHEEL_URL = ""        # 留空 = 自动取 https://wheels.vllm.ai/nightly 最新 x86_64 轮子
COSYVOICE_GIT, COSYVOICE_COMMIT = "https://github.com/FunAudioLLM/CosyVoice.git", "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc"
LLM_TIMEOUT_S, SVC_TIMEOUT_S = 30 * 60, 15 * 60
PORT_BASE = 8000           # 网关 = PORT_BASE，各服务依次 +1（只在本机）

# ---------------- 路径（全部在 Colab 本地盘，不挂载 Google Drive）----------------
STACK, MODELS, LOGS = "/content/stack", "/content/models", "/content/stack/logs"
VENV_VLLM, VENV_GW, VENV_TTS, VENV_FW = "/content/venv-vllm", "/content/venv-gw", "/content/venv-tts", "/content/venv-fw"
VLLM_BIN, VLLM_PY = f"{VENV_VLLM}/bin/vllm", f"{VENV_VLLM}/bin/python"
COSYVOICE_REPO = "/content/CosyVoice"
KEY_FILE, STATE_FILE, GW_CONFIG = f"{STACK}/API_KEY.txt", f"{STACK}/state.json", f"{STACK}/gateway_config.json"
for d in (STACK, MODELS, LOGS, f"{STACK}/voices"):
    os.makedirs(d, exist_ok=True)
def mdir(repo): return f"{MODELS}/{repo.split('/')[-1]}"

HF_TOKEN = os.environ.get("HF_TOKEN", "")
try:
    from google.colab import userdata
    HF_TOKEN = userdata.get("HF_TOKEN") or HF_TOKEN
except Exception:
    pass
print("HF_TOKEN:", "已设置" if HF_TOKEN else "未设置（目录里的仓库都是公开的，不填也能下载）")

# ---------------- 工具函数 ----------------
PROCS, SERVICES, STATUS, MEM_LOG = {}, {}, {}, []

def run(cmd, check=True, env=None, cwd=None):
    print("$", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)))
    p = subprocess.Popen(cmd, shell=isinstance(cmd, str), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, env=env, cwd=cwd)
    for line in p.stdout:
        print(line, end="")
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"命令失败 (exit {rc}): {cmd}")
    return rc

def tail(path, n=80):
    try:
        with open(path, "r", errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except FileNotFoundError:
        return f"(找不到 {path})"

def save_state(**kw):
    st = json.load(open(STATE_FILE)) if os.path.exists(STATE_FILE) else {}
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(st.get(k), dict):
            st[k].update(v)
        else:
            st[k] = v
    json.dump(st, open(STATE_FILE, "w"), indent=1)
    return st

def gpu_mem():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip().splitlines()[0]
    u, t = [int(x) for x in o.split(",")]
    return u / 1024, t / 1024

def show_gpu(label):
    print(f"\n========== nvidia-smi：{label} ==========")
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    u, t = gpu_mem()
    MEM_LOG.append((label, round(u, 1)))
    print(f"显存合计 {u:.1f} / {t:.1f} GiB，剩余 {t - u:.1f} GiB")

def start_proc(name, cmd, env=None, log=None):
    log = log or f"{LOGS}/{name}.log"
    e = dict(os.environ)
    e.update(env or {})
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=e, start_new_session=True)
    PROCS[name] = p
    save_state(pids={name: p.pid})
    return p

def stop_proc(name, wait_gpu=True):
    p = PROCS.pop(name, None)
    if p is None:
        return
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        p.wait(timeout=30)
    except Exception:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass
    if wait_gpu:
        time.sleep(5)

def http_get(url, timeout=3, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception:
        return None, b""

def wait_ready(name, port, timeout, path="/health"):
    p, log = PROCS[name], f"{LOGS}/{name}.log"
    t0 = time.time(); last = 0
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            return False, f"进程退出 (code {p.returncode})"
        code_, body = http_get(f"http://127.0.0.1:{port}{path}")
        if code_ == 200:
            print(f"✅ {name} 就绪，用时 {time.time() - t0:.0f}s")
            return True, "ok"
        if code_ == 503 and b'"status":"error"' in body.replace(b" ", b""):
            return False, "服务报告加载失败: " + body.decode(errors="replace")[:300]
        if time.time() - last > 30:
            last = time.time()
            print(f"[{int(time.time() - t0)}s] 等待 {name} … {tail(log, 1).strip()[:150]}")
        time.sleep(5)
    return False, f"{timeout // 60} 分钟内未就绪"

OOM_RE = re.compile(r"out of memory|No available memory for the cache blocks|larger than the maximum number of tokens"
                    r"|stored in KV cache|Insufficient memory|not enough (GPU )?memory|less than desired GPU memory"
                    r"|max_model_len .{0,80}(larger|greater)|To serve at least one request", re.I)
KV_RE = re.compile(r"(nvfp4|fp4)[^\n]{0,120}(not supported|unsupported|NotImplemented|requires|only supported)"
                   r"|(not supported|unsupported|NotImplemented)[^\n]{0,120}(nvfp4|fp4)", re.I)
FP8KV_RE = re.compile(r"fp8e4nv|e4m3[^\n]{0,100}(not supported|unsupported|cannot lower|requires)"
                      r"|indexer_kv_dtype='fp8' requires|(fp8|float8)[^\n]{0,80}requires (SM|sm|compute)", re.I)

def classify_failure(log):
    t = tail(log, 80)
    if KV_RE.search(t):
        return "kv_dtype"
    if FP8KV_RE.search(t):
        return "fp8_kernel"
    if OOM_RE.search(t):
        return "oom"
    return "other"

def vllm_env():
    return {"VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1", "VLLM_ENGINE_READY_TIMEOUT_S": "1800",
            "CUDA_VISIBLE_DEVICES": "0", "PATH": f"{VENV_VLLM}/bin:" + os.environ.get("PATH", "")}

def start_vllm(name, model_dir, served, port, util, args, timeout):
    used, total = gpu_mem()
    need = util * total
    if total - used < need + 0.3:
        return False, f"剩余显存 {total - used:.1f} GiB < 该服务需要的 {need:.1f} GiB"
    cmd = [VLLM_BIN, "serve", model_dir, "--host", "127.0.0.1", "--port", str(port),
           "--served-model-name", served, "--gpu-memory-utilization", f"{util:.2f}"] + list(args)
    print(f"\n启动 {name}（需要 ≈{need:.1f} GiB，当前剩余 {total - used:.1f} GiB）:\n  " + " ".join(cmd))
    start_proc(name, cmd, env=vllm_env())
    ok, why = wait_ready(name, port, timeout)
    if not ok:
        print(f"❌ {name} 启动失败：{why}\n----- 日志尾部 -----\n{tail(f'{LOGS}/{name}.log', 60)}")
        shutil.copy(f"{LOGS}/{name}.log", f"{LOGS}/{name}.failed.{int(time.time())}.log")
        stop_proc(name)
    return ok, why

def backend_max_len(port, served):
    code_, body = http_get(f"http://127.0.0.1:{port}/v1/models")
    try:
        return next(m.get("max_model_len") for m in json.loads(body)["data"] if m["id"] == served)
    except Exception:
        return None
print("配置完成。")
''')

md(r"""
## ② 识别 GPU → 读配置 → 规划（放不下就在这里停，不会开始下载）
`planner.py` 里有模型目录（每个模型各量化版本的 HF 仓库、显存占用、KV 每 token 字节数、最低计算能力）、预设和规划逻辑。
规则：FP8 原生需要 sm_89+（L4/H100/G4），A100（sm_80）走 Marlin 仅权重 FP8；BF16 需要 sm_80+；T4（sm_75）只能跑 AWQ/GPTQ 小模型（`--dtype half`）；Qwen3-ASR 在 T4 上自动换 faster-whisper；NVFP4 KV 只在 sm_89+ 上尝试。
""")
writefile("planner.py", "/content/stack/planner.py")
code(r'''
sys.path.insert(0, STACK)
import importlib, planner
importlib.reload(planner)

print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"],
                   capture_output=True, text=True)
if q.returncode != 0 or not q.stdout.strip():
    raise RuntimeError("找不到 GPU。请在 Colab 菜单：代码执行程序 → 更改运行时类型 → 选一张 GPU（T4 / L4 / A100 / H100 / G4）后重新运行。")
_f = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]
gpu_name, mem_mib, driver = _f[0], int(_f[1]), _f[2]
try:
    CC = float(_f[3])
except (IndexError, ValueError):
    CC = 8.0 if "A100" in gpu_name else 9.0
GPU = {"name": gpu_name, "total_gib": mem_mib / 1024, "cc": CC}
m = re.search(r"CUDA Version:\s*([\d.]+)", subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
print(f"GPU: {gpu_name} | 显存 {GPU['total_gib']:.1f} GiB | 计算能力 {CC} | 驱动 {driver} | 驱动支持 CUDA {m.group(1) if m else '?'}")
if "H100" in gpu_name and not ALLOW_H100:
    raise RuntimeError("ALLOW_H100=False，已按设置拒绝 H100。")
used0, _ = gpu_mem()
if used0 > 2:
    print(f"⚠️ GPU 上已有 {used0:.1f} GiB 被占用（可能是上次没清理的进程）。建议先运行最底部清理 Cell，或重启运行时。")
meminfo = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
RAM_GB = meminfo["MemTotal"] * 1024 / 1e9
FREE_GB = shutil.disk_usage("/content").free / 1e9
print(f"主机内存 {RAM_GB:.0f} GB | /content 剩余 {FREE_GB:.0f} GB")

if CONFIG_SOURCE:
    if re.match(r"https?://", CONFIG_SOURCE):
        _txt = urllib.request.urlopen(CONFIG_SOURCE, timeout=30).read().decode()
    else:
        _txt = open(CONFIG_SOURCE).read()
    CFG = planner.load_config(text=_txt)
elif CONFIG:
    CFG = planner.load_config(CONFIG)
else:
    CFG = planner.load_config({"preset": PRESET})
print("配置:", json.dumps(CFG, ensure_ascii=False))

def hf_json(url):
    req = urllib.request.Request(url)
    if HF_TOKEN:
        req.add_header("Authorization", f"Bearer {HF_TOKEN}")
    return json.load(urllib.request.urlopen(req, timeout=30))

CUSTOM = {}
for _alt in planner.expand_services(CFG):
    for _svc in _alt:
        if planner.needs_hf_lookup(_svc) and _svc["model"] not in CUSTOM:
            _repo = _svc["model"]
            print("目录外的模型，从 Hugging Face 读大小和结构:", _repo)
            CUSTOM[_repo] = planner.entry_from_hf(_repo, planner.normalize_role(_svc["role"]),
                                                  hf_json(f"https://huggingface.co/api/models/{_repo}?blobs=true"),
                                                  hf_json(f"https://huggingface.co/{_repo}/resolve/main/config.json"),
                                                  _svc.get("quant") if _svc.get("quant") not in (None, "auto") else None)
try:
    PLAN = planner.plan(CFG, GPU, ram_gib=RAM_GB, disk_gb=FREE_GB, custom_entries=CUSTOM, base_port=PORT_BASE + 1)
except planner.PlanError as e:
    raise RuntimeError("❌ 这份配置放不进这张卡（还没有下载任何东西）：\n" + str(e)) from None
print("\n规划结果:\n" + planner.describe(PLAN))
SVCS = PLAN["services"]
for s in SVCS:
    s["args"] = [a.replace("{STACK}", STACK) for a in s.get("args", [])]
ENGINES = {s["engine"] for s in SVCS}
NEED_VLLM = "vllm" in ENGINES
NEED_TTS = "cosyvoice" in ENGINES
NEED_FW = "faster-whisper" in ENGINES
NEED_AUDIO = any(s["role"] in ("asr", "tts") for s in SVCS)
NEED_QWEN4 = any(s["catalog"].startswith("qwen4") for s in SVCS)
for s in SVCS:
    if s.get("license") and s["license"] not in ("apache-2.0", "mit"):
        print(f"ℹ️ {s['repo']} 的许可证是 {s['license']}，请先读模型卡。")
save_state(gpu=gpu_name, plan=PLAN)
print("规划通过 ✅")
''')

md(r"""
## ③ 安装：vLLM nightly / 网关 / cloudflared（只装规划里用得到的）
""")
code(r'''
run([sys.executable, "-m", "pip", "install", "-q", "-U", "uv", "requests"])
mods = {}
if NEED_VLLM:
    if not os.path.exists(VLLM_PY):
        run([sys.executable, "-m", "uv", "venv", VENV_VLLM, "--python", "3.12"])
    wheel = VLLM_WHEEL_URL
    if not wheel:
        try:
            idx_url = "https://wheels.vllm.ai/nightly/vllm/"
            html = urllib.request.urlopen(idx_url, timeout=30).read().decode()
            links = [h for h in re.findall(r'href="([^"]+)"', html) if h.endswith("x86_64.whl")]
            wheel = urllib.parse.urljoin(idx_url, links[-1])
        except Exception as e:
            print("无法解析 nightly 索引页:", e)
    spec, extra = ([wheel], []) if wheel else (["vllm"], ["--extra-index-url", "https://wheels.vllm.ai/nightly", "--prerelease", "allow"])
    AUDIO_DEPS = ["av", "scipy", "soundfile", "soxr", "librosa", "mistral_common[audio]"] if NEED_AUDIO else []
    run([sys.executable, "-m", "uv", "pip", "install", "--python", VLLM_PY, "-U", *spec, *AUDIO_DEPS,
         "hf_transfer", "huggingface_hub", "--torch-backend=auto", *extra])
    run([VLLM_PY, "-c", "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.version.cuda)"])
    chk = subprocess.run([VLLM_PY, "-c", "import importlib.util as u, json; print(json.dumps({m: bool(u.find_spec(m)) for m in ["
                          "'vllm.tool_parsers.qwen4_engine_tool_parser','vllm.reasoning.qwen4_engine_reasoning_parser',"
                          "'vllm.model_executor.models.qwen3_asr']}))"], capture_output=True, text=True)
    mods = json.loads(chk.stdout.strip().splitlines()[-1])
    print("模块检查:", mods)
    if NEED_QWEN4 and not (mods["vllm.tool_parsers.qwen4_engine_tool_parser"] and mods["vllm.reasoning.qwen4_engine_reasoning_parser"]):
        raise RuntimeError("安装的 vLLM 不含 Qwen4 的 tool/reasoning parser（版本太旧），请让 VLLM_WHEEL_URL 留空重跑本 Cell。")
else:
    if not os.path.exists(VLLM_PY):   # no vLLM service: this venv only runs the downloader
        run([sys.executable, "-m", "uv", "venv", VENV_VLLM, "--python", "3.12"])
    run([sys.executable, "-m", "uv", "pip", "install", "--python", VLLM_PY, "-q", "hf_transfer", "huggingface_hub"])
if NEED_FW or any(s.get("fallback") for s in SVCS):
    if not os.path.exists(f"{VENV_FW}/bin/python"):
        run([sys.executable, "-m", "uv", "venv", VENV_FW, "--python", "3.12"])
    run([sys.executable, "-m", "uv", "pip", "install", "--python", f"{VENV_FW}/bin/python", "-q", "faster-whisper>=1.1",
         "nvidia-cublas-cu12", "nvidia-cudnn-cu12>=9,<10", "fastapi>=0.115", "uvicorn>=0.30", "python-multipart>=0.0.9"])
if not os.path.exists(f"{VENV_GW}/bin/python"):
    run([sys.executable, "-m", "uv", "venv", VENV_GW, "--python", "3.12"])
run([sys.executable, "-m", "uv", "pip", "install", "--python", f"{VENV_GW}/bin/python", "-q",
     "fastapi>=0.115", "uvicorn>=0.30", "httpx>=0.27", "python-multipart>=0.0.9"])
if shutil.which("cloudflared") is None:
    run("curl -fsSL -o /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared")
run(["cloudflared", "--version"])
if NEED_AUDIO and shutil.which("ffmpeg") is None:
    run("apt-get -qq update && apt-get -qq install -y ffmpeg")
print("安装完成 ✅")
''')

md(r"""
## ④ 安装配音环境（只有规划里有 TTS 才会装；CosyVoice3 独立 Python 3.10 venv，失败只跳过配音）
""")
code(r'''
TTS_INSTALL_OK = False
if NEED_TTS:
    try:
        if not os.path.exists(f"{COSYVOICE_REPO}/.git"):
            run(["git", "clone", "-q", COSYVOICE_GIT, COSYVOICE_REPO])
        run(["git", "-C", COSYVOICE_REPO, "checkout", "-q", COSYVOICE_COMMIT])
        run(["git", "-C", COSYVOICE_REPO, "submodule", "update", "--init", "--recursive", "-q"])
        drop = ("deepspeed", "tensorrt", "gradio", "fastapi-cli", "grpcio", "tensorboard", "gdown", "wget", "onnxruntime", "pyworld")
        reqs = []
        for line in open(f"{COSYVOICE_REPO}/requirements.txt"):
            s_ = line.split("#")[0].strip()
            if not s_ or "aiinfra.pkgs.visualstudio.com" in s_:
                continue
            name = re.split(r"[=<>;\[ ]", s_.replace("--extra-index-url", "").strip())[0].lower()
            if not s_.startswith("--") and name.startswith(drop):
                continue
            reqs.append(s_)
        reqs += ["onnxruntime==1.18.0", "python-multipart==0.0.20", "setuptools<81"]   # pkg_resources 在 setuptools>=81 被移除
        open(f"{STACK}/tts_requirements.txt", "w").write("\n".join(reqs) + "\n")
        open(f"{STACK}/tts_build_constraints.txt", "w").write("setuptools<70\n")
        if not os.path.exists(f"{VENV_TTS}/bin/python"):
            run([sys.executable, "-m", "uv", "venv", VENV_TTS, "--python", "3.10"])
        run([sys.executable, "-m", "uv", "pip", "install", "--python", f"{VENV_TTS}/bin/python",
             "-r", f"{STACK}/tts_requirements.txt", "--build-constraint", f"{STACK}/tts_build_constraints.txt",
             "--index-strategy", "unsafe-best-match"])
        run([f"{VENV_TTS}/bin/python", "-c",
             f"import sys; sys.path[:0]=['{COSYVOICE_REPO}','{COSYVOICE_REPO}/third_party/Matcha-TTS']; "
             "import torch, torchaudio, pkg_resources; from cosyvoice.cli.cosyvoice import AutoModel; print('cosyvoice ok')"])
        TTS_INSTALL_OK = True
    except Exception as e:
        print("⚠️ 配音环境安装失败，后面会跳过配音:", e)
''')

md(r"""
## ⑤ 下载规划里的权重到 Colab 本地盘（hf_transfer，可断点续传，失败重跑本 Cell 即可）
""")
code(r'''
dl_env = dict(os.environ, HF_HUB_ENABLE_HF_TRANSFER="1", HF_XET_HIGH_PERFORMANCE="1", HF_HOME="/content/hf_home")
if HF_TOKEN:
    dl_env["HF_TOKEN"] = HF_TOKEN

def download(repo, local_dir, allow=None, ignore=None):
    script = ("from huggingface_hub import snapshot_download\n"
              f"p = snapshot_download(repo_id={repo!r}, local_dir={local_dir!r}, max_workers=16, "
              f"allow_patterns={allow!r}, ignore_patterns={ignore!r})\nprint('下载完成:', p)")
    t0 = time.time()
    run([VLLM_PY, "-c", script], env=dl_env)
    print(f"  {repo}: {(time.time() - t0) / 60:.1f} 分钟")

DL_OK = {}
for s in SVCS:
    if s["engine"] == "cosyvoice" and not TTS_INSTALL_OK:
        DL_OK[s["key"]] = False; continue
    try:
        download(s["repo"], mdir(s["repo"]), ignore=s.get("ignore")); DL_OK[s["key"]] = True
    except Exception as e:
        if s["core"]:
            raise
        DL_OK[s["key"]] = False
        print(f"⚠️ {s['name']} 下载失败，跳过:", e)
run(f"du -sh {MODELS}/* ; df -h /content | tail -1")
''')

md(r"""
## ⑥ 生成 API Key，写入服务脚本
Key 只写进 Colab 里的 `/content/stack/API_KEY.txt`（权限 600），只在本 Notebook 输出里打印；重跑会沿用已有 Key。
""")
code(r'''
if os.path.exists(KEY_FILE) and open(KEY_FILE).read().strip().startswith("clk-"):
    API_KEY = open(KEY_FILE).read().strip()
    print("沿用已有 API Key（在", KEY_FILE, "）")
else:
    API_KEY = "clk-" + secrets.token_urlsafe(32)
    _fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(_fd, "w") as f:
        f.write(API_KEY)
    print("已生成新的 API Key，写入", KEY_FILE)
os.chmod(KEY_FILE, 0o600)
''')
writefile("gateway.py", "/content/stack/gateway.py")
writefile("tts_server.py", "/content/stack/tts_server.py")
writefile("fw_server.py", "/content/stack/fw_server.py")
writefile("qwen3_reranker.jinja", "/content/stack/qwen3_reranker.jinja")

md(r"""
## ⑦ 按规划依次启动服务（大模型 → 向量 → 重排 → 语音识别 → 配音）
- 大模型：从规划的上下文开始，显存不够自动降一档；KV 档位（H100/G4/L4：NVFP4→FP8→BF16，A100：FP8→BF16，其它模型：auto）报不支持就换下一档。
- 向量/重排：显存不够自动 `--quantization fp8` 重试一次。语音识别：Qwen3-ASR 起不来自动换 faster-whisper。
- 标记为 optional 的服务（默认是语音识别和配音）失败只跳过；core 服务失败会停下。
""")
code(r'''
GW_ROLE = {"llm": "chat", "embed": "embed", "rerank": "rerank", "asr": "asr", "tts": "tts"}
ENDPOINT = {"llm": "/v1/chat/completions", "embed": "/v1/embeddings", "rerank": "/v1/rerank",
            "asr": "/v1/audio/transcriptions", "tts": "/v1/audio/speech"}

def register(s, name=None, repo=None, kind=None, **extra):
    name = name or s["name"]
    al = [a for a in s["aliases"] if a != name] + ([s["name"]] if name != s["name"] else [])
    SERVICES[s["key"]] = dict({"id": name, "role": GW_ROLE[s["role"]], "port": s["port"], "backend_model": name, "core": s["core"],
                               "aliases": al, "aliases_public": [a for a in al if a in s["alias_defaults"]],
                               "alias_defaults": s["alias_defaults"], "root": repo or s["repo"], "endpoint": ENDPOINT[s["role"]]},
                              **({"kind": kind} if kind else {}), **extra)

def fail(s, why):
    STATUS[s["key"]] = "跳过：" + why[:200]
    if s["core"]:
        raise RuntimeError(f"核心服务 {s['key']} ({s['name']}) 启动失败：{why}。见上方日志；可在 ① 的 CONFIG 里调小 context/memory 或换更小的模型。")
    print(f"⚠️ 可选服务 {s['key']} 跳过：{why}")

def start_llm(s):
    ladder, kvl = s["context_ladder"], s["kv_ladder"]
    li = ki = 0; attempts = []
    while True:
        ml, kv = ladder[li], kvl[ki]
        args = ["--max-model-len", str(ml), "--kv-cache-dtype", kv] + s["args"] + (s.get("nvfp4_extra_args", []) if kv == "nvfp4" else [])
        ok, why = start_vllm(s["key"], mdir(s["repo"]), s["name"], s["port"], s["util"], args + EXTRA_VLLM_ARGS.get(s["key"], []), LLM_TIMEOUT_S)
        attempts.append((ml, kv, "ok" if ok else why))
        if ok:
            break
        if why.startswith("剩余显存"):
            return fail(s, why + "（GPU 被其它进程占用？先运行最底部清理 Cell）")
        kind = classify_failure(f"{LOGS}/{s['key']}.log")
        print("失败类型判断:", kind)
        if kind in ("kv_dtype", "fp8_kernel") and ki + 1 < len(kvl):
            ki += 1; print(f"→ KV 缓存 {kv} 在这张卡上不可用，改用 {kvl[ki]}"); continue
        if kind == "other" and kv == "fp8" and GPU["cc"] < 8.9 and ki + 1 < len(kvl):
            ki += 1; print(f"→ 原因不明，Ampere 上兜底改用 {kvl[ki]} KV 再试一次"); continue
        if kind == "oom" and li + 1 < len(ladder):
            li += 1; print(f"→ 显存不够，上下文降到 {ladder[li]}"); continue
        return fail(s, f"尝试记录 {attempts}")
    max_len = backend_max_len(s["port"], s["name"]) or ml
    register(s, max_model_len=max_len)
    STATUS[s["key"]] = f"运行中（{s['repo']}，{s['quant']}，上下文 {max_len}，KV {kv}）"
    save_state(**{s["key"]: {"max_model_len": max_len, "kv": kv, "attempts": attempts}})

def start_pool(s):
    ok, why = start_vllm(s["key"], mdir(s["repo"]), s["name"], s["port"], s["util"], s["args"] + EXTRA_VLLM_ARGS.get(s["key"], []), SVC_TIMEOUT_S)
    q = ""
    if not ok and (why.startswith("剩余显存") or classify_failure(f"{LOGS}/{s['key']}.log") == "oom"):
        print(f"→ {s['key']} 显存不够，改用 FP8 在线量化重试")
        ok, why = start_vllm(s["key"], mdir(s["repo"]), s["name"], s["port"], round(s["util"] * 0.6, 2),
                             s["args"] + ["--quantization", "fp8"], SVC_TIMEOUT_S)
        q = "，FP8 量化"
    if not ok:
        return fail(s, why)
    register(s)
    STATUS[s["key"]] = f"运行中（{s['repo']}{q}）"

def ensure_fw(repo):
    if not os.path.exists(f"{VENV_FW}/bin/python"):
        run([sys.executable, "-m", "uv", "venv", VENV_FW, "--python", "3.12"])
        run([sys.executable, "-m", "uv", "pip", "install", "--python", f"{VENV_FW}/bin/python", "-q", "faster-whisper>=1.1",
             "nvidia-cublas-cu12", "nvidia-cudnn-cu12>=9,<10", "fastapi>=0.115", "uvicorn>=0.30", "python-multipart>=0.0.9"])
    if not os.path.exists(mdir(repo)):
        download(repo, mdir(repo))

def start_fw(s, repo, name, need_gib):
    ensure_fw(repo)
    libs = subprocess.run([f"{VENV_FW}/bin/python", "-c",
                           "import os, nvidia.cublas.lib as a, nvidia.cudnn.lib as b; "
                           "print(os.path.dirname(a.__file__) + ':' + os.path.dirname(b.__file__))"],
                          capture_output=True, text=True).stdout.strip()
    used, total = gpu_mem()
    dev = "cuda" if total - used > need_gib + 0.5 else "cpu"
    if dev == "cpu":
        print(f"⚠️ 剩余显存不足 {need_gib + 0.5:.1f} GiB，faster-whisper 改用 CPU（int8，较慢）")
    start_proc(s["key"], [f"{VENV_FW}/bin/python", f"{STACK}/fw_server.py"],
               env={"FW_MODEL_DIR": mdir(repo), "FW_PORT": str(s["port"]), "FW_DEVICE": dev,
                    "LD_LIBRARY_PATH": libs + ":" + os.environ.get("LD_LIBRARY_PATH", "")})
    ok, why = wait_ready(s["key"], s["port"], SVC_TIMEOUT_S)
    if not ok:
        key_ = s["key"]
        print(f"❌ faster-whisper 启动失败：{why}\n" + tail(f"{LOGS}/{key_}.log", 40))
        stop_proc(s["key"])
        return fail(s, why)
    register(s, name=name, repo=repo, kind="custom")
    STATUS[s["key"]] = f"运行中（{repo}，{dev}）"

def start_asr(s):
    if s["engine"] == "faster-whisper":
        return start_fw(s, s["repo"], s["name"], s["fixed_gib"])
    ok, why = False, "vLLM 不含 Qwen3-ASR"
    if mods.get("vllm.model_executor.models.qwen3_asr", True):
        ok, why = start_vllm(s["key"], mdir(s["repo"]), s["name"], s["port"], s["util"], s["args"], SVC_TIMEOUT_S)
    if ok:
        register(s, kind="vllm")
        STATUS[s["key"]] = f"运行中（{s['repo']}）"
        return
    fb = s.get("fallback")
    if fb:
        print(f"⚠️ {s['name']} 启动失败（{why}），改用备用 {fb['catalog']}")
        try:
            return start_fw(s, fb["repo"], fb["catalog"], fb["need_gib"])
        except RuntimeError:
            raise
        except Exception as e:
            why = f"备用 faster-whisper 也失败：{e}"
    fail(s, why)

def start_tts(s):
    if not TTS_INSTALL_OK:
        return fail(s, "配音环境安装失败")
    used, total = gpu_mem()
    if total - used < s["fixed_gib"] + 0.5:
        return fail(s, f"剩余显存 {total - used:.1f} GiB 不够配音（约 {s['fixed_gib']} GiB）")
    start_proc(s["key"], [f"{VENV_TTS}/bin/python", f"{STACK}/tts_server.py"],
               env={"COSYVOICE_REPO": COSYVOICE_REPO, "TTS_MODEL_DIR": mdir(s["repo"]), "TTS_VOICES_DIR": f"{STACK}/voices",
                    "TTS_PORT": str(s["port"]), "TTS_FP16": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    ok, why = wait_ready(s["key"], s["port"], SVC_TIMEOUT_S)
    if ok:
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{s['port']}/v1/audio/speech",
                                         data=json.dumps({"input": "你好，配音服务预热。", "response_format": "wav"}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                ok = r.read()[:4] == b"RIFF"
            why = "ok" if ok else "预热没有返回 wav"
        except Exception as e:
            ok, why = False, f"预热失败: {e}"
    if not ok:
        print(tail(f"{LOGS}/{s['key']}.log", 40))
        stop_proc(s["key"])
        return fail(s, why)
    register(s)
    STATUS[s["key"]] = f"运行中（{s['repo']}）"

show_gpu("启动前")
ORDER = {"llm": 0, "embed": 1, "rerank": 2, "asr": 3, "tts": 4}
for s in sorted(SVCS, key=lambda x: ORDER[x["role"]]):
    if not DL_OK.get(s["key"], True):
        fail(s, "权重下载失败"); continue
    {"llm": start_llm, "embed": start_pool, "rerank": start_pool, "asr": start_asr, "tts": start_tts}[s["role"]](s)
    show_gpu(f"{s['key']} 之后")
print("\n服务状态:")
for s in SVCS:
    print(f"  {s['key']:<7} {s['name']:<28} {STATUS.get(s['key'], '未启动')}")
print("显存记录(GiB):", MEM_LOG)
save_state(status=STATUS, mem_log=MEM_LOG)
''')

md(r"""
## ⑧ 启动网关（一把 Key，按路径/模型名路由），再开 Cloudflare 公网隧道
""")
code(r'''
gw_cfg = {"api_key_file": KEY_FILE, "transcode_audio": True, "models": list(SERVICES.values())}
json.dump(gw_cfg, open(GW_CONFIG, "w"), ensure_ascii=False, indent=1)
GW_PORT = PORT_BASE
if "gateway" not in PROCS or PROCS["gateway"].poll() is not None:
    start_proc("gateway", [f"{VENV_GW}/bin/python", f"{STACK}/gateway.py"],
               env={"GATEWAY_CONFIG": GW_CONFIG, "GATEWAY_PORT": str(GW_PORT)})
ok, why = wait_ready("gateway", GW_PORT, 120)
if not ok and http_get(f"http://127.0.0.1:{GW_PORT}/health")[0] != 503:
    print(tail(f"{LOGS}/gateway.log", 40)); raise RuntimeError("网关启动失败: " + why)
code_noauth = http_get(f"http://127.0.0.1:{GW_PORT}/v1/models")[0]
code_auth = http_get(f"http://127.0.0.1:{GW_PORT}/v1/models", headers={"Authorization": f"Bearer {API_KEY}"})[0]
print("本机检查：不带 Key →", code_noauth, "| 带 Key →", code_auth)
assert code_noauth == 401 and code_auth == 200, "网关 Key 校验异常，已停止（没有开隧道）"
if "tunnel" in PROCS and PROCS["tunnel"].poll() is None:
    PUBLIC_URL = json.load(open(STATE_FILE))["public_url"]
else:
    start_proc("tunnel", ["cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{GW_PORT}"])
    PUBLIC_URL = None; t0 = time.time()
    while time.time() - t0 < 120:
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", tail(f"{LOGS}/tunnel.log", 200))
        if m:
            PUBLIC_URL = m.group(0); break
        if PROCS["tunnel"].poll() is not None:
            print(tail(f"{LOGS}/tunnel.log", 50)); raise RuntimeError("cloudflared 已退出，见上方日志")
        time.sleep(2)
    if not PUBLIC_URL:
        print(tail(f"{LOGS}/tunnel.log", 50)); raise TimeoutError("120 秒内未获取到 trycloudflare 地址")
BASE_URL = PUBLIC_URL + "/v1"
save_state(public_url=PUBLIC_URL)
print("公网地址:", PUBLIC_URL)
''')

md(r"""
## ⑨ 公网端到端验收（经过隧道地址；401 不通过会立刻关隧道）
""")
code(r'''
import requests
H = {"Authorization": f"Bearer {API_KEY}"}
RESULTS = []
def record(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(("✅" if ok else ("⏭️" if ok is None else "❌")), name, "|", detail)

r = None; t0 = time.time()
while time.time() - t0 < 180:
    try:
        r = requests.get(f"{BASE_URL}/models", headers=H, timeout=15)
        if r.status_code == 200: break
    except Exception:
        r = None
    time.sleep(5)
assert r is not None and r.status_code == 200, f"公网 /v1/models 不通: {r and r.status_code} {r and r.text[:200]}"
record("公网 /v1/models", True, str([m["id"] for m in r.json()["data"]]))
bad = []
for meth, path in [("GET", "/v1/models"), ("POST", "/v1/chat/completions"), ("POST", "/v1/embeddings"), ("POST", "/v1/rerank"),
                   ("POST", "/v1/audio/speech"), ("POST", "/v1/audio/transcriptions"), ("POST", "/invocations"),
                   ("POST", "/tokenize"), ("GET", "/metrics"), ("GET", "/")]:
    for hdr in ({}, {"Authorization": "Bearer clk-wrong"}):
        rr = requests.request(meth, PUBLIC_URL + path, json={"model": "x"}, headers=hdr, timeout=20)
        if rr.status_code != 401:
            bad.append((meth, path, rr.status_code))
if bad:
    stop_proc("tunnel", wait_gpu=False)
    raise RuntimeError(f"❌ 有路由没有强制校验 Key：{bad}。已关闭隧道。")
record("401 校验（10 条路由 × 不带/错 Key）", True)

TOOL_FAMILIES = ("qwen4", "qwen3")
for s in SVCS:
    if s["key"] not in SERVICES:
        record(f"{s['key']} {s['name']}", None, STATUS.get(s["key"], "未启动")); continue
    nm = SERVICES[s["key"]]["id"]
    try:
        if s["role"] == "llm":
            fast = next((a for a in s["aliases"] if a.endswith("-fast")), nm)
            t0 = time.time()
            j = requests.post(f"{BASE_URL}/chat/completions", headers=H, timeout=95,
                              json={"model": fast, "messages": [{"role": "user", "content": "用一句话介绍你自己。"}], "max_tokens": 128}).json()
            txt = j["choices"][0]["message"].get("content") or ""
            record(f"{s['key']} 对话（{fast}，非流式）", bool(txt), f"{time.time() - t0:.2f}s | {txt[:80]}")
            t0 = time.time(); ttft = None; out = ""
            with requests.post(f"{BASE_URL}/chat/completions", headers=H, stream=True, timeout=95,
                               json={"model": fast, "messages": [{"role": "user", "content": "写一首四行短诗。"}], "max_tokens": 200,
                                     "stream": True}) as resp:
                for line in resp.iter_lines():
                    if not line or not line.startswith(b"data: ") or line[6:] == b"[DONE]":
                        continue
                    ch = json.loads(line[6:])
                    piece = (ch.get("choices") or [{}])[0].get("delta", {}).get("content")
                    if piece:
                        ttft = ttft or time.time() - t0; out += piece
            record(f"{s['key']} 流式", bool(out), f"TTFT {ttft or 0:.2f}s")
            if any(s["catalog"].startswith(f) for f in TOOL_FAMILIES):
                body = {"model": nm, "messages": [{"role": "user", "content": "吉隆坡现在天气怎么样？请调用工具查询。"}],
                        "tools": [{"type": "function", "function": {"name": "get_weather", "description": "查询城市当前天气",
                                   "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
                        "tool_choice": "auto", "max_tokens": 1024}
                msg = requests.post(f"{BASE_URL}/chat/completions", headers=H, json=body, timeout=95).json()["choices"][0]["message"]
                tc = msg.get("tool_calls") or []
                record(f"{s['key']} 工具调用", bool(tc) and tc[0]["function"]["name"] == "get_weather", str(tc)[:150])
        elif s["role"] == "embed":
            import numpy as np
            texts = ["吉隆坡的双子塔晚上很漂亮", "Petronas 双子塔夜景非常美", "今天股市大跌，科技股领跌"]
            j = requests.post(f"{BASE_URL}/embeddings", headers=H, json={"model": nm, "input": texts}, timeout=60).json()
            V = np.array([d["embedding"] for d in sorted(j["data"], key=lambda d: d["index"])])
            V = V / np.linalg.norm(V, axis=1, keepdims=True)
            dim_ok = V.shape[1] == s["dims"] if s.get("dims") else True
            record(f"{s['key']} 向量维度 + 语义", dim_ok and float(V[0] @ V[1]) > float(V[0] @ V[2]), f"dims={V.shape[1]}")
        elif s["role"] == "rerank":
            docs = ["亚罗街（Jalan Alor）是吉隆坡最有名的夜间美食街，烤鸡翅、沙爹和榴莲摊一直开到深夜。", "Python 的列表推导式可以让代码更简洁。",
                    "北京故宫每周一闭馆，需要提前在网上预约门票。", "茨厂街夜市有很多小吃摊，可以吃到猪肠粉、炒粿条和凉茶。"]
            j = requests.post(f"{BASE_URL}/rerank", headers=H, timeout=60,
                              json={"model": nm, "query": "吉隆坡晚上去哪里吃路边摊美食？", "documents": docs}).json()
            order = [x["index"] for x in j["results"]]
            record(f"{s['key']} 中文重排", set(order[:2]) == {0, 3}, str(order))
    except Exception as e:
        record(f"{s['key']} {s['role']}", False, repr(e)[:200])

TTS_TEXT = "大家好，欢迎来到吉隆坡。今晚我们去亚罗街吃沙爹和烤鸡翅。"
tts_wav = None
tts_s = next((s for s in SVCS if s["role"] == "tts" and s["key"] in SERVICES), None)
asr_s = next((s for s in SVCS if s["role"] == "asr" and s["key"] in SERVICES), None)
if tts_s:
    try:
        rr = requests.post(f"{BASE_URL}/audio/speech", headers=H, timeout=95,
                           json={"model": SERVICES[tts_s["key"]]["id"], "input": TTS_TEXT, "voice": "default", "response_format": "wav"})
        ok = rr.status_code == 200 and rr.content[:4] == b"RIFF"
        tts_wav = rr.content if ok else None
        record("配音出音频", ok, f"{len(rr.content) // 1024} KB" if ok else rr.text[:200])
    except Exception as e:
        record("配音出音频", False, repr(e)[:200])
if asr_s:
    audio, fname = tts_wav, "tts.wav"
    if audio is None:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", f"{STACK}/tone.wav"])
        audio, fname = open(f"{STACK}/tone.wav", "rb").read(), "tone.wav"
    try:
        rr = requests.post(f"{BASE_URL}/audio/transcriptions", headers=H, files={"file": (fname, audio, "audio/wav")},
                           data={"model": SERVICES[asr_s["key"]]["id"], "language": "zh"}, timeout=95)
        text = rr.json().get("text", "") if rr.status_code == 200 else ""
        if tts_wav is not None:
            norm = lambda x: re.sub(r"[\W_]+", "", x)
            sim = difflib.SequenceMatcher(None, norm(TTS_TEXT), norm(text)).ratio()
            record("语音识别回环（配音→识别）", sim >= 0.6, f"相似度 {sim:.2f} | {text}")
        else:
            record("语音识别通路", rr.status_code == 200, rr.text[:200])
    except Exception as e:
        record("语音识别", False, repr(e)[:200])
print("\n========== 验收汇总 ==========")
for n, ok, d in RESULTS:
    print(("✅" if ok else ("⏭️ 跳过" if ok is None else "❌")), n)
save_state(acceptance=[(n, ok) for n, ok, _ in RESULTS])
''')

md("## ⑩ 交付信息（Key 只在这里打印，请勿贴到聊天里）")
code(r'''
print("=" * 78)
print("Base URL :", BASE_URL)
print("API Key  :", API_KEY, "   （也保存在 Colab 的", KEY_FILE, "）")
print("GPU      :", PLAN["gpu"]["label"], "| 预设/配置:", CFG.get("preset") or "自定义")
for s in SVCS:
    sv = SERVICES.get(s["key"])
    if sv:
        extra = f" | 上下文 {sv.get('max_model_len')}" if s["role"] == "llm" else ""
        print(f"  {s['key']:<7} model={sv['id']:<28} 别名={sv['aliases']}{extra} | {sv['endpoint']}")
    else:
        print(f"  {s['key']:<7} （未上线：{STATUS.get(s['key'])}）")
print("=" * 78)
ENV_NAMES = {"llm": "CHAT_MODEL", "embed": "EMBEDDING_MODEL", "rerank": "RERANK_MODEL", "asr": "ASR_MODEL", "tts": "TTS_MODEL"}
env_lines = ["# ---- 环境变量块（把 <COLAB_API_KEY> 换成上面的 Key；trycloudflare 地址每次重启都会变）----",
             "# 注：Cloudflare 临时隧道对单个非流式请求约 100 秒超时：客户端超时设在 100 秒以内，长输出用 stream=true",
             f"OPENAI_BASE_URL={BASE_URL}", "OPENAI_API_KEY=<COLAB_API_KEY>"]
seen_roles = set()
for s in SVCS:
    sv = SERVICES.get(s["key"])
    if not sv:
        continue
    var = ENV_NAMES[s["role"]] + ("" if s["role"] not in seen_roles else "_" + s["key"].upper())
    seen_roles.add(s["role"])
    name = next((a for a in sv["aliases_public"] if a.endswith("-fast")), sv["id"])
    env_lines.append(f"{var}={name}")
env_block = "\n".join(env_lines)
print("\n" + env_block)
open(f"{STACK}/env_block.txt", "w").write(env_block + "\n")   # 不含真实 Key
print("\n用完运行最底部『停止与清理』Cell（STOP_NOW=True）。本 Notebook 的输出里有真实 Key：不要把带输出的副本保存到 GitHub 或公开分享。")
''')

md(r"""
## ⑪ 保活（Run all 的最后一个自动执行的 Cell，会一直运行）
""")
code(r'''
CRITICAL = ("gateway", "tunnel") + tuple(s["key"] for s in SVCS if s["core"] and s["key"] in SERVICES)
print(f"保活开始。Base URL: {BASE_URL}（中断本 Cell 不会停止服务；要停止请运行最底部清理 Cell）")
warned = set()
try:
    while True:
        code_, body = http_get(f"http://127.0.0.1:{GW_PORT}/health", timeout=10)
        alive = {k: (p.poll() is None) for k, p in PROCS.items()}
        u, t = gpu_mem()
        print(f"[{time.strftime('%H:%M:%S')}] health={code_} | 进程 " + " ".join(f"{k}:{'up' if v else 'DOWN'}" for k, v in alive.items())
              + f" | 显存 {u:.1f}/{t:.1f} GiB", flush=True)
        dead = [k for k, v in alive.items() if not v]
        for k in dead:
            if k in CRITICAL:
                print(f"❌ 关键进程 {k} 已退出，日志尾部：\n" + tail(f"{LOGS}/{k}.log", 60))
            elif k not in warned:
                warned.add(k); print(f"⚠️ 可选服务 {k} 已退出（其它服务继续）：\n" + tail(f"{LOGS}/{k}.log", 30))
        if any(k in CRITICAL for k in dead):
            print("⚠️ 关键进程已退出，服务不可用，但运行时仍在计费：请运行最底部『停止与清理』Cell。")
            break
        time.sleep(60)
except KeyboardInterrupt:
    print("保活已手动中断（服务仍在后台运行）。要停止并释放资源，请运行下面的『停止与清理』Cell。")
''')

md(r"""
## ⑫ 停止与清理（单独 Cell，需要手动解锁）
把 `STOP_NOW = False` 改成 `True` 再单独运行：杀掉全部服务和隧道、释放 GPU，并 `runtime.unassign()`（停止扣计算单元）。
""")
code(r'''
STOP_NOW = False        # ← 改成 True 后运行本 Cell
UNASSIGN_RUNTIME = True

if not STOP_NOW:
    print("⏸ 未执行：请把 STOP_NOW 设为 True 后再运行本 Cell。")
else:
    import os, json, time, signal, subprocess
    sf = "/content/stack/state.json"
    st = json.load(open(sf)) if os.path.exists(sf) else {}
    for name, pid in (st.get("pids") or {}).items():
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM); print("已发送 SIGTERM:", name, pid)
        except ProcessLookupError:
            print("进程已不存在:", name, pid)
        except Exception as e:
            print("kill 失败:", name, pid, e)
    time.sleep(10)
    for pat in ("cloudflared tunnel", "vllm serve", "VLLM::", "/content/stack/gateway.py",
                "/content/stack/tts_server.py", "/content/stack/fw_server.py"):
        subprocess.run(["pkill", "-9", "-f", pat])
    time.sleep(3)
    print(subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
    print("✅ 服务已停止，GPU 显存已释放。")
    if UNASSIGN_RUNTIME:
        from google.colab import runtime
        runtime.unassign()
''')

nb = nbf.v4.new_notebook()
for _i, _c in enumerate(cells):
    _c["id"] = hashlib.sha1(f"{NB_NAME}:{_i}".encode()).hexdigest()[:8]
nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"name": NB_NAME, "provenance": [], "machine_shape": "hm"},
                  "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}
nbf.validate(nb)
out = os.path.join(ROOT, "notebooks", NB_NAME)
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
