import os
import hashlib
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))
def writefile(src_name, dst):
    body = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stack", src_name)).read().rstrip("\n")
    cells.append(nbf.v4.new_code_cell(f"%%writefile {dst}\n{body}\n"))

md(r"""
# 在 Google Colab 上部署 Qwen4-35B-A3B（vLLM + OpenAI 兼容 API + Cloudflare 隧道）

**用法：** 运行时类型选 **G4 (RTX PRO 6000, 96GB)** → 菜单 `代码执行程序 / Runtime → 全部运行 / Run all`。
最后一个 Cell（保活）会一直运行并每 60 秒打印状态，**不要手动中断**；用完后运行最底部的「停止与清理」Cell。

**部署流程：** ① 配置 → ② 硬件校验与分支选择 → ③ 安装 vLLM / hf_transfer → ④ 安装 cloudflared → ⑤ 下载权重到本地盘 → ⑥ 启动 vLLM（只监听本机）→ ⑥b 启动鉴权网关 → ⑦ 启动公网隧道 → ⑧ 端到端验收 → ⑨ 交付信息 → ⑩ 保活 → ⑪ 停止与清理。

> ⚠️ **与原需求不同、请务必留意的事实（已在 Hugging Face / vLLM 官方资料核实）**
> - `Qwen/Qwen4-35B-A3B` 真实存在（Apache-2.0，2026-12-04 发布）。但它是 35B 激活 3B 的 MoE **外加 20B 的 N-gram 嵌入表 + 2B MTP**：BF16 仓库磁盘占用约 **113.7 GB**（GPU 常驻权重 ≈ 72.7 GB，N-gram 表 ≈ 41 GB 放在**主机内存**），并非 70GB。
> - 因此 BF16 需要：显存 ≥ 约 90GB（G4 的 96GB 可以，80GB 的 H100/A100 放不下）、本地盘 ≥ 约 130GB、**主机内存 ≥ 约 50GB**。本 Notebook 会在下载前检查，不满足会明确报错。
> - Qwen4 需要**带 Qwen4 支持的 vLLM**（`--tool-call-parser qwen4`、`--reasoning-parser qwen4` 在 PyPI 稳定版 0.34.0 里不存在）。官方给的是 Docker 镜像 `vllm/vllm-openai:qwen4`，Colab 无法用 Docker，所以本 Notebook 在独立 venv 中安装 **vLLM nightly 轮子（main 分支，CUDA 13）**。
> - 24GB（L4）降级分支：Qwen4 的 4-bit 社区量化版 GPU 常驻权重仍约 22–24GB，**很可能放不下或需要 CPU offload，属于实验性，不保证成功**。推荐优先用 G4；G4 拿不到时可把 `FORCE_BRANCH` 改成 `"fp8"`（需要 ≥ 48GB 显存）。
""")

md("## ① 配置（只需改这里）")
code(r'''
import os, sys, re, json, time, shutil, secrets, subprocess, urllib.request, urllib.parse

# ---------------- 模型仓库 ID（均已在 Hugging Face 上核实存在）----------------
MODEL_ID_BF16 = "Qwen/Qwen4-35B-A3B"                     # 官方 BF16，仓库 ~113.7GB（GPU 72.7GB + N-gram 表 41GB 放主机内存）
MODEL_ID_FP8  = "Qwen/Qwen4-35B-A3B-FP8"                 # 官方 FP8，仓库 ~60GB（GPU 39.7GB + 主机内存 20.5GB），可选
MODEL_ID_4BIT = "Avesed/Qwen4-35B-A3B-INT4-W4A16"        # 社区 INT4(W4A16, compressed-tensors) 量化版，~46.9GB，L4 分支（实验性）

# ---------------- 行为开关 ----------------
FORCE_BRANCH      = "auto"   # "auto" 按显存自动选；也可强制 "bf16" / "fp8" / "4bit"
ALLOW_H100        = False    # 默认检测到 H100 直接终止（Compute Units 消耗太快）。确实要用才改 True
SERVED_MODEL_NAME = "qwen4-35b-a3b"   # 对外暴露的 model name
MAX_MODEL_LEN_G4  = 65536
MAX_MODEL_LEN_L4  = 16384    # L4 可改成 32768（更吃显存）
GPU_MEM_UTIL      = 0.90
CPU_OFFLOAD_GB_L4 = 6        # L4 分支：把一部分权重放 CPU 内存，避免 24GB 放不下。设 0 关闭
USE_MTP           = True     # 使用 checkpoint 自带的 MTP 投机解码（官方推荐；L4 分支自动关闭）
EXTRA_VLLM_ARGS   = []       # 额外的 vllm serve 参数，例如 ["--max-num-seqs", "64"]
VLLM_WHEEL_URL    = ""       # 留空=自动取 https://wheels.vllm.ai/nightly 最新 x86_64 轮子；也可填某个 commit 的轮子 URL 固定版本
HOST, PORT        = "127.0.0.1", 8000   # PORT = 鉴权网关（经 Cloudflare 隧道公开）
VLLM_PORT         = 8001                # vLLM 只在本机监听，不直接暴露
HEALTH_TIMEOUT_S  = 15 * 60  # vLLM 加载权重到服务就绪的超时（下载是单独的 Cell，不计入）

# ---------------- 路径（全部在 Colab 本地盘，绝不挂载 Google Drive）----------------
WORKDIR = "/content/qwen4"
MODELS_DIR = "/content/models"
VENV = "/content/vllm-venv"
VLLM_BIN = f"{VENV}/bin/vllm"
VENV_PY = f"{VENV}/bin/python"
VLLM_LOG = f"{WORKDIR}/vllm.log"
TUNNEL_LOG = f"{WORKDIR}/tunnel.log"
GATEWAY_LOG = f"{WORKDIR}/gateway.log"
KEY_FILE = f"{WORKDIR}/API_KEY.txt"
GW_CONFIG = f"{WORKDIR}/gateway_config.json"
STATE_FILE = f"{WORKDIR}/state.json"
os.makedirs(WORKDIR, exist_ok=True); os.makedirs(MODELS_DIR, exist_ok=True)

# ---------------- 可选：HF_TOKEN（Colab 左侧「密钥」里添加名为 HF_TOKEN 的 secret；这些仓库均为公开，不填也能下载）----------------
HF_TOKEN = os.environ.get("HF_TOKEN", "")
try:
    from google.colab import userdata
    HF_TOKEN = userdata.get("HF_TOKEN") or HF_TOKEN
except Exception:
    pass
print("HF_TOKEN:", "已设置" if HF_TOKEN else "未设置（公开仓库可正常下载）")

# ---------------- 工具函数 ----------------
def run(cmd, check=True, env=None, cwd=None):
    """运行命令并实时打印输出。cmd 可为 list 或 str(shell)。"""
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
    st = {}
    if os.path.exists(STATE_FILE):
        st = json.load(open(STATE_FILE))
    st.update(kw)
    json.dump(st, open(STATE_FILE, "w"))
    return st

def hf_repo_size_gb(repo_id):
    """通过 HF API 统计仓库总大小(GB)，失败返回 None。"""
    try:
        req = urllib.request.Request(f"https://huggingface.co/api/models/{repo_id}?blobs=true")
        if HF_TOKEN:
            req.add_header("Authorization", f"Bearer {HF_TOKEN}")
        d = json.load(urllib.request.urlopen(req, timeout=30))
        return sum((s.get("size") or 0) for s in d["siblings"]) / 1e9
    except Exception as e:
        print("(无法从 HF API 获取仓库大小:", e, ")")
        return None
print("配置完成。")
''')

md(r"""
## ② 硬件校验与分支选择
运行 `nvidia-smi`，解析总显存：
- **≥ 90GB（G4 / RTX PRO 6000 96GB）→ BF16 分支**，`--max-model-len 65536`
- **约 24GB（L4）→ 4-bit 量化分支**，`--max-model-len 16384`
- 其它显存（含 80GB 的 H100/A100：放不下 72.7GB 权重 + 0.90 的显存上限）→ 明确报错并给出建议；检测到 H100 会先给出成本警告。
- 同时检查主机内存（N-gram 表放内存）和本地磁盘空间。
""")
code(r'''
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)

q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                   capture_output=True, text=True)
if q.returncode != 0 or not q.stdout.strip():
    raise RuntimeError("找不到 GPU。请在 Colab 菜单：代码执行程序 → 更改运行时类型 → 选择 G4（备选 L4）后重新运行。")
gpu_name, mem_mib, driver = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]
mem_mib = int(mem_mib); mem_gb = mem_mib * 1.048576 / 1000  # MiB -> GB(10^9)
print(f"GPU: {gpu_name} | 显存 {mem_mib} MiB (~{mem_gb:.0f} GB) | 驱动 {driver}")

m = re.search(r"CUDA Version:\s*([\d.]+)", subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
cuda_drv = m.group(1) if m else "?"
print("驱动支持的 CUDA 版本:", cuda_drv)
try:
    if float(cuda_drv) < 13.0:
        print("⚠️ 驱动 CUDA < 13.0：vLLM nightly 默认是 CUDA 13 构建，可能无法运行。若后续安装/启动报 CUDA 相关错误，请换新的运行时或固定一个旧 commit 的轮子（VLLM_WHEEL_URL）。")
except ValueError:
    pass

if "H100" in gpu_name:
    print("🚨 检测到 H100：Compute Units 消耗非常快，且 80GB 放不下 BF16 满血版。")
    if not ALLOW_H100:
        raise RuntimeError("已按要求拒绝使用 H100。请把运行时切换到 G4（或 L4），或在配置里把 ALLOW_H100 设为 True。")

if FORCE_BRANCH != "auto":
    BRANCH = FORCE_BRANCH
elif mem_gb >= 90:
    BRANCH = "bf16"
elif 20 <= mem_gb <= 26:
    BRANCH = "4bit"
else:
    raise RuntimeError(
        f"显存 ~{mem_gb:.0f}GB 不在支持范围：BF16 需要 ≥90GB（G4 96GB），4-bit 分支面向 24GB（L4）。"
        "如果你有 48–80GB 显存，可把 FORCE_BRANCH 设为 'fp8'（官方 FP8，GPU 权重 ~39.7GB）。")

if BRANCH == "bf16":
    MODEL_ID, MAX_MODEL_LEN, NEED_RAM_GB = MODEL_ID_BF16, MAX_MODEL_LEN_G4, 50
elif BRANCH == "fp8":
    MODEL_ID, MAX_MODEL_LEN, NEED_RAM_GB = MODEL_ID_FP8, MAX_MODEL_LEN_G4, 30
elif BRANCH == "4bit":
    MODEL_ID, MAX_MODEL_LEN, NEED_RAM_GB = MODEL_ID_4BIT, MAX_MODEL_LEN_L4, 40
else:
    raise ValueError("FORCE_BRANCH 只能是 auto/bf16/fp8/4bit")
print(f"\n==> 选择分支: {BRANCH} | 模型: {MODEL_ID} | max-model-len: {MAX_MODEL_LEN}")
if BRANCH == "4bit":
    print("⚠️ L4/4-bit 分支是实验性的：社区 4-bit 版 GPU 常驻权重 ~22–24GB，24GB 显存很紧，可能 OOM；已默认启用 CPU offload 并关闭 MTP。")

# 主机内存（N-gram 表会放在主机内存里）
meminfo = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
ram_gb = meminfo["MemTotal"] / 1024 / 1024 * 1.073741824
print(f"主机内存: {ram_gb:.0f} GB (该分支至少需要 ~{NEED_RAM_GB} GB)")
if ram_gb < NEED_RAM_GB:
    raise RuntimeError(f"主机内存不足：{ram_gb:.0f}GB < {NEED_RAM_GB}GB。N-gram 嵌入表需放主机内存。可尝试 Colab 的『高 RAM』或改用 FORCE_BRANCH='fp8'。")

# 本地磁盘（/content 是本地 SSD，不是 Drive）
MODEL_SIZE_GB = hf_repo_size_gb(MODEL_ID)
need_disk = (MODEL_SIZE_GB or 120) + 20   # + vLLM venv / 缓存 余量
free_gb = shutil.disk_usage("/content").free / 1e9
print(f"模型仓库大小: {MODEL_SIZE_GB and round(MODEL_SIZE_GB,1)} GB | /content 剩余: {free_gb:.0f} GB | 需要约 {need_disk:.0f} GB")
if free_gb < need_disk:
    raise RuntimeError(f"本地磁盘不足：剩余 {free_gb:.0f}GB < 需要 {need_disk:.0f}GB。请换更大磁盘的运行时，或改用 FORCE_BRANCH='fp8'。")

SERVED_NAME = SERVED_MODEL_NAME
MODEL_DIR = f"{MODELS_DIR}/{MODEL_ID.split('/')[-1]}"
save_state(branch=BRANCH, model_id=MODEL_ID, model_dir=MODEL_DIR, served_name=SERVED_NAME, gpu=gpu_name)
print("硬件校验通过 ✅")
''')

md(r"""
## ③ 安装 vLLM 与 hf_transfer（独立 venv，不污染 Colab 自带环境）
Qwen4 的 `qwen4` tool/reasoning parser 只在较新的 vLLM main（≥0.35.0rc1）里，所以安装 **nightly 轮子**。安装后会检查 parser 文件是否存在。耗时约 3–8 分钟。
""")
code(r'''
run([sys.executable, "-m", "pip", "install", "-q", "-U", "uv", "requests"])
if not os.path.exists(VENV_PY):
    run([sys.executable, "-m", "uv", "venv", VENV, "--python", "3.12"])

wheel = VLLM_WHEEL_URL
if not wheel:
    try:
        idx_url = "https://wheels.vllm.ai/nightly/vllm/"
        html = urllib.request.urlopen(idx_url, timeout=30).read().decode()
        links = [h for h in re.findall(r'href="([^"]+)"', html) if h.endswith("x86_64.whl")]
        wheel = urllib.parse.urljoin(idx_url, links[-1])
    except Exception as e:
        print("无法解析 nightly 索引页:", e)
if wheel:
    print("vLLM 轮子:", wheel)
    spec = [wheel]
    extra = []
else:
    spec = ["vllm"]
    extra = ["--extra-index-url", "https://wheels.vllm.ai/nightly", "--prerelease", "allow"]

run([sys.executable, "-m", "uv", "pip", "install", "--python", VENV_PY, "-U", *spec, "hf_transfer", "huggingface_hub",
     "--torch-backend=auto", *extra])

run([VENV_PY, "-c", "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.version.cuda)"])
chk = subprocess.run([VENV_PY, "-c",
    "import importlib.util as u; print(all(u.find_spec(m) for m in ['vllm.tool_parsers.qwen4_engine_tool_parser','vllm.reasoning.qwen4_engine_reasoning_parser']))"],
    capture_output=True, text=True)
if "True" not in chk.stdout:
    raise RuntimeError("安装的 vLLM 不含 Qwen4 的 tool/reasoning parser（版本太旧）。请确认使用 nightly 轮子（VLLM_WHEEL_URL 留空重试）。\n" + chk.stdout + chk.stderr)
print("vLLM 已安装，Qwen4 解析器可用 ✅")
''')

md("## ④ 安装 cloudflared（免配置公网 HTTPS 隧道）")
code(r'''
if shutil.which("cloudflared") is None:
    run("curl -fsSL -o /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared")
run(["cloudflared", "--version"])
''')

md(r"""
## ⑤ 下载权重到 Colab 本地盘
使用 `hf_transfer`（`HF_HUB_ENABLE_HF_TRANSFER=1`）高速下载到 `/content/models`（**本地 SSD，不是 Google Drive**）。BF16 约 114GB，视网速需要 10–30 分钟，可断点续传，重跑本 Cell 即可。
""")
code(r'''
dl_env = dict(os.environ)
dl_env.update({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/content/hf_home"})
if HF_TOKEN:
    dl_env["HF_TOKEN"] = HF_TOKEN
script = f"""
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id={MODEL_ID!r}, local_dir={MODEL_DIR!r}, max_workers=16)
print('下载完成:', p)
"""
t0 = time.time()
run([VENV_PY, "-c", script], env=dl_env)
print(f"下载耗时 {(time.time()-t0)/60:.1f} 分钟")
run(["du", "-sh", MODEL_DIR])
print("磁盘:", shutil.disk_usage("/content"))
''')

md(r"""
## ⑥ 启动 vLLM OpenAI 兼容服务（后台）
- 生成高强度随机 `API_KEY`（`clk-...`），写入 `/content/qwen4/API_KEY.txt`（权限 600）。**不使用 vLLM 自带的 `--api-key`**：它只保护 `/v1/*`，`/invocations`、`/tokenize`、`/metrics` 等路由即使设了 Key 也对外开放；改由下一个 Cell 的网关对**所有**路由校验 Key。
- vLLM 只监听 `127.0.0.1:8001`，日志写入 `vllm.log`。
- 开启 tool calling（`--enable-auto-tool-choice --tool-call-parser qwen4`）与思考内容解析（`--reasoning-parser qwen4`）。
- 轮询 `/health` 最长 15 分钟，失败时打印日志尾部。
""")
code(r'''
API_KEY = "clk-" + secrets.token_urlsafe(32)
_fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # 创建时就是 600，没有先公开再改权限的窗口
with os.fdopen(_fd, "w") as _f:
    _f.write(API_KEY)

cmd = [VLLM_BIN, "serve", MODEL_DIR,
       "--host", HOST, "--port", str(VLLM_PORT),
       "--served-model-name", SERVED_NAME,
       "--trust-remote-code",
       "--enable-prefix-caching",
       "--max-model-len", str(MAX_MODEL_LEN),
       "--gpu-memory-utilization", str(GPU_MEM_UTIL),
       "--disable-flashinfer-autotune",
       "--kv-cache-dtype", "nvfp4",
       "--attention-config.indexer_kv_dtype", "fp8",
       "--enable-auto-tool-choice", "--tool-call-parser", "qwen4",
       "--reasoning-parser", "qwen4"]
if USE_MTP and BRANCH != "4bit":
    cmd += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 3, "index_share_for_mtp_iteration": True})]
if BRANCH == "4bit" and CPU_OFFLOAD_GB_L4:
    cmd += ["--cpu-offload-gb", str(CPU_OFFLOAD_GB_L4)]
cmd += list(EXTRA_VLLM_ARGS)

env = dict(os.environ)
env.update({"VLLM_NO_USAGE_STATS": "1", "VLLM_ENGINE_READY_TIMEOUT_S": "1800", "HF_HUB_OFFLINE": "1",
            "PATH": f"{VENV}/bin:" + env.get("PATH", "")})
print("启动命令:\n ", " ".join(cmd))

logf = open(VLLM_LOG, "w")
vllm_proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
save_state(vllm_pid=vllm_proc.pid, vllm_port=VLLM_PORT)
print("vLLM PID:", vllm_proc.pid, "| 日志:", VLLM_LOG)

import requests
t0 = time.time(); ready = False; last_print = 0
while time.time() - t0 < HEALTH_TIMEOUT_S:
    if vllm_proc.poll() is not None:
        print(f"❌ vLLM 进程已退出 (code {vllm_proc.returncode})。日志尾部：\n")
        print(tail(VLLM_LOG, 120))
        raise RuntimeError("vLLM 启动失败，见上方日志（常见原因：显存/主机内存不足、vLLM 版本太旧、CUDA 驱动不匹配）")
    try:
        if requests.get(f"http://{HOST}:{VLLM_PORT}/health", timeout=3).status_code == 200:
            ready = True; break
    except Exception:
        pass
    if time.time() - last_print > 30:
        last_print = time.time()
        print(f"[{int(time.time()-t0)}s] 等待 vLLM 就绪… 最新日志: {tail(VLLM_LOG, 1).strip()[:160]}")
    time.sleep(5)
if not ready:
    print(tail(VLLM_LOG, 120))
    raise TimeoutError(f"{HEALTH_TIMEOUT_S//60} 分钟内 vLLM 未就绪，见上方日志尾部")
print(f"✅ vLLM 已就绪，用时 {time.time()-t0:.0f}s")
r = requests.get(f"http://{HOST}:{VLLM_PORT}/v1/models", timeout=10)
print("本地 vLLM /v1/models:", r.status_code, [x["id"] for x in r.json()["data"]])
''')

md(r"""
## ⑥b 启动鉴权网关（对所有路由校验 Key，只有它经隧道公开）
网关是 `stack/gateway.py`（和全家桶用的同一份）：除 `/health` 外，**任何**路径不带 Key 都是 401，已知路由再转发给 vLLM。
""")
writefile("gateway.py", "/content/qwen4/gateway.py")
code(r'''
run([sys.executable, "-m", "uv", "pip", "install", "--python", VENV_PY, "-q",
     "fastapi>=0.115", "uvicorn>=0.30", "httpx>=0.27", "python-multipart>=0.0.9"])
gw_cfg = {"api_key_file": KEY_FILE, "transcode_audio": False,
          "models": [{"id": SERVED_NAME, "role": "chat", "port": VLLM_PORT, "backend_model": SERVED_NAME, "core": True,
                      "root": MODEL_ID, "max_model_len": MAX_MODEL_LEN, "endpoint": "/v1/chat/completions"}]}
json.dump(gw_cfg, open(GW_CONFIG, "w"), indent=1)
gw_env = dict(os.environ, GATEWAY_CONFIG=GW_CONFIG, GATEWAY_HOST=HOST, GATEWAY_PORT=str(PORT))
gw_proc = subprocess.Popen([VENV_PY, f"{WORKDIR}/gateway.py"], stdout=open(GATEWAY_LOG, "w"), stderr=subprocess.STDOUT,
                           env=gw_env, start_new_session=True)
save_state(gateway_pid=gw_proc.pid)
t0 = time.time(); gw_ok = False
while time.time() - t0 < 60:
    if gw_proc.poll() is not None:
        print(tail(GATEWAY_LOG, 40)); raise RuntimeError("网关进程退出，见上方日志")
    try:
        if requests.get(f"http://{HOST}:{PORT}/health", timeout=3).status_code == 200:
            gw_ok = True; break
    except Exception:
        pass
    time.sleep(2)
assert gw_ok, "网关 60 秒内未就绪：" + tail(GATEWAY_LOG, 40)
_no = requests.get(f"http://{HOST}:{PORT}/v1/models", timeout=5).status_code
_yes = requests.get(f"http://{HOST}:{PORT}/v1/models", headers={"Authorization": f"Bearer {API_KEY}"}, timeout=5).status_code
print("本机检查：不带 Key →", _no, "| 带 Key →", _yes)
assert _no == 401 and _yes == 200, "网关 Key 校验异常，已停止（没有开隧道）"
print("鉴权网关就绪 ✅")
''')

md("## ⑦ 启动 Cloudflare 公网隧道并提取地址")
code(r'''
tun_log = open(TUNNEL_LOG, "w")
tunnel_proc = subprocess.Popen(["cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://{HOST}:{PORT}"],
                               stdout=tun_log, stderr=subprocess.STDOUT, start_new_session=True)
save_state(tunnel_pid=tunnel_proc.pid)

PUBLIC_URL = None
t0 = time.time()
while time.time() - t0 < 120:
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", tail(TUNNEL_LOG, 200))
    if m:
        PUBLIC_URL = m.group(0); break
    if tunnel_proc.poll() is not None:
        print(tail(TUNNEL_LOG, 50)); raise RuntimeError("cloudflared 已退出，见上方日志")
    time.sleep(2)
if not PUBLIC_URL:
    print(tail(TUNNEL_LOG, 50)); raise TimeoutError("120 秒内未获取到 trycloudflare 地址")
BASE_URL = PUBLIC_URL + "/v1"
save_state(public_url=PUBLIC_URL)
print("公网地址:", PUBLIC_URL)
''')

md(r"""
## ⑧ 端到端验收（全部通过公网隧道地址）
1. 带 Key 请求 `/v1/models` → 200
2. **不带 Key** 请求 → 必须 401（确认隧道没有裸奔）
3. 非流式 chat completion（关闭思考，计时）
4. 流式 chat completion：测 TTFT（首 token 延迟）与 tokens/s
5. （附加）tool calling 小测试
> 新建的 quick tunnel 域名偶尔需要几十秒才能解析，下面会自动重试。
""")
code(r'''
H = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

# 1) /v1/models（带 Key），重试等待隧道 DNS 生效
r = None; t0 = time.time()
while time.time() - t0 < 180:
    try:
        r = requests.get(f"{BASE_URL}/models", headers=H, timeout=15)
        if r.status_code == 200: break
    except Exception as e:
        r = None; err = e
    time.sleep(5)
assert r is not None and r.status_code == 200, f"公网 /v1/models 失败: {r and r.status_code} {r and r.text[:200]}"
print("1) /v1/models (带 Key):", r.status_code, [x["id"] for x in r.json()["data"]])

# 2) 不带 Key 必须 401
r_nokey = requests.get(f"{BASE_URL}/models", timeout=15)
r_bad = requests.get(f"{BASE_URL}/models", headers={"Authorization": "Bearer clk-wrong"}, timeout=15)
print("2) 不带 Key:", r_nokey.status_code, "| 错误 Key:", r_bad.status_code)
assert r_nokey.status_code == 401 and r_bad.status_code == 401, "❌ 隧道未强制校验 API Key！请立即运行最底部的停止 Cell"
r_nokey2 = requests.post(f"{BASE_URL}/chat/completions", json={"model": SERVED_NAME, "messages": [{"role": "user", "content": "hi"}]}, timeout=15)
assert r_nokey2.status_code == 401, "❌ chat/completions 未校验 Key！"
# vLLM 自带的 --api-key 不保护的路由：经网关必须同样 401（不带 Key / 错 Key）
_leaky = []
for _meth, _path in [("POST", "/invocations"), ("POST", "/tokenize"), ("POST", "/detokenize"), ("GET", "/metrics"),
                     ("GET", "/server_info"), ("POST", "/v1/completions"), ("GET", "/")]:
    for _hdr in ({}, {"Authorization": "Bearer clk-wrong"}):
        _rr = requests.request(_meth, PUBLIC_URL + _path, json={"model": SERVED_NAME}, headers=_hdr, timeout=20)
        if _rr.status_code != 401:
            _leaky.append((_meth, _path, _rr.status_code))
assert not _leaky, f"❌ 有路由没有强制校验 Key：{_leaky}。请立即运行最底部的停止 Cell"
print("   ✅ 未授权请求均被拒绝 (401)，包括 /invocations、/tokenize、/metrics")

# 3) 非流式
body = {"model": SERVED_NAME, "messages": [{"role": "user", "content": "用一句话介绍你自己。"}],
        "max_tokens": 128, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": False}}
t0 = time.time()
r = requests.post(f"{BASE_URL}/chat/completions", headers=H, json=body, timeout=300)
dt = time.time() - t0
assert r.status_code == 200, r.text[:500]
j = r.json()
print(f"3) 非流式 {dt:.2f}s | usage={j['usage']}\n   回复: {j['choices'][0]['message']['content']}")

# 4) 流式：TTFT 与 tokens/s
body = {"model": SERVED_NAME, "messages": [{"role": "user", "content": "写一首关于大模型的四行短诗，然后解释一下它的含义。"}],
        "max_tokens": 400, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "stream": True,
        "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
t0 = time.time(); ttft = None; n_chunks = 0; usage = None; text = ""
with requests.post(f"{BASE_URL}/chat/completions", headers=H, json=body, stream=True, timeout=300) as resp:
    assert resp.status_code == 200, resp.text[:500]
    for line in resp.iter_lines():
        if not line or not line.startswith(b"data: "): continue
        data = line[6:]
        if data == b"[DONE]": break
        ch = json.loads(data)
        if ch.get("usage"): usage = ch["usage"]
        if ch.get("choices"):
            d = ch["choices"][0].get("delta", {})
            piece = d.get("content") or d.get("reasoning") or d.get("reasoning_content")
            if piece:
                if ttft is None: ttft = time.time() - t0
                n_chunks += 1; text += piece
total = time.time() - t0
out_tok = (usage or {}).get("completion_tokens", n_chunks)
gen_time = max(total - (ttft or 0), 1e-6)
print(f"4) 流式: TTFT={ttft:.2f}s | 总耗时={total:.2f}s | 输出 {out_tok} tokens | 解码速度≈{out_tok/gen_time:.1f} tokens/s（含公网往返）")
print("   回复片段:", text[:120].replace("\n", " "), "…")

# 5) tool calling 小测试（非致命）
try:
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "查询城市天气",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    body = {"model": SERVED_NAME, "messages": [{"role": "user", "content": "北京现在天气怎么样？请调用工具。"}],
            "tools": tools, "tool_choice": "auto", "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": False}}
    msg = requests.post(f"{BASE_URL}/chat/completions", headers=H, json=body, timeout=300).json()["choices"][0]["message"]
    print("5) tool_calls:", msg.get("tool_calls") or ("(未触发工具调用) " + str(msg.get("content"))[:100]))
except Exception as e:
    print("5) tool calling 测试异常（不影响服务）:", e)
print("\n✅ 端到端验收完成")
''')

md("## ⑨ 交付信息（可直接复制）")
code(r'''
py_snippet = f"""from openai import OpenAI
client = OpenAI(base_url="{BASE_URL}", api_key="{API_KEY}")
resp = client.chat.completions.create(
    model="{SERVED_NAME}",
    messages=[{{"role": "user", "content": "你好，介绍一下你自己"}}],
    temperature=1.0, top_p=0.95,
    extra_body={{"top_k": 20, "chat_template_kwargs": {{"reasoning_effort": "high"}}}},  # 关闭思考: {{"enable_thinking": False}}
)
m = resp.choices[0].message
print(getattr(m, "reasoning", None) or getattr(m, "reasoning_content", None))  # 思考内容(若有)
print(m.content)"""

curl_snippet = f"""curl {BASE_URL}/chat/completions \\
  -H "Authorization: Bearer {API_KEY}" -H "Content-Type: application/json" \\
  -d '{{"model": "{SERVED_NAME}", "messages": [{{"role": "user", "content": "你好"}}], "max_tokens": 256, "chat_template_kwargs": {{"enable_thinking": false}}}}'"""

print("=" * 72)
print("Base URL :", BASE_URL)
print("API Key  :", API_KEY)
print("Model    :", SERVED_NAME, f"(实际权重: {MODEL_ID}, 分支: {BRANCH}, max-model-len: {MAX_MODEL_LEN})")
print("=" * 72)
print("\n# ---- Python OpenAI SDK (pip install openai) ----\n" + py_snippet)
print("\n# ---- curl ----\n" + curl_snippet)
print("""
# ---- 资源释放 ----
1) 用完后运行本 Notebook 最底部的『停止与清理』Cell（把 STOP_NOW 改成 True）：会杀掉 vLLM / cloudflared 并释放 GPU，
   然后自动 runtime.unassign() 断开并释放 Colab 运行时。
2) 或者手动：菜单『代码执行程序 → 断开连接并删除运行时』。
3) 注意：trycloudflare 地址每次重启都会变；公网地址只有拿到 API Key 的人能调用（401 校验），但请勿公开分享 Key。
   注：网关对除 /health（只返回状态，无数据）以外的所有路由校验 Key；vLLM 本身只监听 127.0.0.1。
""")
''')

md(r"""
## ⑩ 保活（Run all 的最后一个 Cell，会一直运行）
每 60 秒打印 vLLM / 隧道状态与 GPU 显存占用，避免 Colab 因空闲断开。
**这个 Cell 不会自行结束**；要结束服务，请中断它（■ 按钮）后运行下面的「停止与清理」Cell。
""")
code(r'''
def gpu_line():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    try:
        u, t, util, temp = [x.strip() for x in o.splitlines()[0].split(",")]
        return f"GPU 显存 {int(u)/1024:.1f}/{int(t)/1024:.1f} GiB | 利用率 {util}% | {temp}°C"
    except Exception:
        return "GPU: " + o

print(f"保活开始。Base URL: {BASE_URL}  (中断此 Cell 不会停止服务；停止请运行最后的清理 Cell)")
try:
    while True:
        try:
            h = requests.get(f"http://{HOST}:{PORT}/health", timeout=5).status_code
        except Exception as e:
            h = f"ERR({type(e).__name__})"
        v_alive = vllm_proc.poll() is None
        t_alive = tunnel_proc.poll() is None
        g_alive = gw_proc.poll() is None
        print(f"[{time.strftime('%H:%M:%S')}] gateway health={h} vLLM={'up' if v_alive else 'DOWN'} gateway={'up' if g_alive else 'DOWN'} | tunnel={'up' if t_alive else 'DOWN'} | {gpu_line()}", flush=True)
        if not v_alive:
            print("❌ vLLM 进程已退出，日志尾部：\n" + tail(VLLM_LOG, 60)); break
        if not g_alive:
            print("❌ 网关已退出，日志尾部：\n" + tail(GATEWAY_LOG, 30)); break
        if not t_alive:
            print("❌ cloudflared 已退出，日志尾部：\n" + tail(TUNNEL_LOG, 30)); break
        time.sleep(60)
except KeyboardInterrupt:
    print("保活已手动中断（服务仍在后台运行）。需要停止并释放资源，请运行下面的『停止与清理』Cell。")
''')

md(r"""
## ⑪ 停止与清理（单独 Cell，Run all 不会执行它）
把下面的 `STOP_NOW = False` 改成 `True` 再单独运行此 Cell：杀掉 vLLM 与 cloudflared、释放 GPU，并调用 `runtime.unassign()` 断开并释放运行时（停止 Compute Units 计费）。
> 即使内核重启过，它也会读取 `/content/qwen4/state.json` 里的 PID，并用 `pkill` 兜底。
""")
code(r'''
STOP_NOW = False        # ← 改成 True 后运行本 Cell
UNASSIGN_RUNTIME = True # 清理完成后是否断开并删除 Colab 运行时（强烈建议 True，防止空闲继续扣 Compute Units）

if not STOP_NOW:
    print("⏸ 未执行：请把 STOP_NOW 设为 True 后再运行本 Cell。")
else:
    import signal, os, json, time, subprocess
    st = json.load(open("/content/qwen4/state.json")) if os.path.exists("/content/qwen4/state.json") else {}
    for key in ("tunnel_pid", "gateway_pid", "vllm_pid"):
        pid = st.get(key)
        if not pid: continue
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            print("已发送 SIGTERM:", key, pid)
        except ProcessLookupError:
            print("进程已不存在:", key, pid)
        except Exception as e:
            print("kill 失败:", key, pid, e)
    time.sleep(8)
    for pat in ("cloudflared tunnel", "vllm serve", "VLLM::", "/content/qwen4/gateway.py"):
        subprocess.run(["pkill", "-9", "-f", pat])
    time.sleep(3)
    print(subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
    print("✅ 服务已停止，GPU 显存已释放。")
    if UNASSIGN_RUNTIME:
        print("正在断开并释放 Colab 运行时 …")
        from google.colab import runtime
        runtime.unassign()
''')

# deterministic cell ids so rebuilding never produces noise diffs (CI checks the notebooks are up to date)
for _i, _c in enumerate(cells):
    _c["id"] = hashlib.sha1(f"deploy_single_qwen4.ipynb:{_i}".encode()).hexdigest()[:8]
nb["cells"] = cells
nb["metadata"] = {
    "accelerator": "GPU",
    "colab": {"name": "deploy_single_qwen4.ipynb", "provenance": [], "gpuType": "G4"},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.validate(nb)
_out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks")
os.makedirs(_out, exist_ok=True)
nbf.write(nb, os.path.join(_out, "deploy_single_qwen4.ipynb"))
print("wrote", len(cells), "cells")
