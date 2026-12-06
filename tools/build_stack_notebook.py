"""Build the model-stack notebook: Qwen4 LLM + embeddings + reranker + ASR + TTS behind one gateway/tunnel/key.

Usage:  python build_stack_notebook.py                         (writes notebooks/deploy_stack_h100.ipynb)
        python build_stack_notebook.py --gpu a100              (writes notebooks/deploy_stack_a100.ipynb; patches in a100_profile.py)
        python build_stack_notebook.py --gpu a100 --services llm
            (writes notebooks/deploy_llm_a100.ipynb: decision LLM only, ~0.90 GPU memory, 131072 context first)
The service scripts live in ./stack/ (gateway.py, tts_server.py, fw_server.py, qwen3_reranker.jinja)
and are embedded as %%writefile cells; tests in ./stack/tests run them locally against stubs.
"""
import argparse
import os
import hashlib
import nbformat as nbf

_ap = argparse.ArgumentParser()
_ap.add_argument("--gpu", choices=["h100", "a100"], default="h100", help="target GPU profile (default h100)")
_ap.add_argument("--services", choices=["all", "llm"], default="all",
                 help="all = full stack (default); llm = decision model only, writes deploy_llm_<gpu>.ipynb")
_args = _ap.parse_args()
PROFILE = _args.gpu
SERVICES_PROFILE = _args.services

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STACK_SRC = os.path.join(ROOT, "stack")
NB_DIR = os.path.join(ROOT, "notebooks")
nb = nbf.v4.new_notebook()
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


def writefile(src_name, dst):
    body = open(os.path.join(STACK_SRC, src_name)).read().rstrip("\n")
    cells.append(nbf.v4.new_code_cell(f"%%writefile {dst}\n{body}\n"))


md(r"""
# 一键部署「模型全家桶」到 Colab H100（Qwen4 + 向量 + 重排 + 语音识别 + 中文配音）

**用法：** 运行时类型选 **H100（80GB）**，建议勾选「高 RAM」→ 菜单 `代码执行程序 / Runtime → 全部运行 / Run all`。
倒数第二个 Cell（保活）会一直运行，**不要手动中断**；用完后把最底部「停止与清理」Cell 里的 `STOP_NOW` 改成 `True` 再单独运行（会 `runtime.unassign()` 释放运行时，停止扣计算单元）。

| 角色 | 对外 model 名 | 实际权重（已在 Hugging Face 核实） | 路由 |
|---|---|---|---|
| 大模型（带思考） | `qwen4-35b-a3b` | `Qwen/Qwen4-35B-A3B-FP8`（vLLM nightly，qwen4 工具/思考解析器，MTP） | `/v1/chat/completions` |
| 大模型（不思考，快） | `qwen4-35b-a3b-fast` | 同上，网关自动加 `reasoning_effort: "none"` | `/v1/chat/completions` |
| 向量 | `qwen3-embedding-4b` | `Qwen/Qwen3-Embedding-4B`（2560 维，支持 `dimensions` 截断） | `/v1/embeddings` |
| 重排 | `qwen3-reranker-4b` | `Qwen/Qwen3-Reranker-4B`（vLLM 官方 hf-overrides + 打分模板） | `/v1/rerank`、`/rerank`、`/v2/rerank`、`/v1/score` |
| 语音识别 | `qwen3-asr-1.7b`（失败时自动换 `faster-whisper-large-v3`） | `Qwen/Qwen3-ASR-1.7B` | `/v1/audio/transcriptions` |
| 中文配音 | `cosyvoice3-0.5b` | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | `/v1/audio/speech`、`/v1/audio/voices` |

所有服务只监听 `127.0.0.1`；对外只有**一个网关端口**经 **一个** Cloudflare 临时隧道暴露，用**一把** `clk-...` Key 校验：除 `/health` 外，任何路由不带 Key 都返回 401。

**流程：** ① 配置 → ② 硬件/内存/磁盘校验与显存预算 → ③ 安装 vLLM、网关、cloudflared → ④ 安装配音环境 → ⑤ 下载权重 → ⑥ 生成 Key、写入服务脚本 → ⑦ 启动大模型 → ⑧ 向量+重排 → ⑨ 语音识别 → ⑩ 配音 → ⑪ 网关+隧道 → ⑫ 公网端到端验收 → ⑬ 交付信息 → ⑭ 保活 → ⑮ 停止与清理

> ⚠️ **显存很紧（80GB 装 5 个模型）。** 启动顺序固定为：大模型 → 向量 → 重排 → 语音识别 → 配音，每启动一个就打印一次 `nvidia-smi`。大模型、向量、重排是**核心**，失败会停下并打印日志；**配音、语音识别是可选的**，失败/显存不够只会记录原因并跳过，其它服务照常交付。
> 大模型启动失败会自动降级重试：上下文 131072 → 65536 → 32768；若 H100 不支持 NVFP4 KV 缓存则自动改用 FP8 KV。
> 只要决策大模型、不要向量/重排/语音时：把 ① 里的 `SERVICES_SET` 改成 `"llm"`（整卡给大模型，显存比例自动提到 0.90，优先冲 131072 上下文）。也可以直接打开 `deploy_llm_a100.ipynb`，无需改配置。
""")

md("## ① 配置（只需改这里）")
code(r'''
import os, sys, re, json, time, shutil, secrets, signal, difflib, subprocess, urllib.request, urllib.parse

# ---------------- 模型仓库 ID（2026-12-06 已在 Hugging Face API 核实存在、公开、非 gated）----------------
LLM_ID    = "Qwen/Qwen4-35B-A3B-FP8"                 # 60.2GB：GPU 常驻 39.7GB + N-gram 表 20.5GB 放主机内存
EMBED_ID  = "Qwen/Qwen3-Embedding-4B"                # 8.1GB，2560 维（MRL，可截断到 32~2560）
RERANK_ID = "Qwen/Qwen3-Reranker-4B"                 # 8.1GB
ASR_ID    = "Qwen/Qwen3-ASR-1.7B"                    # 4.7GB（vLLM 原生 Qwen3ASRForConditionalGeneration）
TTS_ID    = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"   # 9.75GB 仓库，只下载推理需要的约 6.4GB
FW_ID     = "Systran/faster-whisper-large-v3"        # 3.1GB，仅在 Qwen3-ASR 起不来时才下载
COSYVOICE_GIT    = "https://github.com/FunAudioLLM/CosyVoice.git"
COSYVOICE_COMMIT = "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc"   # 2026-05-26 main，固定版本

# ---------------- 对外 model 名 ----------------
LLM_NAME, LLM_FAST_NAME = "qwen4-35b-a3b", "qwen4-35b-a3b-fast"
EMBED_NAME, RERANK_NAME = "qwen3-embedding-4b", "qwen3-reranker-4b"
ASR_NAME, FW_NAME, TTS_NAME = "qwen3-asr-1.7b", "faster-whisper-large-v3", "cosyvoice3-0.5b"
# 「不思考」别名默认参数（官方 recipe：思考关闭时 temperature=0.7, top_p=0.8, top_k=20）；客户端传了同名参数则以客户端为准
FAST_DEFAULTS = {"reasoning_effort": "none", "temperature": 0.7, "top_p": 0.8, "top_k": 20}

# ---------------- 开关 ----------------
ALLOW_H100      = True    # 默认允许 H100。想避免 H100 过快消耗计算单元就改 False（检测到 H100 直接终止）
ENABLE_ASR      = True    # 语音识别（可选服务）
ASR_FALLBACK_FW = True    # Qwen3-ASR 失败时改用 faster-whisper large-v3
ENABLE_TTS      = True    # CosyVoice3 配音（可选服务）
# 要启动的服务："all" = 全家桶；"llm" = 只部署决策大模型（整卡给它，显存比例自动提到 0.90，优先 131072 上下文）。
# 也可以写逗号列表，例如 "llm,embed"。ENABLE_ASR / ENABLE_TTS 仍可单独关掉可选服务。
SERVICES_SET    = "all"
TEXT_ONLY       = True    # 大模型只开文本（--language-model-only，省掉视觉编码器显存）；要看图改 False（显存更紧）
USE_MTP         = True    # Qwen4 自带 MTP 投机解码（官方推荐）
TTS_FP16        = True    # CosyVoice3 半精度，省显存
TTS_USE_RL      = False   # True = 用仓库里的 llm.rl.pt（官方表格里 RL 版 CER 更低，但未在本 Notebook 验证）

# ---------------- 显存预算（vLLM 的 --gpu-memory-utilization 是「占整卡显存的比例」，各进程独立计算）----------------
LLM_GPU_UTIL       = 0.56     # 0.56 × 79.6GiB ≈ 44.6GiB：FP8 权重 ~37GiB + 激活/CUDA Graph ~3GiB + KV/线性注意力状态 ~4.5GiB
LLM_MAX_LEN_LADDER = [131072, 65536, 32768]   # 依次尝试，显存不够自动降
LLM_MAX_NUM_SEQS   = 16       # 每条序列固定占 ~60MB 线性注意力状态，并发上限别开太大
EMBED_GPU_UTIL     = 0.13     # ≈10.4GiB：BF16 权重 7.5GiB + 余量（显存不够会自动改 FP8 量化重试）
RERANK_GPU_UTIL    = 0.13     # ≈10.4GiB
ASR_GPU_UTIL       = 0.08     # ≈6.4GiB：权重 4.4GiB + 余量
POOL_MAX_LEN       = 8192     # 向量/重排单条最大 token
ASR_MAX_LEN        = 8192
TTS_MIN_FREE_GIB   = 5.0      # 配音进程至少需要的剩余显存
EXTRA_LLM_ARGS     = []       # 额外 vllm serve 参数
VLLM_WHEEL_URL     = ""       # 留空 = 自动取 https://wheels.vllm.ai/nightly 最新 x86_64 轮子

PORTS = {"gateway": 8000, "llm": 8001, "embed": 8002, "rerank": 8003, "asr": 8004, "tts": 8005}
LLM_TIMEOUT_S, SVC_TIMEOUT_S = 30 * 60, 15 * 60

# ---------------- 路径（全部在 Colab 本地盘，绝不挂载 Google Drive）----------------
STACK, MODELS, LOGS = "/content/stack", "/content/models", "/content/stack/logs"
VENV_VLLM, VENV_GW, VENV_TTS, VENV_FW = "/content/venv-vllm", "/content/venv-gw", "/content/venv-tts", "/content/venv-fw"
VLLM_BIN, VLLM_PY = f"{VENV_VLLM}/bin/vllm", f"{VENV_VLLM}/bin/python"
COSYVOICE_REPO = "/content/CosyVoice"
KEY_FILE, STATE_FILE, GW_CONFIG = f"{STACK}/API_KEY.txt", f"{STACK}/state.json", f"{STACK}/gateway_config.json"
def mdir(repo): return f"{MODELS}/{repo.split('/')[-1]}"
LLM_DIR, EMBED_DIR, RERANK_DIR, ASR_DIR, TTS_DIR, FW_DIR = map(mdir, [LLM_ID, EMBED_ID, RERANK_ID, ASR_ID, TTS_ID, FW_ID])
for d in (STACK, MODELS, LOGS, f"{STACK}/voices"):
    os.makedirs(d, exist_ok=True)

HF_TOKEN = os.environ.get("HF_TOKEN", "")
try:
    from google.colab import userdata
    HF_TOKEN = userdata.get("HF_TOKEN") or HF_TOKEN
except Exception:
    pass
print("HF_TOKEN:", "已设置" if HF_TOKEN else "未设置（这些仓库都是公开的，不填也能下载）")

# ---------------- 服务选择（必须在工具函数之前生效，后面的 Cell 都认 WANTED / ENABLE_*）----------------
_ALLOWED = {"llm", "embed", "rerank", "asr", "tts"}
_raw = SERVICES_SET.strip().lower() if isinstance(SERVICES_SET, str) else ""
if _raw in ("all", "*", "full"):
    WANTED = set(_ALLOWED)
elif _raw in ("llm", "chat"):
    WANTED = {"llm"}
else:
    WANTED = {x.strip() for x in _raw.split(",") if x.strip()}
_bad = WANTED - _ALLOWED
if _bad or "llm" not in WANTED:
    raise ValueError(f"SERVICES_SET={SERVICES_SET!r} 无效：必须包含 llm，且只能是 {sorted(_ALLOWED)} 或 all")
if not ENABLE_ASR:
    WANTED.discard("asr")
if not ENABLE_TTS:
    WANTED.discard("tts")
ENABLE_ASR = "asr" in WANTED
ENABLE_TTS = "tts" in WANTED
if WANTED <= {"llm"} and LLM_GPU_UTIL < 0.85:
    print(f"ℹ️ 只部署大模型：把 LLM_GPU_UTIL 从 {LLM_GPU_UTIL} 提到 0.90，把整卡留给 KV/上下文（全家桶在 0.56–0.57 时 131072 启动失败过）")
    LLM_GPU_UTIL = 0.90
_order = ["llm", "embed", "rerank", "asr", "tts"]
print("将启动的服务:", ", ".join(s for s in _order if s in WANTED), f"| LLM_GPU_UTIL={LLM_GPU_UTIL}")

# ---------------- 工具函数 ----------------
PROCS, SERVICES, STATUS, MEM_LOG = {}, {}, {}, []   # 进程 / 已就绪服务(给网关) / 每个服务的状态说明 / 显存记录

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
    return u / 1024, t / 1024   # GiB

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
    f = open(log, "w")
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=e, start_new_session=True)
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
    """等服务 /health 返回 200。返回 (ok, 原因)。"""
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

def classify_failure(log):
    t = tail(log, 80)
    if KV_RE.search(t):
        return "kv_dtype"
    if OOM_RE.search(t):
        return "oom"
    return "other"

def vllm_env():
    return {"VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1", "VLLM_ENGINE_READY_TIMEOUT_S": "1800",
            "CUDA_VISIBLE_DEVICES": "0", "PATH": f"{VENV_VLLM}/bin:" + os.environ.get("PATH", "")}

def start_vllm(name, model_dir, served, port, util, args, timeout):
    """按显存比例启动一个 vLLM 服务；先检查剩余显存够不够。返回 (ok, 原因)。"""
    used, total = gpu_mem()
    need = util * total
    if total - used < need + 0.3:
        return False, f"剩余显存 {total - used:.1f} GiB < 该服务需要的 {need:.1f} GiB"
    cmd = [VLLM_BIN, "serve", model_dir, "--host", "127.0.0.1", "--port", str(port),
           "--served-model-name", served, "--gpu-memory-utilization", str(util)] + list(args)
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
## ② 硬件、主机内存、磁盘校验 + 显存预算
- 必须是 ≥ 78GiB 显存的卡（H100 80GB；G4 96GB 也可以，余量更大）。`ALLOW_H100=True` 已默认打开。
- 主机内存：Qwen4 的 N-gram 表（FP8 版 20.5GB）放在**主机内存**，再加 5 个服务进程，至少 40GB，建议 ≥ 64GB（勾选「高 RAM」）。
- 磁盘：权重约 91GB + 4 个虚拟环境约 30GB。
""")
code(r'''
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                   capture_output=True, text=True)
if q.returncode != 0 or not q.stdout.strip():
    raise RuntimeError("找不到 GPU。请在 Colab 菜单：代码执行程序 → 更改运行时类型 → 选择 H100 后重新运行。")
gpu_name, mem_mib, driver = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]
TOTAL_GIB = int(mem_mib) / 1024
m = re.search(r"CUDA Version:\s*([\d.]+)", subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
cuda_drv = m.group(1) if m else "?"
print(f"GPU: {gpu_name} | 显存 {TOTAL_GIB:.1f} GiB | 驱动 {driver} | 驱动支持 CUDA {cuda_drv}")
try:
    if float(cuda_drv) < 13.0:
        print("⚠️ 驱动 CUDA < 13.0：vLLM nightly 默认是 CUDA 13 构建，可能无法运行。若安装/启动报 CUDA 错误，请换运行时或在 VLLM_WHEEL_URL 固定旧轮子。")
except ValueError:
    pass
if "H100" in gpu_name:
    print("ℹ️ 检测到 H100：允许使用（社区反馈约 18 计算单元/小时，空闲也在扣，用完请运行最底部清理 Cell）。")
    if not ALLOW_H100:
        raise RuntimeError("ALLOW_H100=False，已按设置拒绝 H100。")
elif "A100" in gpu_name:
    print("⚠️ A100 没有 FP8/FP4 硬件：FP8 权重走仅权重量化路径、NVFP4 KV 不可用（会自动改 FP8 KV），性能与可用性未验证。")
if TOTAL_GIB < 78:
    raise RuntimeError(f"显存 {TOTAL_GIB:.0f}GiB 太小，这套全家桶至少需要 80GB 的卡（H100 / A100-80G / G4）。")

used0, _ = gpu_mem()
if used0 > 2:
    print(f"⚠️ GPU 上已有 {used0:.1f} GiB 被占用（可能是上次没清理的进程）。建议先运行最底部清理 Cell，或重启运行时。")

plan = [("大模型 Qwen4-35B-A3B-FP8", LLM_GPU_UTIL * TOTAL_GIB, "核心")]
if "embed" in WANTED:
    plan.append(("向量 Qwen3-Embedding-4B", EMBED_GPU_UTIL * TOTAL_GIB, "核心"))
if "rerank" in WANTED:
    plan.append(("重排 Qwen3-Reranker-4B", RERANK_GPU_UTIL * TOTAL_GIB, "核心"))
if "asr" in WANTED:
    plan.append(("语音识别 Qwen3-ASR-1.7B", ASR_GPU_UTIL * TOTAL_GIB, "可选"))
if "tts" in WANTED:
    plan.append(("配音 CosyVoice3（PyTorch，实际占用）", 4.5, "可选"))
print("\n显存预算（GiB）：")
for n, g, kind in plan:
    print(f"  {n:<36} {g:5.1f}  [{kind}]")
tot = sum(g for _, g, _ in plan)
print(f"  {'合计':<36} {tot:5.1f} / {TOTAL_GIB:.1f}，余量 {TOTAL_GIB - tot:.1f}")
if TOTAL_GIB - tot < 1.0:
    print("⚠️ 预算余量 < 1GiB：配音可能因显存不足被自动跳过。")

meminfo = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
ram_gb = meminfo["MemTotal"] * 1024 / 1e9
avail_gb = meminfo["MemAvailable"] * 1024 / 1e9
print(f"\n主机内存: 总 {ram_gb:.0f} GB，可用 {avail_gb:.0f} GB（N-gram 表 20.5GB + 各进程 ≈ 35–40GB）")
if ram_gb < 40:
    raise RuntimeError("主机内存 < 40GB：Qwen4 的 N-gram 表放不下。请在『更改运行时类型』里勾选『高 RAM』。")
if ram_gb < 64:
    print("⚠️ 主机内存 < 64GB，比较紧：如果后面配音/语音识别进程被系统杀掉，可把 ENABLE_TTS 设为 False。")

def hf_size_gb(repo):
    try:
        req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}?blobs=true")
        if HF_TOKEN:
            req.add_header("Authorization", f"Bearer {HF_TOKEN}")
        d = json.load(urllib.request.urlopen(req, timeout=30))
        return sum((s.get("size") or 0) for s in d["siblings"]) / 1e9
    except Exception as e:
        print("  (无法从 HF API 获取大小:", repo, e, ")")
        return None
_repos = [LLM_ID]
if "embed" in WANTED: _repos.append(EMBED_ID)
if "rerank" in WANTED: _repos.append(RERANK_ID)
if "asr" in WANTED: _repos.append(ASR_ID)
if "tts" in WANTED: _repos.append(TTS_ID)
sizes = {r: hf_size_gb(r) for r in _repos}
print("仓库大小(GB):", {k: (round(v, 1) if v else None) for k, v in sizes.items()})
need_disk = sum(v or 10 for v in sizes.values()) + (20 if WANTED <= {"llm"} else 35)
free_gb = shutil.disk_usage("/content").free / 1e9
print(f"/content 剩余 {free_gb:.0f} GB，需要约 {need_disk:.0f} GB")
if free_gb < need_disk:
    raise RuntimeError(f"本地磁盘不足：剩余 {free_gb:.0f}GB < 需要 {need_disk:.0f}GB。可把 ENABLE_TTS / ENABLE_ASR 设为 False 再试。")
save_state(gpu=gpu_name, total_gib=round(TOTAL_GIB, 1), ram_gb=round(ram_gb))
print("硬件校验通过 ✅")
''')

md(r"""
## ③ 安装 vLLM nightly（含音频依赖）、网关环境、cloudflared
- vLLM 装在独立 venv（不污染 Colab 自带环境）。Qwen4 的 `qwen4` tool/reasoning parser 只在 nightly 里；同一个 venv 也用来跑向量、重排和 Qwen3-ASR。
- 网关是一个很小的 FastAPI 程序，单独一个 venv。耗时约 5–10 分钟。
""")
code(r'''
run([sys.executable, "-m", "pip", "install", "-q", "-U", "uv", "requests"])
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
if wheel:
    print("vLLM 轮子:", wheel)
    spec, extra = [wheel], []
else:
    spec, extra = ["vllm"], ["--extra-index-url", "https://wheels.vllm.ai/nightly", "--prerelease", "allow"]
AUDIO_DEPS = ["av", "scipy", "soundfile", "soxr", "librosa", "mistral_common[audio]"] if (ENABLE_ASR or ENABLE_TTS) else []   # = vllm[audio]
run([sys.executable, "-m", "uv", "pip", "install", "--python", VLLM_PY, "-U", *spec, *AUDIO_DEPS,
     "hf_transfer", "huggingface_hub", "--torch-backend=auto", *extra])
run([VLLM_PY, "-c", "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.version.cuda)"])
chk = subprocess.run([VLLM_PY, "-c", "import importlib.util as u, json; print(json.dumps({m: bool(u.find_spec(m)) for m in ["
                      "'vllm.tool_parsers.qwen4_engine_tool_parser','vllm.reasoning.qwen4_engine_reasoning_parser',"
                      "'vllm.model_executor.models.qwen3_asr']}))"], capture_output=True, text=True)
print("模块检查:", chk.stdout.strip(), chk.stderr[-500:])
mods = json.loads(chk.stdout.strip().splitlines()[-1])
if not (mods["vllm.tool_parsers.qwen4_engine_tool_parser"] and mods["vllm.reasoning.qwen4_engine_reasoning_parser"]):
    raise RuntimeError("安装的 vLLM 不含 Qwen4 的 tool/reasoning parser（版本太旧），请让 VLLM_WHEEL_URL 留空重跑本 Cell。")
if ENABLE_ASR and not mods["vllm.model_executor.models.qwen3_asr"]:
    print("⚠️ 这个 vLLM 不含 Qwen3-ASR，语音识别会直接走 faster-whisper 备用方案。")
print("vLLM 已安装 ✅")

if not os.path.exists(f"{VENV_GW}/bin/python"):
    run([sys.executable, "-m", "uv", "venv", VENV_GW, "--python", "3.12"])
run([sys.executable, "-m", "uv", "pip", "install", "--python", f"{VENV_GW}/bin/python", "-q",
     "fastapi>=0.115", "uvicorn>=0.30", "httpx>=0.27", "python-multipart>=0.0.9"])
if shutil.which("cloudflared") is None:
    run("curl -fsSL -o /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared")
run(["cloudflared", "--version"])
if (ENABLE_ASR or ENABLE_TTS) and shutil.which("ffmpeg") is None:
    run("apt-get -qq update && apt-get -qq install -y ffmpeg")
print("网关环境与 cloudflared 已就绪 ✅")
''')

md(r"""
## ④ 安装配音环境（CosyVoice3，可选；失败只会跳过配音）
CosyVoice 官方依赖固定在 PyTorch 2.3.1 / Python 3.10，和 vLLM 冲突，所以单独一个 venv。去掉了只用于训练/TensorRT/网页演示的包（deepspeed、tensorrt、gradio、pyworld 等）；ONNX 用 CPU 版（只在每次合成前给参考音频提取特征，很快）。
""")
code(r'''
TTS_INSTALL_OK = False
if ENABLE_TTS:
    try:
        if not os.path.exists(f"{COSYVOICE_REPO}/.git"):
            run(["git", "clone", "-q", COSYVOICE_GIT, COSYVOICE_REPO])
        run(["git", "-C", COSYVOICE_REPO, "checkout", "-q", COSYVOICE_COMMIT])
        run(["git", "-C", COSYVOICE_REPO, "submodule", "update", "--init", "--recursive", "-q"])
        drop = ("deepspeed", "tensorrt", "gradio", "fastapi-cli", "grpcio", "tensorboard", "gdown", "wget",
                "onnxruntime", "pyworld")
        reqs = []
        for line in open(f"{COSYVOICE_REPO}/requirements.txt"):
            s = line.split("#")[0].strip()
            if not s or "aiinfra.pkgs.visualstudio.com" in s:
                continue
            name = re.split(r"[=<>;\[ ]", s.replace("--extra-index-url", "").strip())[0].lower()
            if not s.startswith("--") and name.startswith(drop):
                continue
            reqs.append(s)
        reqs += ["onnxruntime==1.18.0", "python-multipart==0.0.20",
                 "setuptools<81"]   # 运行时 CosyVoice/openai-whisper 还要 import pkg_resources（uv venv 默认不带 setuptools；>=81 已移除它）
        open(f"{STACK}/tts_requirements.txt", "w").write("\n".join(reqs) + "\n")
        open(f"{STACK}/tts_build_constraints.txt", "w").write("setuptools<70\n")   # openai-whisper 的 setup.py 构建时需要 pkg_resources
        print("配音依赖:", reqs)
        if not os.path.exists(f"{VENV_TTS}/bin/python"):
            run([sys.executable, "-m", "uv", "venv", VENV_TTS, "--python", "3.10"])
        run([sys.executable, "-m", "uv", "pip", "install", "--python", f"{VENV_TTS}/bin/python",
             "-r", f"{STACK}/tts_requirements.txt", "--build-constraint", f"{STACK}/tts_build_constraints.txt",
             "--index-strategy", "unsafe-best-match"])
        run([f"{VENV_TTS}/bin/python", "-c",
             f"import sys; sys.path[:0]=['{COSYVOICE_REPO}','{COSYVOICE_REPO}/third_party/Matcha-TTS']; "
             "import torch, torchaudio, pkg_resources; from cosyvoice.cli.cosyvoice import AutoModel; "
             "print('cosyvoice ok | torch', torch.__version__, '| cuda', torch.cuda.is_available())"])
        TTS_INSTALL_OK = True
        print("配音环境已就绪 ✅")
    except Exception as e:
        STATUS["tts"] = f"跳过：安装失败（{e}）"
        print("⚠️ 配音环境安装失败，后面会跳过配音，其它服务照常部署。原因:", e)
else:
    STATUS["tts"] = "跳过：ENABLE_TTS=False"
''')

md(r"""
## ⑤ 下载权重到 Colab 本地盘（hf_transfer 高速下载，可断点续传，失败重跑本 Cell 即可）
大模型 60GB + 向量/重排各 8GB + 语音识别 4.7GB + 配音约 6.4GB，视网速 10–30 分钟。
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

_core_dl = [(LLM_ID, LLM_DIR)]
if "embed" in WANTED:
    _core_dl.append((EMBED_ID, EMBED_DIR))
if "rerank" in WANTED:
    _core_dl.append((RERANK_ID, RERANK_DIR))
for repo, d in _core_dl:
    download(repo, d)                      # 核心：失败直接报错
ASR_DL_OK = TTS_DL_OK = False
if ENABLE_ASR:
    try:
        download(ASR_ID, ASR_DIR); ASR_DL_OK = True
    except Exception as e:
        print("⚠️ 语音识别权重下载失败（稍后会尝试 faster-whisper）:", e)
if ENABLE_TTS and TTS_INSTALL_OK:
    ign = ["flow.decoder.estimator.fp32.onnx", "speech_tokenizer_v3.batch.onnx", "asset/*"] + ([] if TTS_USE_RL else ["llm.rl.pt"])
    try:
        download(TTS_ID, TTS_DIR, ignore=ign); TTS_DL_OK = True
        if TTS_USE_RL:
            rl_dir = TTS_DIR + "-RL"
            os.makedirs(rl_dir, exist_ok=True)
            for f in os.listdir(TTS_DIR):
                dst = os.path.join(rl_dir, f)
                if not os.path.lexists(dst):
                    os.symlink(os.path.join(TTS_DIR, "llm.rl.pt" if f == "llm.pt" else f), dst)
    except Exception as e:
        STATUS["tts"] = f"跳过：权重下载失败（{e}）"
        print("⚠️ 配音权重下载失败，跳过配音:", e)
run(f"du -sh {MODELS}/* ; df -h /content | tail -1")
''')

md(r"""
## ⑥ 生成 API Key，写入服务脚本
- Key 只写进 Colab 里的 `/content/stack/API_KEY.txt`（权限 600），并只在本 Notebook 的输出里打印；重跑本 Cell 会沿用已有 Key。
- 下面 4 个 `%%writefile` Cell 分别写出：网关、配音服务、faster-whisper 备用服务、重排打分模板。
""")
code(r'''
if os.path.exists(KEY_FILE) and open(KEY_FILE).read().strip().startswith("clk-"):
    API_KEY = open(KEY_FILE).read().strip()
    print("沿用已有 API Key（在", KEY_FILE, "）")
else:
    API_KEY = "clk-" + secrets.token_urlsafe(32)
    _fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # 创建时就是 600，没有先公开再改权限的窗口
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
## ⑦ 启动大模型 Qwen4-35B-A3B-FP8（核心，最先启动）
参数照搬 vLLM 官方 recipe（H100 / FP8 / 工具调用 / 思考 / MTP），另外加了：显存比例 `0.56`、上下文上限、并发上限 16、`--language-model-only`。
失败时自动降级：上下文 131072 → 65536 → 32768；若报 NVFP4 KV 不支持则改 FP8 KV。加载约 8–20 分钟。
""")
code(r'''
def llm_args(max_len, kv):
    a = ["--trust-remote-code", "--enable-prefix-caching", "--max-model-len", str(max_len),
         "--max-num-seqs", str(LLM_MAX_NUM_SEQS), "--max-num-batched-tokens", "8192",
         "--disable-flashinfer-autotune", "--kv-cache-dtype", kv,
         "--enable-auto-tool-choice", "--tool-call-parser", "qwen4", "--reasoning-parser", "qwen4"]
    if kv == "nvfp4":
        a += ["--attention-config.indexer_kv_dtype", "fp8"]
    if TEXT_ONLY:
        a += ["--language-model-only"]
    if USE_MTP:
        a += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 3, "index_share_for_mtp_iteration": True})]
    return a + list(EXTRA_LLM_ARGS)

show_gpu("启动前")
li, kv, attempts = 0, "nvfp4", []
while True:
    max_len = LLM_MAX_LEN_LADDER[li]
    ok, why = start_vllm("llm", LLM_DIR, LLM_NAME, PORTS["llm"], LLM_GPU_UTIL, llm_args(max_len, kv), LLM_TIMEOUT_S)
    attempts.append((max_len, kv, "ok" if ok else why))
    if ok:
        break
    if why.startswith("剩余显存"):
        raise RuntimeError(f"GPU 被其它进程占用：{why}。请先运行最底部清理 Cell 或重启运行时。")
    kind = classify_failure(f"{LOGS}/llm.log")
    print("失败类型判断:", kind)
    if kind == "kv_dtype" and kv == "nvfp4":
        kv = "fp8"; print("→ 改用 FP8 KV 缓存重试"); continue
    if kind == "oom" and li + 1 < len(LLM_MAX_LEN_LADDER):
        li += 1; print(f"→ 显存不够，上下文降到 {LLM_MAX_LEN_LADDER[li]} 重试"); continue
    raise RuntimeError(f"大模型启动失败（尝试记录 {attempts}），见上方日志。常见原因：vLLM nightly 与驱动不匹配、主机内存不足、显存被其它进程占用。")
LLM_MAX_LEN = backend_max_len(PORTS["llm"], LLM_NAME) or max_len
SERVICES["llm"] = {"id": LLM_NAME, "role": "chat", "port": PORTS["llm"], "backend_model": LLM_NAME, "core": True,
                   "aliases": [LLM_FAST_NAME], "aliases_public": [LLM_FAST_NAME],
                   "alias_defaults": {LLM_FAST_NAME: FAST_DEFAULTS}, "root": LLM_ID,
                   "max_model_len": LLM_MAX_LEN, "endpoint": "/v1/chat/completions"}
STATUS["llm"] = f"运行中（max-model-len {LLM_MAX_LEN}，KV {kv}）"
save_state(llm={"max_model_len": LLM_MAX_LEN, "kv": kv, "attempts": attempts})
show_gpu("大模型启动后")
''')

md(r"""
## ⑧ 启动向量 Qwen3-Embedding-4B 与重排 Qwen3-Reranker-4B（核心）
- 向量：`--runner pooling --convert embed`，打开 Matryoshka（可用 `dimensions` 参数截断维度）。
- 重排：按 vLLM 官方文档加载原版 Qwen3-Reranker（`Qwen3ForSequenceClassification` + `classifier_from_token ["no","yes"]` + 官方打分模板），提供 Cohere/Jina 格式的 `/v1/rerank`。
- 两者都用 `--enforce-eager`（不建 CUDA Graph，省显存、启动快）。显存不够时自动改 `--quantization fp8` 重试一次。
""")
code(r'''
POOL_COMMON = ["--runner", "pooling", "--max-model-len", str(POOL_MAX_LEN), "--max-num-batched-tokens", str(POOL_MAX_LEN),
               "--max-num-seqs", "64", "--enforce-eager"]
EMBED_ARGS = POOL_COMMON + ["--convert", "embed", "--hf-overrides", json.dumps({"is_matryoshka": True})]
RERANK_ARGS = POOL_COMMON + ["--hf-overrides", json.dumps({"architectures": ["Qwen3ForSequenceClassification"],
                                                         "classifier_from_token": ["no", "yes"],
                                                         "is_original_qwen3_reranker": True}),
                             "--chat-template", f"{STACK}/qwen3_reranker.jinja"]

def start_core_pool(name, mdir_, served, port, util, args):
    ok, why = start_vllm(name, mdir_, served, port, util, args, SVC_TIMEOUT_S)
    quant = None
    if not ok and (why.startswith("剩余显存") or classify_failure(f"{LOGS}/{name}.log") == "oom"):
        print(f"→ {name} 显存不够，改用 FP8 在线量化重试（权重减半，显存比例降到 60%）")
        ok, why = start_vllm(name, mdir_, served, port, round(util * 0.6, 3), args + ["--quantization", "fp8"], SVC_TIMEOUT_S)
        quant = "fp8"
    if not ok:
        raise RuntimeError(f"{name} 启动失败（{why}），见上方日志。它是核心服务，已停止部署。可把 {name.upper()}_GPU_UTIL 调大一点或把 LLM_GPU_UTIL 调小后重跑 ⑦⑧。")
    return quant

if "embed" in WANTED:
    q = start_core_pool("embed", EMBED_DIR, EMBED_NAME, PORTS["embed"], EMBED_GPU_UTIL, EMBED_ARGS)
    SERVICES["embed"] = {"id": EMBED_NAME, "role": "embed", "port": PORTS["embed"], "backend_model": EMBED_NAME, "core": True,
                         "aliases": ["text-embedding-3-small"], "root": EMBED_ID, "endpoint": "/v1/embeddings"}
    STATUS["embed"] = "运行中" + ("（FP8 量化）" if q else "")
    show_gpu("向量启动后")
else:
    STATUS["embed"] = "跳过：未在 SERVICES_SET 中"

if "rerank" in WANTED:
    q = start_core_pool("rerank", RERANK_DIR, RERANK_NAME, PORTS["rerank"], RERANK_GPU_UTIL, RERANK_ARGS)
    SERVICES["rerank"] = {"id": RERANK_NAME, "role": "rerank", "port": PORTS["rerank"], "backend_model": RERANK_NAME, "core": True,
                          "root": RERANK_ID, "endpoint": "/v1/rerank"}
    STATUS["rerank"] = "运行中" + ("（FP8 量化）" if q else "")
    show_gpu("重排启动后")
else:
    STATUS["rerank"] = "跳过：未在 SERVICES_SET 中"
''')

md(r"""
## ⑨ 启动语音识别（可选）：优先 Qwen3-ASR-1.7B（vLLM 原生，OpenAI `/v1/audio/transcriptions`），失败则 faster-whisper large-v3
""")
code(r'''
def start_faster_whisper():
    print("\n→ 准备 faster-whisper large-v3 备用方案 …")
    if not os.path.exists(f"{VENV_FW}/bin/python"):
        run([sys.executable, "-m", "uv", "venv", VENV_FW, "--python", "3.12"])
    run([sys.executable, "-m", "uv", "pip", "install", "--python", f"{VENV_FW}/bin/python", "-q", "faster-whisper>=1.1",
         "nvidia-cublas-cu12", "nvidia-cudnn-cu12>=9,<10", "fastapi>=0.115", "uvicorn>=0.30", "python-multipart>=0.0.9"])
    download(FW_ID, FW_DIR)
    libs = subprocess.run([f"{VENV_FW}/bin/python", "-c",
                           "import os, nvidia.cublas.lib as a, nvidia.cudnn.lib as b; "
                           "print(os.path.dirname(a.__file__) + ':' + os.path.dirname(b.__file__))"],
                          capture_output=True, text=True).stdout.strip()
    used, total = gpu_mem()
    dev = "cuda" if total - used > 4.5 else "cpu"
    if dev == "cpu":
        print("⚠️ 剩余显存不足 4.5GiB，faster-whisper 改用 CPU（int8，较慢）")
    start_proc("asr", [f"{VENV_FW}/bin/python", f"{STACK}/fw_server.py"],
               env={"FW_MODEL_DIR": FW_DIR, "FW_PORT": str(PORTS["asr"]), "FW_DEVICE": dev,
                    "LD_LIBRARY_PATH": libs + ":" + os.environ.get("LD_LIBRARY_PATH", "")})
    ok, why = wait_ready("asr", PORTS["asr"], SVC_TIMEOUT_S)
    if not ok:
        print(f"❌ faster-whisper 启动失败：{why}\n{tail(f'{LOGS}/asr.log', 40)}")
        stop_proc("asr")
    return ok, dev

if not ENABLE_ASR:
    STATUS["asr"] = "跳过：ENABLE_ASR=False"
else:
    ok = False
    if ASR_DL_OK and mods.get("vllm.model_executor.models.qwen3_asr"):
        ok, why = start_vllm("asr", ASR_DIR, ASR_NAME, PORTS["asr"], ASR_GPU_UTIL,
                             ["--max-model-len", str(ASR_MAX_LEN), "--max-num-seqs", "16", "--enforce-eager"], SVC_TIMEOUT_S)
        if ok:
            SERVICES["asr"] = {"id": ASR_NAME, "role": "asr", "kind": "vllm", "port": PORTS["asr"], "backend_model": ASR_NAME,
                               "aliases": ["whisper-1"], "root": ASR_ID, "endpoint": "/v1/audio/transcriptions"}
            STATUS["asr"] = "运行中（Qwen3-ASR-1.7B）"
        else:
            print(f"⚠️ Qwen3-ASR 启动失败：{why}")
    if not ok and ASR_FALLBACK_FW:
        try:
            ok, dev = start_faster_whisper()
            if ok:
                SERVICES["asr"] = {"id": FW_NAME, "role": "asr", "kind": "custom", "port": PORTS["asr"], "backend_model": FW_NAME,
                                   "aliases": ["whisper-1", ASR_NAME], "root": FW_ID, "endpoint": "/v1/audio/transcriptions"}
                STATUS["asr"] = f"运行中（备用 faster-whisper large-v3，{dev}）"
        except Exception as e:
            print("⚠️ faster-whisper 备用方案也失败:", e)
    if not ok:
        STATUS["asr"] = "跳过：Qwen3-ASR 与 faster-whisper 都没起来（见上方日志）"
        print("⚠️ 语音识别已跳过，其它服务照常。")
show_gpu("语音识别之后")
''')

md(r"""
## ⑩ 启动中文配音 CosyVoice3（可选，最后启动；显存不够或报错就跳过）
OpenAI 兼容：`POST /v1/audio/speech`，参数 `input`、`voice`（`default`，OpenAI 的 alloy/nova 等名字都映射到 default）、`response_format`（wav/mp3/opus/aac/flac/pcm）、`speed`（0.25–4，1.5 = 1.5 倍速）、可选 `instructions`（如「请用欢快的语气说」）。
还可以 `POST /v1/audio/voices` 上传 3–15 秒干净人声 + 对应文字来克隆声音。
""")
code(r'''
if ENABLE_TTS and TTS_INSTALL_OK and TTS_DL_OK:
    used, total = gpu_mem()
    if total - used < TTS_MIN_FREE_GIB:
        STATUS["tts"] = f"跳过：剩余显存 {total - used:.1f} GiB < {TTS_MIN_FREE_GIB} GiB"
        print("⚠️", STATUS["tts"])
    else:
        start_proc("tts", [f"{VENV_TTS}/bin/python", f"{STACK}/tts_server.py"],
                   env={"COSYVOICE_REPO": COSYVOICE_REPO, "TTS_MODEL_DIR": TTS_DIR + ("-RL" if TTS_USE_RL else ""),
                        "TTS_VOICES_DIR": f"{STACK}/voices", "TTS_PORT": str(PORTS["tts"]),
                        "TTS_FP16": "1" if TTS_FP16 else "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        ok, why = wait_ready("tts", PORTS["tts"], SVC_TIMEOUT_S)
        if ok:   # 预热一次，确认真的能合成且不会 OOM
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{PORTS['tts']}/v1/audio/speech",
                                             data=json.dumps({"input": "你好，配音服务预热。", "response_format": "wav"}).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    wav = r.read()
                ok = wav[:4] == b"RIFF"
                why = "ok" if ok else "预热没有返回 wav"
            except Exception as e:
                ok, why = False, f"预热失败: {e} {getattr(e, 'read', lambda: b'')()[:300]!r}"
        if ok:
            SERVICES["tts"] = {"id": TTS_NAME, "role": "tts", "port": PORTS["tts"], "backend_model": TTS_NAME,
                               "aliases": ["tts-1", "tts-1-hd", "gpt-4o-mini-tts"], "root": TTS_ID, "endpoint": "/v1/audio/speech"}
            STATUS["tts"] = "运行中（CosyVoice3）"
        else:
            print(f"⚠️ 配音启动失败，跳过：{why}\n{tail(f'{LOGS}/tts.log', 40)}")
            stop_proc("tts")
            STATUS["tts"] = f"跳过：{why[:200]}"
elif "tts" not in STATUS:
    STATUS["tts"] = "跳过：安装或下载未完成"
show_gpu("全部服务启动后")
print("\n服务状态:")
for k in ("llm", "embed", "rerank", "asr", "tts"):
    print(f"  {k:<7} {STATUS.get(k, '未启动')}")
print("显存记录(GiB):", MEM_LOG)
save_state(status=STATUS, mem_log=MEM_LOG)
''')

md(r"""
## ⑪ 启动网关（统一 Key 校验 + 按路径/模型名路由），再开 Cloudflare 公网隧道
只有网关端口 8000 经隧道暴露；后端端口 8001–8005 只在本机。
""")
code(r'''
gw_cfg = {"api_key_file": KEY_FILE, "transcode_audio": True, "models": list(SERVICES.values())}
json.dump(gw_cfg, open(GW_CONFIG, "w"), ensure_ascii=False, indent=1)
if "gateway" not in PROCS or PROCS["gateway"].poll() is not None:
    start_proc("gateway", [f"{VENV_GW}/bin/python", f"{STACK}/gateway.py"],
               env={"GATEWAY_CONFIG": GW_CONFIG, "GATEWAY_PORT": str(PORTS["gateway"])})
ok, why = wait_ready("gateway", PORTS["gateway"], 120)
if not ok and http_get(f"http://127.0.0.1:{PORTS['gateway']}/health")[0] != 503:
    print(tail(f"{LOGS}/gateway.log", 40)); raise RuntimeError("网关启动失败: " + why)
code_noauth = http_get(f"http://127.0.0.1:{PORTS['gateway']}/v1/models")[0]
code_auth = http_get(f"http://127.0.0.1:{PORTS['gateway']}/v1/models", headers={"Authorization": f"Bearer {API_KEY}"})[0]
print("本机检查：不带 Key →", code_noauth, "| 带 Key →", code_auth)
assert code_noauth == 401 and code_auth == 200, "网关 Key 校验异常，已停止（没有开隧道）"

if "tunnel" in PROCS and PROCS["tunnel"].poll() is None:
    print("隧道已在运行，沿用:", json.load(open(STATE_FILE)).get("public_url"))
    PUBLIC_URL = json.load(open(STATE_FILE))["public_url"]
else:
    start_proc("tunnel", ["cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORTS['gateway']}"])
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
## ⑫ 公网端到端验收（全部经过隧道地址）
1) 401 校验（多条路由，不带 Key / 错 Key）　2) 对话：非流式 + 流式（TTFT、速度）+ 工具调用　3) 向量维度与语义相似度　4) 中文重排排序　5) 配音出音频　6) 语音识别把配音的音频转回文字（回环）
> 如果 401 校验不通过，会立刻关掉隧道并报错。其它项目失败只标 ❌，不影响后面打印交付信息。
""")
code(r'''
import requests
H = {"Authorization": f"Bearer {API_KEY}"}
RESULTS = []
def record(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(("✅" if ok else ("⏭️" if ok is None else "❌")), name, "|", detail)

r = None; t0 = time.time()
while time.time() - t0 < 180:   # 新隧道域名偶尔要几十秒才能解析
    try:
        r = requests.get(f"{BASE_URL}/models", headers=H, timeout=15)
        if r.status_code == 200: break
    except Exception:
        r = None
    time.sleep(5)
assert r is not None and r.status_code == 200, f"公网 /v1/models 不通: {r and r.status_code} {r and r.text[:200]}"
record("公网 /v1/models", True, str([m["id"] for m in r.json()["data"]]))

# 1) 401
bad = []
for meth, path in [("GET", "/v1/models"), ("POST", "/v1/chat/completions"), ("POST", "/v1/embeddings"), ("POST", "/v1/rerank"),
                   ("POST", "/rerank"), ("POST", "/v1/audio/speech"), ("POST", "/v1/audio/transcriptions"), ("GET", "/")]:
    for hdr in ({}, {"Authorization": "Bearer clk-wrong"}):
        rr = requests.request(meth, PUBLIC_URL + path, json={"model": LLM_NAME}, headers=hdr, timeout=20)
        if rr.status_code != 401:
            bad.append((meth, path, rr.status_code))
if bad:
    stop_proc("tunnel", wait_gpu=False)
    raise RuntimeError(f"❌ 有路由没有强制校验 Key：{bad}。已关闭隧道，请检查网关。")
h = requests.get(f"{PUBLIC_URL}/health", timeout=20)
record("401 校验（8 条路由 × 不带/错 Key）", True, f"/health 免 Key → {h.status_code} {h.text[:200]}")

# 2) 对话
try:
    body = {"model": LLM_FAST_NAME, "messages": [{"role": "user", "content": "用一句话介绍你自己。"}], "max_tokens": 128}
    t0 = time.time(); j = requests.post(f"{BASE_URL}/chat/completions", headers=H, json=body, timeout=95).json()
    record("对话（不思考，非流式）", bool(j["choices"][0]["message"]["content"]), f"{time.time()-t0:.2f}s | {j['choices'][0]['message']['content'][:80]}")
except Exception as e:
    record("对话（不思考，非流式）", False, repr(e)[:200])
try:
    body = {"model": LLM_FAST_NAME, "messages": [{"role": "user", "content": "写一首关于吉隆坡夜市的四行短诗。"}],
            "max_tokens": 300, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.time(); ttft = None; usage = None; text = ""
    with requests.post(f"{BASE_URL}/chat/completions", headers=H, json=body, stream=True, timeout=95) as resp:
        assert resp.status_code == 200, resp.text[:300]
        for line in resp.iter_lines():
            if not line or not line.startswith(b"data: "): continue
            if line[6:] == b"[DONE]": break
            ch = json.loads(line[6:])
            usage = ch.get("usage") or usage
            if ch.get("choices"):
                piece = ch["choices"][0].get("delta", {}).get("content")
                if piece:
                    ttft = ttft or time.time() - t0; text += piece
    total = time.time() - t0; n = (usage or {}).get("completion_tokens") or len(text)
    record("对话（流式）", bool(text), f"TTFT {ttft:.2f}s | {n} tokens | ≈{n / max(total - ttft, 1e-6):.0f} tok/s（含公网往返）")
except Exception as e:
    record("对话（流式）", False, repr(e)[:200])
try:
    body = {"model": LLM_NAME, "messages": [{"role": "user", "content": "吉隆坡现在天气怎么样？请调用工具查询。"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "description": "查询城市当前天气",
                       "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
            "tool_choice": "auto", "max_tokens": 1024, "reasoning_effort": "low"}
    msg = requests.post(f"{BASE_URL}/chat/completions", headers=H, json=body, timeout=95).json()["choices"][0]["message"]
    tc = msg.get("tool_calls") or []
    record("工具调用（qwen4 parser，思考 low）", bool(tc) and tc[0]["function"]["name"] == "get_weather",
           str([(t["function"]["name"], t["function"]["arguments"]) for t in tc]) or str(msg.get("content"))[:120])
except Exception as e:
    record("工具调用", False, repr(e)[:200])

# 3) 向量
if "embed" in SERVICES:
    try:
        import numpy as np
        texts = ["吉隆坡的双子塔晚上很漂亮", "Petronas 双子塔夜景非常美", "今天股市大跌，科技股领跌"]
        j = requests.post(f"{BASE_URL}/embeddings", headers=H, json={"model": EMBED_NAME, "input": texts}, timeout=60).json()
        V = np.array([d["embedding"] for d in sorted(j["data"], key=lambda d: d["index"])])
        V = V / np.linalg.norm(V, axis=1, keepdims=True)
        s01, s02 = float(V[0] @ V[1]), float(V[0] @ V[2])
        EMBED_DIM = V.shape[1]
        record("向量维度 + 语义", EMBED_DIM == 2560 and s01 > s02, f"dims={EMBED_DIM} | 相似句 {s01:.3f} > 无关句 {s02:.3f}")
        j = requests.post(f"{BASE_URL}/embeddings", headers=H, json={"model": EMBED_NAME, "input": texts[:1], "dimensions": 1024}, timeout=60).json()
        record("向量 dimensions=1024 截断（可选）", len(j["data"][0]["embedding"]) == 1024 if "data" in j else None, str(j.get("error", ""))[:120])
    except Exception as e:
        record("向量", False, repr(e)[:200])
else:
    record("向量", None, STATUS.get("embed", "未启动"))

# 4) 重排
if "rerank" in SERVICES:
    try:
        docs = ["亚罗街（Jalan Alor）是吉隆坡最有名的夜间美食街，烤鸡翅、沙爹和榴莲摊一直开到深夜。",
                "Python 的列表推导式可以让代码更简洁。",
                "北京故宫每周一闭馆，需要提前在网上预约门票。",
                "茨厂街夜市有很多小吃摊，可以吃到猪肠粉、炒粿条和凉茶。"]
        j = requests.post(f"{BASE_URL}/rerank", headers=H, json={"model": RERANK_NAME, "query": "吉隆坡晚上去哪里吃路边摊美食？",
                          "documents": docs, "return_documents": False}, timeout=60).json()
        order = [(x["index"], round(x["relevance_score"], 3)) for x in j["results"]]
        record("中文重排排序", {order[0][0], order[1][0]} == {0, 3} and order[1][1] > order[2][1], f"(文档序号, 分数) = {order}")
    except Exception as e:
        record("中文重排", False, repr(e)[:200])
else:
    record("中文重排", None, STATUS.get("rerank", "未启动"))

# 5) 配音  6) 语音识别回环
TTS_TEXT = "大家好，欢迎来到吉隆坡。今晚我们去亚罗街吃沙爹和烤鸡翅。"
tts_wav = None
if "tts" in SERVICES:
    try:
        t0 = time.time()
        rr = requests.post(f"{BASE_URL}/audio/speech", headers=H, json={"model": TTS_NAME, "input": TTS_TEXT, "voice": "default",
                           "response_format": "wav", "speed": 1.0}, timeout=95)
        ok = rr.status_code == 200 and rr.content[:4] == b"RIFF"
        if ok:
            tts_wav = rr.content; open(f"{STACK}/tts_test.wav", "wb").write(tts_wav)
        record("配音出音频", ok, f"{time.time()-t0:.1f}s | 时长 {rr.headers.get('X-Audio-Duration')}s | {len(rr.content)//1024} KB" if ok else rr.text[:200])
        if ok:
            from IPython.display import Audio, display
            display(Audio(f"{STACK}/tts_test.wav"))
    except Exception as e:
        record("配音出音频", False, repr(e)[:200])
else:
    record("配音出音频", None, STATUS.get("tts", "未启动"))

if "asr" in SERVICES:
    audio, fname = tts_wav, "tts.wav"
    if audio is None:   # 没有配音时，用 ffmpeg 生成一段测试音（只能测通路，不能测准确率）
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", f"{STACK}/tone.wav"])
        audio = open(f"{STACK}/tone.wav", "rb").read(); fname = "tone.wav"
    try:
        t0 = time.time()
        rr = requests.post(f"{BASE_URL}/audio/transcriptions", headers=H, files={"file": (fname, audio, "audio/wav")},
                           data={"model": SERVICES["asr"]["id"], "language": "zh"}, timeout=95)
        text = rr.json().get("text", "") if rr.status_code == 200 else ""
        norm = lambda s: re.sub(r"[\W_]+", "", s)
        sim = difflib.SequenceMatcher(None, norm(TTS_TEXT), norm(text)).ratio()
        if tts_wav is not None:
            record("语音识别回环（配音→识别）", sim >= 0.6, f"{time.time()-t0:.1f}s | 相似度 {sim:.2f} | 识别: {text}")
        else:
            record("语音识别通路（无配音，只测通路）", rr.status_code == 200, rr.text[:200])
    except Exception as e:
        record("语音识别", False, repr(e)[:200])
else:
    record("语音识别", None, STATUS.get("asr", "未启动"))

print("\n========== 验收汇总 ==========")
for n, ok, d in RESULTS:
    print(("✅" if ok else ("⏭️ 跳过" if ok is None else "❌")), n)
save_state(acceptance=[(n, ok) for n, ok, _ in RESULTS])
''')

md("## ⑬ 交付信息（可直接复制；Key 只在这里打印，请勿贴到聊天里）")
code(r'''
asr_model = SERVICES.get("asr", {}).get("id")
roles = [("大模型（带思考）", LLM_NAME, "/v1/chat/completions"), ("大模型（不思考，快）", LLM_FAST_NAME, "/v1/chat/completions")]
if "embed" in SERVICES: roles.append(("向量", EMBED_NAME, "/v1/embeddings"))
if "rerank" in SERVICES: roles.append(("重排", RERANK_NAME, "/v1/rerank"))
if asr_model: roles.append(("语音识别", asr_model, "/v1/audio/transcriptions"))
if "tts" in SERVICES: roles.append(("中文配音", TTS_NAME, "/v1/audio/speech"))
print("=" * 78)
print("Base URL :", BASE_URL)
print("API Key  :", API_KEY, "   （也保存在 Colab 的", KEY_FILE, "）")
print(f"大模型上下文上限: {LLM_MAX_LEN} tokens")
for n, m_, p in roles:
    print(f"  {n:<14} model={m_:<26} {p}")
for k in ("embed", "rerank", "asr", "tts"):
    if k not in SERVICES: print(f"  （{k} 未上线：{STATUS.get(k)}）")
print("=" * 78)

py = f"""from openai import OpenAI
import requests
BASE_URL = "{BASE_URL}"
API_KEY = "<COLAB_API_KEY>"          # ← 换成上面打印的 Key
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# 1) 对话（快速、不思考）；要思考就用 model="{LLM_NAME}" 并传 reasoning_effort="low"/"high"
r = client.chat.completions.create(model="{LLM_FAST_NAME}", messages=[{{"role": "user", "content": "你好"}}])
print(r.choices[0].message.content)

"""
if "embed" in SERVICES:
    py += f"""
# 2) 向量（默认 2560 维；批量时建议传 dimensions=1024 截断，隧道上传输更快）
e = client.embeddings.create(model="{EMBED_NAME}", input=["吉隆坡美食", "亚罗街夜市"], dimensions=1024)
print(len(e.data[0].embedding))
"""
if "rerank" in SERVICES:
    py += f"""
# 3) 重排（Cohere/Jina 格式）
rr = requests.post(BASE_URL + "/rerank", headers={{"Authorization": "Bearer " + API_KEY}},
                   json={{"model": "{RERANK_NAME}", "query": "吉隆坡哪里好吃", "documents": ["亚罗街夜市", "Python 教程"]}}).json()
print([(x["index"], x["relevance_score"]) for x in rr["results"]])
"""
if "tts" in SERVICES:
    py += f"""
# 4) 中文配音（speed=1.5 即 1.5 倍速；response_format 可选 wav/mp3/opus/aac/flac/pcm）
with client.audio.speech.with_streaming_response.create(model="{TTS_NAME}", voice="default",
        input="欢迎来到吉隆坡", response_format="mp3", speed=1.0) as resp:
    resp.stream_to_file("out.mp3")
"""
if asr_model:
    _asr_file = "out.mp3" if "tts" in SERVICES else "audio.mp3"   # 没有配音时，没有 out.mp3，换成用户自己的音频文件
    _asr_note = "" if "tts" in SERVICES else "；把 audio.mp3 换成你自己的音频文件"
    py += f"""
# 5) 语音识别（wav/mp3/ogg/m4a 都行，网关会自动转码）{_asr_note}
print(client.audio.transcriptions.create(model="{asr_model}", file=open("{_asr_file}", "rb"), language="zh").text)
"""
print("\n# ---- Python（pip install openai requests）----\n" + py)

env_lines = ["# ---- 环境变量块：给任何支持 OpenAI 兼容接口的应用用（把 <COLAB_API_KEY> 换成上面的 Key；trycloudflare 地址每次重启都会变）----",
             "# 注：Cloudflare 临时隧道对单个非流式请求约 100 秒超时，所以客户端超时请设在 100 秒以内，长任务用 stream=true",
             f"OPENAI_BASE_URL={BASE_URL}",
             "OPENAI_API_KEY=<COLAB_API_KEY>",
             f"CHAT_MODEL={LLM_FAST_NAME}          # 不思考、低延迟；要思考用 {LLM_NAME} 并传 reasoning_effort=low/high"]
if "embed" in SERVICES:
    env_lines.append(f"EMBEDDING_MODEL={EMBED_NAME}        # 2560 维；批量请求建议传 dimensions=1024 或更小，隧道上传输更快")
if "rerank" in SERVICES:
    env_lines.append(f"RERANK_MODEL={RERANK_NAME}          # POST {BASE_URL}/rerank（Cohere/Jina 格式）")
if "tts" in SERVICES:
    env_lines.append(f"TTS_MODEL={TTS_NAME}")
if asr_model:
    env_lines.append(f"ASR_MODEL={asr_model}")
else:
    env_lines.append("# ASR_MODEL：语音识别本次未上线")
env_block = "\n".join(env_lines)
print("\n" + env_block)
open(f"{STACK}/env_block.txt", "w").write(env_block + "\n")   # 不含真实 Key
print("""
# ---- 提醒 ----
1) 向量是 2560 维：换了向量模型/维度后，已有的向量库需要重新生成向量；批量请求建议用 dimensions 截断（Matryoshka），否则隧道上传输 2560 维浮点很慢。
2) 换模型后，原来用别的模型打的评测分数不能直接比较，需要用同一个模型重跑对照组。
3) 用完运行最底部『停止与清理』Cell（STOP_NOW=True），会自动 runtime.unassign() 停止扣计算单元。
4) 本 Notebook 的输出里含真实 Key：不要把带输出的副本保存到 GitHub 或公开分享（Colab「文件 → 在 GitHub 中保存副本」会带上输出）。
""")
''')

md(r"""
## ⑭ 保活（Run all 的最后一个自动执行的 Cell，会一直运行）
每 60 秒打印网关健康状态、各进程是否存活和显存占用。可选服务（配音/语音识别）挂了只提示，不会停；网关、隧道或大模型挂了会打印日志并结束保活。
""")
code(r'''
def gpu_line():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    try:
        u, t, util, temp = [x.strip() for x in o.splitlines()[0].split(",")]
        return f"显存 {int(u)/1024:.1f}/{int(t)/1024:.1f} GiB | GPU {util}% | {temp}°C"
    except Exception:
        return "GPU: " + o

print(f"保活开始。Base URL: {BASE_URL}（中断本 Cell 不会停止服务；要停止请运行最底部清理 Cell）")
CRITICAL = ("gateway", "tunnel", "llm") + tuple(k for k in ("embed", "rerank") if k in SERVICES)
warned = set()
try:
    while True:
        code_, body = http_get(f"http://127.0.0.1:{PORTS['gateway']}/health", timeout=10)
        try:
            svc = json.loads(body).get("services", {})
        except Exception:
            svc = {}
        alive = {k: (p.poll() is None) for k, p in PROCS.items()}
        print(f"[{time.strftime('%H:%M:%S')}] health={code_} {svc} | 进程 " +
              " ".join(f"{k}:{'up' if v else 'DOWN'}" for k, v in alive.items()) + f" | {gpu_line()}", flush=True)
        dead = [k for k, v in alive.items() if not v]
        for k in dead:
            if k in CRITICAL:
                print(f"❌ 关键进程 {k} 已退出，日志尾部：\n" + tail(f"{LOGS}/{k}.log", 60))
            elif k not in warned:
                warned.add(k); print(f"⚠️ 可选服务 {k} 已退出（其它服务继续），日志尾部：\n" + tail(f"{LOGS}/{k}.log", 30))
        if any(k in CRITICAL for k in dead):
            print("⚠️ 关键进程已退出，服务已不可用，但运行时仍在计费：看完日志后请运行最底部『停止与清理』Cell（STOP_NOW=True）释放运行时。")
            break
        time.sleep(60)
except KeyboardInterrupt:
    print("保活已手动中断（服务仍在后台运行）。要停止并释放资源，请运行下面的『停止与清理』Cell。")
''')

md(r"""
## ⑮ 停止与清理（单独 Cell，需要手动解锁）
把下面的 `STOP_NOW = False` 改成 `True` 再单独运行：杀掉全部服务和隧道、释放 GPU，并调用 `runtime.unassign()` 断开并删除运行时（停止扣计算单元）。
即使内核重启过，它也会读取 `/content/stack/state.json` 里的进程号，并用 `pkill` 兜底。
""")
code(r'''
STOP_NOW = False        # ← 改成 True 后运行本 Cell
UNASSIGN_RUNTIME = True # 清理完成后断开并删除 Colab 运行时（强烈建议 True）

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
        print("正在断开并释放 Colab 运行时 …")
        from google.colab import runtime
        runtime.unassign()
''')


def _sub(src, old, new, count=1):
    """Replace `old` with `new` in a cell source, failing loudly when `old` is not there (keeps patches honest)."""
    assert src.count(old) >= 1, f"patch anchor not found: {old[:70]!r}"
    return src.replace(old, new) if count == 0 else src.replace(old, new, count)


def _cell(marker):
    hits = [c for c in cells if marker in c.source]
    assert len(hits) == 1, f"expected exactly one cell with {marker!r}, got {len(hits)}"
    return hits[0]


if PROFILE == "a100":
    from a100_profile import apply_a100_profile
    apply_a100_profile(_cell, _sub)

if SERVICES_PROFILE == "llm":
    from llm_only_profile import apply_llm_only_profile
    apply_llm_only_profile(_cell, _sub, PROFILE)

nb_name = f"deploy_llm_{PROFILE}.ipynb" if SERVICES_PROFILE == "llm" else f"deploy_stack_{PROFILE}.ipynb"
# deterministic cell ids so rebuilding never produces noise diffs (CI checks the notebooks are up to date)
for _i, _c in enumerate(cells):
    _c["id"] = hashlib.sha1(f"{nb_name}:{_i}".encode()).hexdigest()[:8]
nb["cells"] = cells
nb["metadata"] = {
    "accelerator": "GPU",
    "colab": {"name": nb_name, "provenance": [], "gpuType": PROFILE.upper(), "machine_shape": "hm"},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.validate(nb)
os.makedirs(NB_DIR, exist_ok=True)
out = os.path.join(NB_DIR, nb_name)
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
