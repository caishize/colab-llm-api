# colab-llm-api

**把 Gemini 订阅附送的 Colab GPU，变成一套你自己的 OpenAI 兼容 API（大模型 + 向量 + 重排 + 语音识别 + 中文配音）。**
*Turn the Colab GPU that comes with a Gemini subscription into your own OpenAI-compatible API (LLM + embeddings + reranker + ASR + TTS).*

[中文](#中文) · [English](#english) · [`docs/`](docs/)

| 打开 Notebook（在 Colab 里运行） | GPU |
|---|---|
| [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caishize/colab-llm-api/blob/main/notebooks/deploy_configurable.ipynb) `deploy_configurable.ipynb` | **推荐：可配置部署**。选预设或自己列模型（大模型/决策模型、向量、重排、语音识别、配音），自动适配分到的 T4 / L4 / A100 40/80GB / H100 / G4，放不下在下载前就停并给出建议。见 [docs/config.zh.md](docs/config.zh.md)。⚠️ 只在假 GPU 上演练过 |
| [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caishize/colab-llm-api/blob/main/notebooks/deploy_comfyui_video.ipynb) `deploy_comfyui_video.ipynb` | **视频生成（ComfyUI）**：Z-Image-Turbo 关键帧 + Wan 2.2 I2V 14B，分镜表 → 约 2 分钟 720p 视频存到 Drive；L4 首选、T4 可用，可多个运行时并行。见 [docs/video.zh.md](docs/video.zh.md)。⚠️ 只在假 GPU / 假 ComfyUI 上演练过 |
| [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caishize/colab-llm-api/blob/main/notebooks/deploy_llm_a100.ipynb) `deploy_llm_a100.ipynb` | （旧版，仍可用）**只部署决策大模型**（A100 **80GB**，整卡给 Qwen4，优先 131072 上下文）。用法见 [docs/llm-a100.zh.md](docs/llm-a100.zh.md)。⚠️ 只在假 GPU 上演练过，**还没在真卡上跑过**（全家桶那次真机实测用的是 0.57 显存比例；LLM-only 的 0.90 / 131072 没验证）|
| [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caishize/colab-llm-api/blob/main/notebooks/deploy_stack_a100.ipynb) `deploy_stack_a100.ipynb` | （旧版，仍可用）全家桶（A100 **80GB**；大模型/向量/重排/语音识别在真卡上跑通过一次，**配音未验证**）。只要大模型时可在 ① 把 `SERVICES_SET` 改成 `"llm"` |
| [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caishize/colab-llm-api/blob/main/notebooks/deploy_stack_h100.ipynb) `deploy_stack_h100.ipynb` | （旧版，仍可用）全家桶（H100 80GB / G4 96GB；只在假 GPU 上跑通，没在真 H100 上测过） |
| [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caishize/colab-llm-api/blob/main/notebooks/deploy_single_qwen4.ipynb) `deploy_single_qwen4.ipynb` | （旧版）旧的 G4 96GB / BF16 单模型方案（未在真卡上测过），**A100 上不能直接跑**；请改用 `deploy_llm_a100` |

> ⚠️ 个人/开发用途。Colab 不是用来永久托管服务的：会话有时长上限、可能被回收，请遵守 [Google Colab 服务条款](https://research.google.com/colaboratory/tos_v3.html)。本项目与 Google、Alibaba/Qwen 无关。

---

## 中文

### 这是什么
Gemini 的部分订阅（例如 Ultra）附带 Colab Pro / Pro+ 和每月的计算单元（Compute Units, CU）。这些额度默认只能拿来手动跑 Notebook。本项目是一套**部署工具包**：在 Colab 的 GPU 上一键起一组开源模型，经一条 Cloudflare 临时隧道、**一把随机生成的 Key** 暴露成标准 OpenAI 接口，让你的脚本和应用可以直接调用。

适合谁：已经有 Colab（Pro/Pro+，或有计算单元）的 Gemini 订阅用户，想把闲置的 GPU 额度用于自己的开发、评测、批处理（例如跑评测、做向量检索、给视频配音）。

> Gemini 订阅里的 **Flow 积分**只能在 Flow 网站里用，**没有官方 API**，所以不在这套 API 里。怎么用见 [docs/flow.md](docs/flow.md)。

### 可配置部署（推荐）
打开 `deploy_configurable.ipynb`，只改 Cell ①：
```python
PRESET = "decision-auto"   # full-stack / decision-llm / decision-auto / voice / rag-mid / rag-small / llm-small / auto
CONFIG = None              # 或自己列服务（覆盖 PRESET）：
# CONFIG = {"services": [
#     {"role": "llm",    "model": "qwen3-8b", "name": "decision"},
#     {"role": "embed",  "model": "qwen3-embedding-0.6b"},
#     {"role": "asr",    "model": "qwen3-asr-1.7b"},                   # T4 上自动换 faster-whisper
#     {"role": "tts",    "model": "cosyvoice3-0.5b", "optional": True},
# ]}
CONFIG_SOURCE = ""         # 也可以给 JSON/YAML 文件路径或 URL
```
然后 *全部运行*。Cell ② 识别 GPU（T4 16GB / L4 24GB / A100 40/80GB / H100 80GB / G4 96GB；不支持 TPU），按卡选量化（A100 上 FP8 走 Marlin、T4 上用 AWQ + `--dtype half`）、上下文和显存比例；
**放不下就在下载前停下**，并列出这张卡能用的预设和能放下这个配置的更大的卡。之后和原来一样：一把 Key、一个网关、一条隧道、验收、⑩ 打印环境变量块（`CHAT_MODEL` / `EMBEDDING_MODEL` 等）。

预设 × GPU 适配表（格子里是大模型、量化和起始上下文；`no` = 规划阶段直接拒绝；**都只是离线估算，没在真卡上验证**）：

| preset | T4 | L4 | A100-40GB | A100-80GB | H100 | G4 |
|---|---|---|---|---|---|---|
| full-stack | no | no | no | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k |
| decision-llm | no | no | no | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k |
| decision-auto | qwen3-8b awq 32k | qwen3-8b fp8 32k | qwen3-30b-a3b-instruct-2507 fp8 32k | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k |
| voice | ok (ASR: faster-whisper-large-v3) | ok | ok | ok | ok | ok |
| rag-mid | no | no | qwen3-30b-a3b gptq-moe 32k | qwen3-30b-a3b-instruct-2507 fp8 64k | qwen3-30b-a3b-instruct-2507 fp8 64k | qwen3-30b-a3b-instruct-2507 fp8 64k |
| rag-small | qwen3-4b awq 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k |
| llm-small | qwen3-8b awq 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k |
| auto | qwen3-4b awq 32k | qwen3-8b fp8 32k | qwen3-30b-a3b gptq-moe 32k | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k |

字段说明、模型目录、规划规则和需要真卡验证的地方见 [docs/config.zh.md](docs/config.zh.md)（[English](docs/config.md)）。下面的「快速开始」说的是旧版专用 Notebook，仍然可用。

### 视频生成（ComfyUI，小卡可跑）
打开 `deploy_comfyui_video.ipynb`，*更改运行时类型* 选 **L4**（没有就选 T4，并打开**高 RAM**），只改 Cell ① 后 *全部运行*：
```python
MODE = "all"                 # all / render / stitch（stitch 在 CPU 运行时也能跑）
STAGE = "preview"            # preview = 每个主题 4 镜约 19 秒；full = 26 镜约 2 分钟
THEMES = ["jiangnan_watertown", "modern_city", "teahouse_bookstore", "mountain_lake"]
RUN_ID = ""                  # 留空 = f"{STAGE}-v1"；并行时所有标签页要一样
SHARD_INDEX, SHARD_COUNT = 0, 1   # 开 N 个标签页并行：SHARD_COUNT=N，SHARD_INDEX=0..N-1
```
流程：安装 ComfyUI → 按 GPU 下载模型（约 57 GB）→ 每个镜头先用 Z-Image-Turbo 出写实关键帧，再用 Wan 2.2 I2V 生成 5 秒片段 → ffmpeg 交叉淡化拼接 → 存到 `MyDrive/colab-llm-api/video/<RUN_ID>/<主题>/<stage>_final.mp4`。
最后打印 `✅ 全部完成 / ALL DONE` 就是完成了。内置 4 个中国风主题（上海的一天、江南水乡汉服风、书店与茶馆、西湖与桂林），女主角是同一位自然淡妆的东方女生。
估算（社区数据，未实测）：L4 约 4 分钟一段；4 个主题的预览（16 段）1/2/3/4 张 L4 约 84/52/44/36 分钟；一个主题的完整版（26 段）约 124/72/56/48 分钟。
ComfyUI 默认只监听本机；`EXPOSE_UI=True` 才会通过带 Key 的代理开放界面。详见 [docs/video.zh.md](docs/video.zh.md)（[English](docs/video.md)）。

### 快速开始（旧版专用 Notebook）
**只要一个决策大模型**（推荐接入自己的应用）：点上面的 `deploy_llm_a100.ipynb`，约 30–60 分钟，下载约 60GB。步骤相同，⑬ 会打印 Base URL、Key 和环境变量块。说明见 [docs/llm-a100.zh.md](docs/llm-a100.zh.md)。

**全家桶**（大模型 + 向量 + 重排 + 语音，约 45–80 分钟，大部分是下载和加载）：
1. 点上面的 **Open in Colab**（`deploy_stack_a100.ipynb`）。
2. 菜单 *代码执行程序 → 更改运行时类型*：硬件选 **A100**（要 80GB 那种）、打开**高 RAM**。
3. *代码执行程序 → 全部运行*。每个 Cell 的说明都写在 Notebook 里；失败的可选服务会被跳过。
4. 跑完后看 ⑬ 的输出：**Base URL**（`https://xxxx.trycloudflare.com/v1`）和 **API Key**（`clk-…`，每次运行随机生成，只出现在你自己的 Notebook 输出和 Colab 的 `/content/stack/API_KEY.txt` 里）。
5. 本地调用：
   ```bash
   export OPENAI_BASE_URL="https://xxxx.trycloudflare.com/v1"
   export OPENAI_API_KEY="<Notebook 输出里的 Key>"          # 不要写进代码、不要提交到 git
   curl $OPENAI_BASE_URL/chat/completions -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" \
     -d '{"model":"qwen4-35b-a3b-fast","messages":[{"role":"user","content":"你好"}]}'
   ```
   ```python
   from openai import OpenAI
   import os
   client = OpenAI(base_url=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"])
   print(client.chat.completions.create(model="qwen4-35b-a3b-fast", messages=[{"role": "user", "content": "你好"}]).choices[0].message.content)
   print(len(client.embeddings.create(model="qwen3-embedding-4b", input=["你好"], dimensions=1024).data[0].embedding))
   ```
6. **用完一定要停**：把最底部「停止与清理」Cell 的 `STOP_NOW` 改成 `True` 单独运行（会 `runtime.unassign()`）。直接关浏览器标签页不会停止计费。

> **超时**：Cloudflare 临时隧道对单个非流式请求约 100 秒就会断开（524）。客户端超时请设在 100 秒以内，长生成用 `stream=true`；向量批量请求加 `dimensions`。地址每次重启都会变，也没有 SLA。

### 服务清单（一个网关、一把 Key）
| 角色 | 对外 model 名 | 权重（Hugging Face） | 路由 |
|---|---|---|---|
| 大模型 | `qwen4-35b-a3b`（思考）/ `qwen4-35b-a3b-fast`（不思考） | `Qwen/Qwen4-35B-A3B-FP8` | `/v1/chat/completions` |
| 向量 | `qwen3-embedding-4b`（2560 维，可 `dimensions` 截断） | `Qwen/Qwen3-Embedding-4B` | `/v1/embeddings` |
| 重排 | `qwen3-reranker-4b` | `Qwen/Qwen3-Reranker-4B` | `/v1/rerank` `/rerank` `/v2/rerank` `/v1/score` |
| 语音识别（可选） | `qwen3-asr-1.7b`（备用 faster-whisper large-v3） | `Qwen/Qwen3-ASR-1.7B` | `/v1/audio/transcriptions` |
| 中文配音（可选） | `cosyvoice3-0.5b` | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | `/v1/audio/speech` |

网关也接受 OpenAI 的旧名字（`whisper-1`、`tts-1`、`text-embedding-3-small`）。详见 [docs/models.md](docs/models.md)。

### 架构
```
你的应用 ──HTTPS──▶ Cloudflare 临时隧道(trycloudflare) ──▶ 网关 gateway.py（校验 Key，按路径/模型路由，流式透传）
                                                              ├─▶ vLLM: LLM         :8001
                                                              ├─▶ vLLM: Embedding   :8002
                                                              ├─▶ vLLM: Reranker    :8003
                                                              ├─▶ vLLM / faster-whisper: ASR :8004
                                                              └─▶ FastAPI: CosyVoice3 TTS    :8005
全部在一张 GPU 上，各服务只监听 127.0.0.1；不带 Key 的请求（除 /health）一律 401。
```
Notebook 是自包含的：`stack/` 里的源码在构建时被内嵌进 Notebook，Colab 里不需要克隆本仓库。每个服务一个独立 venv（vLLM nightly / 网关 / CosyVoice py3.10 / faster-whisper），互不污染。

### 选哪张 GPU、花多少计算单元
Google 没有公布官方费率，下面是社区报告的**大致**数字（会变，请以 Colab 里的资源面板为准）：

| GPU | 约每小时消耗 CU | 能跑什么 |
|---|---|---|
| H100 80GB | ~18 | 全套（最快，有 FP8 硬件） |
| G4 96GB | ~10 | 全套（余量最大） |
| A100 80GB | ~7–9 | 全套（已实测；无 FP8 硬件，走 Marlin 仅权重 FP8，速度低于 H100） |
| A100 40GB | ~5–7 | Qwen4 全套**装不下**（旧版 Notebook 会直接停下）；`deploy_configurable` 会改用 Qwen3-30B-A3B（FP8 或 GPTQ-Int4） |
| L4 / T4 | 更低（约 1.5–2） | 装不下 Qwen4；`deploy_configurable` 用 Qwen3-8B（L4 FP8 / T4 AWQ）、0.6B 向量/重排、语音（见上方适配表，未真机验证） |

更多见 [docs/gpu-and-cost.md](docs/gpu-and-cost.md)。**H100/G4/A100 都可能分配失败**（`CreateAssignment … Precondition check failed`，界面里常只显示「无法连接到 GPU」，运行时对话框还会提示 *“Not seeing the GPUs you'd expect? Check your recurrence date”*）：这**不一定是 CU 用完**；一次真实遭遇里 CU 余额充足，G4/H100/A100 连续多轮都分不到。可能与按计费周期（recurrence date）的高端 GPU 额度或库存有关，**这只是推测、没有官方说明**。做法：先在 Colab 里看余额和警告横幅，换时段重试，或回退到 A100 80GB；不要为了拿卡反复创建/删除运行时。

### 一次真实运行（A100-SXM4-80GB，仅作参考，单次测量）
- 分到 80GB 版 A100 前连了 4 次；大模型最终以 **65536 上下文 + FP8 KV 缓存**启动（131072 启动失败，Notebook 自动降级）。
- 显存约 70.6 / 80 GiB（当时配音服务还没起来）。
- 验收全部通过：不带 Key 全部 401；普通对话约 0.5 s；流式首字约 0.24 s、单流约 141 tokens/s；工具调用、向量、重排、中文识别都正常。

### 安全须知
- **临时隧道的地址是公网的**，任何人拿到地址都能打到网关；唯一的保护是那把 Key。Key 在新运行时里随机生成；怀疑泄漏就立刻停止运行时（服务随之下线），或在 Colab 里删掉 `/content/stack/API_KEY.txt` 后重跑 ⑥ 换新 Key（网关会按文件修改时间自动重新读取）。
- 不要把 Key 贴进聊天、Issue、截图，不要提交到 git（`.gitignore` 已忽略 `API_KEY.txt`、`.env`、`*.key`）。
- **带输出的 Notebook 副本里有你的 Key**：不要用「在 GitHub 中保存副本」或公开分享带输出的 Notebook。本仓库的 Notebook 全部无输出（`ci/` 里的可选工作流会检查）。
- 用完立即停止运行时，既省计算单元，也消除暴露面。
- 更多见 [docs/security.md](docs/security.md)。

### 已知问题
见 [docs/known-issues.md](docs/known-issues.md)。要点：重排分数在近似重复的候选之间会挤在一起；向量批量请求在隧道上慢（用 `dimensions`）；大 GPU 分配常失败；A100 路径只来自源码阅读 + 一次真机运行；Cloudflare 临时隧道对非流式请求约 100 秒超时（客户端超时设 ≤100 秒，长输出用 `stream=true`）；向量客户端超时太短（如 3 秒）时，应用可能悄悄退回本地哈希向量；vLLM 的 JSON-schema 约束解码（XGrammar）在这套配置上返回 400，用 `response_format={"type":"json_object"}`。

### 仓库结构
```
notebooks/   生成好的 Notebook（无输出）：deploy_configurable（推荐）/ deploy_comfyui_video（视频）/ deploy_llm_a100 / deploy_stack_a100 / deploy_stack_h100 / deploy_single_qwen4（旧版）
tools/       构建脚本：build_configurable_notebook.py、build_video_notebook.py、build_stack_notebook.py [--gpu a100] [--services llm]、a100_profile.py、llm_only_profile.py、build_single_model_notebook.py、rerank_selftest.py
stack/       被内嵌进 Notebook 的源码：planner.py（模型目录 + 预设 + 规划器）、video_pipeline.py + video_shotlists/（视频流水线和分镜表）、comfy_proxy.py（ComfyUI 的 Key 代理）、gateway.py、tts_server.py、fw_server.py、qwen3_reranker.jinja
stack/tests/ 离线测试（不需要 GPU；都是可直接 `python xxx.py` 运行的脚本，不依赖 pytest）：规划器、网关、TTS 服务、重排模板、视频流水线（分镜表/分片/续跑/拼接/代理）、Notebook 静态检查、假 GPU（及假 ComfyUI）全流程演练
ci/          GitHub Actions 工作流（离线测试）：复制到 `.github/workflows/ci.yml` 即可启用（见下）
docs/        使用指南、视频生成、模型与显存、GPU 与成本、Flow、安全、已知问题、评测经验
```
**启用 CI**：把 `ci/offline-tests.workflow.yml` 复制为 `.github/workflows/ci.yml` 提交即可（它会重新生成 Notebook 并要求无差异、检查无输出、跑全部离线测试和假 GPU 演练、再扫一遍有没有提交 Key）。推送 workflow 文件需要带 `workflow` 权限的 token，所以工作流默认放在 `ci/`。

改动请改 `tools/` 和 `stack/` 里的源文件再重新生成：
```bash
pip install -r requirements-dev.txt          # 还需要 ffmpeg
python tools/build_stack_notebook.py && python tools/build_stack_notebook.py --gpu a100
python tools/build_stack_notebook.py --gpu a100 --services llm && python tools/build_single_model_notebook.py
python tools/build_configurable_notebook.py && python tools/build_video_notebook.py
cd stack/tests && python test_planner.py && python test_gateway.py && python test_tts_server.py && python test_reranker_template.py
NB_NAME=deploy_llm_a100.ipynb python check_notebook.py && python dryrun_notebook.py a100-llm
NB_NAME=deploy_configurable.ipynb python check_notebook.py && python dryrun_configurable.py
python test_video_pipeline.py && NB_NAME=deploy_comfyui_video.ipynb python check_notebook.py && python dryrun_video.py
```
Notebook 的 Cell id 是确定性的（由 Notebook 名和序号生成），所以重新生成后 `git diff notebooks` 为空才说明和源码一致。

---

## English

### What it is
Some Gemini subscriptions (e.g. Ultra) bundle Colab Pro/Pro+ and monthly Compute Units. This repo is a **deployment kit** that turns that GPU time into your own OpenAI-compatible endpoint: one notebook starts vLLM-served open models (LLM, embeddings, reranker, ASR) plus a Chinese TTS server on a single GPU, behind a tiny FastAPI gateway that checks **one randomly generated API key**, exposed through **one Cloudflare quick tunnel**.

For: Gemini subscribers who already have Colab access and want to use idle GPU quota for personal development, evaluation and batch jobs. **Not** for permanent hosting or sharing with others — follow the [Colab Terms of Service](https://research.google.com/colaboratory/tos_v3.html).

Note: the **Flow points** that come with Gemini plans only work on the Flow website and have no official API; see [docs/flow.md](docs/flow.md).

### Configurable deployment (recommended)
Open `deploy_configurable.ipynb` and edit only cell ①: pick a `PRESET` (`full-stack`, `decision-llm`, `decision-auto`, `voice`, `rag-mid`, `rag-small`, `llm-small`, `auto`) or write your own `CONFIG = {"services": [{"role": "llm", "model": "qwen3-8b"}, {"role": "embed", "model": "qwen3-embedding-0.6b"}, ...]}` (or point `CONFIG_SOURCE` at a JSON/YAML file or URL), then *Run all*.
Cell ② detects the GPU (T4 16GB, L4 24GB, A100 40/80GB, H100 80GB, G4 96GB; no TPUs), picks quantization (Marlin FP8 on A100, AWQ + `--dtype half` on T4, ...), context and memory shares, and **stops before any download** if the config can't fit, listing the presets that do fit and the bigger GPUs that would. The rest is unchanged: one key, one gateway, one tunnel, acceptance tests, and an env block (`CHAT_MODEL`, `EMBEDDING_MODEL`, ...) in cell ⑩.

Preset × GPU fit (LLM, quantization, starting context; `no` = rejected by the planner; **offline estimates, not verified on real GPUs**):

| preset | T4 | L4 | A100-40GB | A100-80GB | H100 | G4 |
|---|---|---|---|---|---|---|
| full-stack | no | no | no | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k |
| decision-llm | no | no | no | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k |
| decision-auto | qwen3-8b awq 32k | qwen3-8b fp8 32k | qwen3-30b-a3b-instruct-2507 fp8 32k | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k |
| voice | ok (ASR: faster-whisper-large-v3) | ok | ok | ok | ok | ok |
| rag-mid | no | no | qwen3-30b-a3b gptq-moe 32k | qwen3-30b-a3b-instruct-2507 fp8 64k | qwen3-30b-a3b-instruct-2507 fp8 64k | qwen3-30b-a3b-instruct-2507 fp8 64k |
| rag-small | qwen3-4b awq 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k |
| llm-small | qwen3-8b awq 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k | qwen3-8b fp8 32k |
| auto | qwen3-4b awq 32k | qwen3-8b fp8 32k | qwen3-30b-a3b gptq-moe 32k | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k | qwen4-35b-a3b fp8 128k |

Fields, catalog, planner rules and what still needs real-GPU checks: [docs/config.md](docs/config.md). The older single-purpose notebooks below still work (legacy).

### Video generation (ComfyUI, small GPUs)
Open `deploy_comfyui_video.ipynb`, pick an **L4** runtime (T4 as a fallback, with **High-RAM**), edit cell ① (`MODE`, `STAGE` = `preview`/`full`, `THEMES`, `RUN_ID`, `SHARD_INDEX`/`SHARD_COUNT`) and *Run all*.
It installs ComfyUI, downloads models for the detected GPU (~57 GB), renders a photoreal Z-Image-Turbo keyframe and then a 5 s Wan 2.2 I2V 14B clip for every shot, crossfades the clips with ffmpeg, and saves `MyDrive/colab-llm-api/video/<RUN_ID>/<theme>/<stage>_final.mp4`. It is done when it prints `✅ 全部完成 / ALL DONE`.
Four built-in Chinese-style themes share one natural-looking East-Asian lead. Several Colab tabs can render shards of the same run in parallel, and `MODE="stitch"` works on a CPU runtime.
Estimates (community data, not measured): about 4 min per clip on an L4. The 16-clip preview takes ~84/52/44/36 min and a 26-clip full theme takes ~124/72/56/48 min on 1/2/3/4 L4s.
ComfyUI listens on localhost only. `EXPOSE_UI=True` adds a key-protected proxy. Details: [docs/video.md](docs/video.md). **Only exercised against a fake GPU and a fake ComfyUI so far.**

### Quick start (legacy single-purpose notebooks)
**LLM only** (recommended if you just need a chat/completions endpoint): open `deploy_llm_a100.ipynb`, *Runtime → Change runtime type* → **A100** 80GB + High-RAM, then *Run all* (≈30–60 min, ~60GB download). Cell ⑬ prints the Base URL, API key and an env block. Details: [docs/llm-a100.zh.md](docs/llm-a100.zh.md). Status: only exercised against a fake GPU so far, **not yet on real hardware** (the one real A100 run was the full stack at a 0.57 memory share).

**Full stack**:
1. Click **Open in Colab** above (`deploy_stack_a100.ipynb`).
2. *Runtime → Change runtime type*: **A100** (the 80GB variant), High-RAM on.
3. *Runtime → Run all* (≈45–80 min, mostly downloads and model loading). Optional services that fail are skipped.
4. Read the output of cell ⑬: **Base URL** and **API Key** (`clk-…`, generated at runtime, shown only in *your* notebook output and in `/content/stack/API_KEY.txt` on the Colab VM).
5. Use any OpenAI SDK / curl with that base URL and key (examples above). Model names: `qwen4-35b-a3b` (thinking), `qwen4-35b-a3b-fast` (no thinking), `qwen3-embedding-4b`, `qwen3-reranker-4b`, `qwen3-asr-1.7b`, `cosyvoice3-0.5b`; the gateway also accepts `whisper-1`, `tts-1`, `text-embedding-3-small`.
6. **Stop when done**: set `STOP_NOW = True` in the last cell and run it (calls `runtime.unassign()`). Closing the tab does not stop billing.

To run only the LLM from the full-stack notebook, set `SERVICES_SET = "llm"` in cell ① (the memory share is raised to 0.90 and 131072 context is tried first).

**Timeouts:** Cloudflare quick tunnels cut a non-streaming request after ~100 s (HTTP 524). Keep client timeouts under 100 s and use `stream=true` for long generations; pass `dimensions=` on large embedding batches. A client-side embedding timeout that is too short (e.g. 3 s) can make an app silently fall back to local hash vectors.

### Architecture, models, memory split
vLLM nightly (LLM `Qwen/Qwen4-35B-A3B-FP8`, `Qwen3-Embedding-4B`, `Qwen3-Reranker-4B`, `Qwen3-ASR-1.7B`) + CosyVoice3 TTS in its own Python 3.10 venv + FastAPI gateway + cloudflared quick tunnel. GPU memory split on an 80GB card: full stack LLM ≈ 0.56–0.57, embedding 0.13, reranker 0.13, ASR 0.08, TTS ≈ 4.5 GiB (≈ 77 GiB total); LLM-only uses 0.90. See [docs/models.md](docs/models.md) and [docs/llm-a100.zh.md](docs/llm-a100.zh.md).

### GPU choice and cost (approximate, community-reported)
H100 ≈ 18 CU/h, G4 ≈ 10 CU/h, A100 ≈ 7–9 CU/h, L4/T4 ≈ 1.5–2 CU/h. A100-40GB is too small for the Qwen4 stack (the legacy notebooks stop with an explanation; `deploy_configurable` plans a smaller model there). Big-GPU allocation (H100/G4/A100) can fail with `CreateAssignment … Precondition check failed`, and the runtime dialog may say *“Not seeing the GPUs you'd expect? Check your recurrence date”*. That is **not necessarily out of compute units**: in one real attempt the balance was fine and G4/H100/A100 were all refused for many rounds. A per-billing-cycle quota or stock limit is a guess, not documented by Google. Check your balance/banners, retry at another time, or fall back to A100-80GB; don't churn create/delete cycles. Details: [docs/gpu-and-cost.md](docs/gpu-and-cost.md).

### Security
The quick-tunnel URL is public; the key is the only protection. Never commit keys; notebook copies saved *with outputs* contain your key; stop the runtime when done; to rotate the key delete `/content/stack/API_KEY.txt` and re-run cell ⑥ (the gateway re-reads the file) or start a fresh runtime. See [docs/security.md](docs/security.md).

### Known issues
[docs/known-issues.md](docs/known-issues.md): reranker scores are compressed between near-duplicate candidates (template is byte-identical to vLLM's official one; use `tools/rerank_selftest.py`), embeddings are slow in large batches over the tunnel (use `dimensions=`), CosyVoice needs `setuptools<81` (fixed here, not yet re-verified on a real GPU), big-GPU availability, quick tunnels time out non-streaming requests at ~100 s, vLLM's JSON-schema guided decoding (XGrammar) returned HTTP 400 on this setup (use `response_format={"type":"json_object"}`).

### License
Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party software and model weights downloaded at runtime keep their own licenses.
