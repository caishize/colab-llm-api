# 可配置部署（`deploy_configurable.ipynb`）

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caishize/colab-llm-api/blob/main/notebooks/deploy_configurable.ipynb) · [English](config.md)

你只需要说**部署哪些模型**（选一个预设，或写自己的列表）。Notebook 会识别 Colab 分到的 GPU，按这张卡规划量化、上下文长度和显存比例；
放不下就在**开始下载之前**停下，并告诉你这张卡能放下哪些预设、这个配置能放进哪些更大的卡。其余部分（一把 `clk-` Key、除 `/health` 外所有路由都鉴权、
别名、Cloudflare 临时隧道、验收、保活、清理）和原来的 Notebook 一样。

> 状态：规划器和整个 Notebook **只做过离线测试**（单元测试 + 假 GPU 全流程演练）。显存估算按一次真实 A100-80GB 运行校准，
> 还没有在真实的 T4 / L4 / A100-40GB / H100 / G4 上跑过。运行时的兜底（上下文逐档降、KV 精度逐档换、向量/重排 FP8 重试、可选服务跳过）都保留着，估算不准时还能自救。

## 1. 选择部署内容（Cell ①）

```python
PRESET = "decision-auto"     # 见下面的预设表
CONFIG = None                # 或者一个 dict，会覆盖 PRESET
CONFIG_SOURCE = ""           # 或者 JSON / YAML 配置文件的路径或 URL（格式同 CONFIG，优先级最高）
EXTRA_VLLM_ARGS = {}         # 按服务 key 追加 vllm serve 参数，例如 {"llm": ["--max-num-seqs", "8"]}
ALLOW_H100 = True            # False = 分到 H100 就停（约 18 CU/小时）
```

`CONFIG` 示例（同样的结构也可以写成 JSON / YAML 放到 `CONFIG_SOURCE`）：

```python
CONFIG = {"services": [
    {"role": "llm",    "model": "qwen3-8b", "name": "decision", "context": 32768},
    {"role": "embed",  "model": "qwen3-embedding-0.6b"},
    {"role": "rerank", "model": "qwen3-reranker-0.6b"},
    {"role": "asr",    "model": "qwen3-asr-1.7b"},            # T4 上自动换成 faster-whisper
    {"role": "tts",    "model": "cosyvoice3-0.5b", "optional": True},
]}
```

### 服务字段

| 字段 | 含义 |
|---|---|
| `role` | `llm`（也可写 `chat`、`decision`）、`embed`（`embedding`）、`rerank`（`reranker`）、`asr`（`stt`、`transcribe`）、`tts`（`speech`） |
| `model` | 目录里的 key（见下表）、目录模型某个量化版的 HF 仓库 id，或任意 HF 仓库 id（自定义模型） |
| `name` | 客户端请求时用的 model 名（默认是目录 key / 仓库名），所有服务之间不能重名 |
| `aliases` | 额外的别名；OpenAI 名字（`text-embedding-3-small`、`whisper-1`、`tts-1` 等）会自动加上 |
| `quant` | `auto`（默认：这张卡支持的第一个版本）或 `fp8` / `bf16` / `awq` / `gptq-moe` 等 |
| `context` | 大模型最多尝试的上下文（默认是模型上限），规划器在能放下的档位里取最大的 |
| `min_context` | 放不下这么长就拒绝（或换预设的下一个备选），默认 4096 |
| `memory` | 大模型显存预算：整卡比例（`0.5`）或 GiB（`30`）；默认 = 其它服务剩下的全部，最多 0.92 |
| `kv_cache` | 固定一种 KV 精度（`fp8`、`auto` 等），不走逐档尝试 |
| `optional` | 可选服务放不下或启动失败时会被跳过而不是报错；`asr` / `tts` 默认可选 |
| `vllm_args` | 给这个服务追加的 `vllm serve` 参数 |
| `max_len` | 向量 / 重排 / 语音识别单次请求的最大 token 数（默认 8192） |
| `fast_alias` | `false` = Qwen3/Qwen4 不额外提供 `<name>-fast`（关闭思考）别名 |
| `size_gb`、`kv_bytes_per_token` | 仅自定义模型：磁盘上的权重大小，以及 bf16 下每 token 的 KV 字节数（`2*层数*kv头数*head_dim*2`） |

自定义模型如果不写 `size_gb`，Cell ② 会通过 Hugging Face API 读取文件大小和 `config.json`（如在 Colab 密钥里设了 `HF_TOKEN` 会带上），
估算权重、激活和每 token 的 KV 字节数。Qwen4 系列仓库必须用目录 key `qwen4-35b-a3b`（它需要专门的启动参数）。

## 2. 预设

| 预设 | 内容 |
|---|---|
| `full-stack` | Qwen4 decision LLM + embeddings + reranker + ASR + TTS (the original stack; 80GB+ GPUs) |
| `decision-llm` | Qwen4-35B-A3B only, whole GPU (what deploy_llm_a100 does; 80GB+ GPUs) |
| `decision-auto` | best decision LLM that fits the GPU you got: Qwen4 on 80GB+, Qwen3-30B-A3B on A100-40GB, Qwen3-8B on L4/T4 |
| `voice` | speech only: Qwen3-ASR (faster-whisper on T4) + CosyVoice3 TTS; any Colab GPU |
| `rag-mid` | Qwen3-30B-A3B (FP8 instruct, or GPTQ-Int4 on A100-40GB) + small embeddings/reranker |
| `rag-small` | Qwen3-8B (FP8 on L4, AWQ) + small embeddings/reranker; Qwen3-4B-AWQ when 8B leaves < 16k context |
| `llm-small` | Qwen3-8B only (L4 / T4) |
| `auto` | the largest stack that fits: full-stack, else rag-mid, else rag-small |

带备选的预设（`decision-auto`、`rag-mid`、`rag-small`、`auto`）会采用**第一个放得下的备选**。

## 3. 预设 × GPU 适配表（由 `python stack/planner.py` 生成）

格子里是大模型、量化方式和规划的起始上下文；`no` = 规划阶段就会停下，不会开始下载。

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

GPU：T4 16GB sm_75 · L4 24GB sm_89 · A100 40/80GB sm_80 · H100 80GB sm_90 · G4（RTX PRO 6000 Blackwell）96GB sm_120。不支持 TPU。
例：A100-80GB 跑 `full-stack` → 大模型显存比例 0.58、上下文 131072（KV fp8→auto），向量 0.13、重排 0.13、语音识别 0.08、配音约 4.5 GiB；
那次真实运行从 131072 起步，最后由上下文逐档降落在 65536。

## 4. 模型目录（`stack/planner.py: CATALOG`）

大小于 2026-12-07 从 Hugging Face API 读取。

| key | role | engine | variants (HF repo, download) | min sm | license |
|---|---|---|---|---|---|
| `qwen4-35b-a3b` | llm | vllm | fp8: `Qwen/Qwen4-35B-A3B-FP8` (60.2 GB)<br>bf16: `Qwen/Qwen4-35B-A3B` (113.7 GB) | 8.0 | apache-2.0 |
| `qwen3-30b-a3b-instruct-2507` | llm | vllm | fp8: `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` (31.2 GB) | - | apache-2.0 |
| `qwen3-30b-a3b` | llm | vllm | gptq-moe: `Qwen/Qwen3-30B-A3B-GPTQ-Int4` (16.95 GB) | - | apache-2.0 |
| `qwen3-14b` | llm | vllm | awq: `Qwen/Qwen3-14B-AWQ` (9.99 GB) | - | apache-2.0 |
| `qwen3-8b` | llm | vllm | fp8: `Qwen/Qwen3-8B-FP8` (9.45 GB)<br>awq: `Qwen/Qwen3-8B-AWQ` (6.11 GB) | - | apache-2.0 |
| `qwen3-4b-instruct-2507` | llm | vllm | fp8: `Qwen/Qwen3-4B-Instruct-2507-FP8` (5.21 GB) | - | apache-2.0 |
| `qwen3-4b` | llm | vllm | awq: `Qwen/Qwen3-4B-AWQ` (2.68 GB) | - | apache-2.0 |
| `qwen3-embedding-0.6b` | embed | vllm | bf16: `Qwen/Qwen3-Embedding-0.6B` (1.21 GB) | - | apache-2.0 |
| `qwen3-embedding-4b` | embed | vllm | bf16: `Qwen/Qwen3-Embedding-4B` (8.06 GB) | - | apache-2.0 |
| `qwen3-embedding-8b` | embed | vllm | bf16: `Qwen/Qwen3-Embedding-8B` (15.15 GB) | - | apache-2.0 |
| `qwen3-reranker-0.6b` | rerank | vllm | bf16: `Qwen/Qwen3-Reranker-0.6B` (1.21 GB) | - | apache-2.0 |
| `qwen3-reranker-4b` | rerank | vllm | bf16: `Qwen/Qwen3-Reranker-4B` (8.06 GB) | - | apache-2.0 |
| `qwen3-asr-1.7b` | asr | vllm | bf16: `Qwen/Qwen3-ASR-1.7B` (4.7 GB) | 8.0 | apache-2.0 |
| `qwen3-asr-0.6b` | asr | vllm | bf16: `Qwen/Qwen3-ASR-0.6B` (1.88 GB) | 8.0 | apache-2.0 |
| `faster-whisper-large-v3` | asr | faster-whisper | fp16: `Systran/faster-whisper-large-v3` (3.09 GB) | - | mit |
| `faster-whisper-small` | asr | faster-whisper | fp16: `Systran/faster-whisper-small` (0.49 GB) | - | mit |
| `cosyvoice3-0.5b` | tts | cosyvoice | fp16: `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` (6.4 GB) | 7.0 | apache-2.0 |

## 5. 规划规则

- **按计算能力选权重格式**：fp16 ≥ 7.0；bf16 ≥ 8.0（T4 上的小型 bf16 向量/重排模型用 `--dtype half` 跑）；fp8 ≥ 8.0，sm_89+ 是原生 FP8，A100 上是 Marlin 只量化权重（会多算一点显存）；AWQ / GPTQ ≥ 7.5（T4 上内核较慢）；GPTQ-MoE ≥ 8.0；NVFP4 ≥ 10.0。Qwen3-ASR 需要 sm_80，T4 上换成 faster-whisper。
- **KV 缓存**：Qwen4 在 sm_89+ 上依次尝试 NVFP4 → FP8 → BF16，在 A100 上 FP8 → BF16；其它模型用 `auto`。
- **显存**：vLLM 上的向量/重排/语音识别约需 权重 × 1.25 + 0.8 GiB（比例向上取整）；faster-whisper 和 CosyVoice 用固定预算；预留 1 GiB + 每个进程 0.15 GiB；大模型分剩下的（或用它自己的 `memory`），最多整卡的 0.92。
- **上下文**：在 262144 / 131072 / 65536 / 32768 / 16384 / 8192 / 4096 中（不超过模型上限、不少于 `min_context`）取权重 + 激活 + KV 放得下的最大一档；运行时 vLLM 还放不下会再自动降档。
- **尽早失败**：必需服务放不下时，Cell ② 直接报错：原因、这张卡放得下的预设、这个配置能放进的更大的 Colab GPU。可选服务会先被去掉。主机内存和本地磁盘也会检查。

## 6. 产出

Cell ⑩ 打印 Base URL、Key 和环境变量块（`OPENAI_BASE_URL`、`OPENAI_API_KEY`、`CHAT_MODEL`、`EMBEDDING_MODEL`、`RERANK_MODEL`、`ASR_MODEL`、`TTS_MODEL`，只列出部署了的角色），
不含 Key 的副本写到 `/content/stack/env_block.txt`。路由：`/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`、`/v1/rerank`（`/rerank`、`/v2/rerank`、`/v1/score`）、
`/v1/audio/transcriptions`、`/v1/audio/speech`、`/v1/models`。

## 7. 测试（离线，不需要 GPU）

```bash
cd stack/tests
python test_planner.py                       # 每个预设 × 每张卡、拒绝信息、量化/dtype/KV、自定义模型
NB_NAME=deploy_configurable.ipynb python check_notebook.py
python dryrun_configurable.py                # 10 个假 GPU 场景（见英文版）
```

## 8. 还需要真卡验证

- 小模型（Qwen3-8B/4B、0.6B 向量/重排）和自定义模型公式的显存估算；
- T4：vLLM 在 Turing 上跑 AWQ 和 `--dtype half`；T4 上的 faster-whisper + CosyVoice；
- A100-40GB：Qwen3-30B-A3B GPTQ-Int4（MoE）以及 30B FP8 的 Marlin 路径；
- L4：Qwen3-8B FP8 32k；
- G4（sm_120）和 H100：当前 vLLM nightly 下的 NVFP4 KV 路径；
- Qwen3-ASR 和 CosyVoice3 整体；只部署大模型时 0.90 / 131072 的情况。
