# Colab H100 / G4 模型全家桶：一键部署说明

文件：`notebooks/deploy_stack_h100.ipynb`（由 `tools/build_stack_notebook.py` 生成，**改动请改构建脚本和 `stack/` 里的源文件再重新生成**）。A100 全家桶见 [a100.zh.md](a100.zh.md)；只要决策大模型见 [llm-a100.zh.md](llm-a100.zh.md)。在 ① 把 `SERVICES_SET` 改成 `"llm"` 也可以只启动大模型（显存比例自动提到 0.90）。

## 部署了什么
同一张 H100 80GB 上跑 5 个服务，对外只有 **1 个网关端口 → 1 条 Cloudflare 临时隧道 → 1 把 `clk-...` Key**。除 `/health` 外所有路由不带 Key 都返回 401。

| 角色 | 对外 model 名 | HF 权重 | 后端 | 路由 |
|---|---|---|---|---|
| 大模型 | `qwen4-35b-a3b`（思考）/ `qwen4-35b-a3b-fast`（不思考） | `Qwen/Qwen4-35B-A3B-FP8` | vLLM nightly，qwen4 工具+思考解析器，MTP | `/v1/chat/completions` |
| 向量 | `qwen3-embedding-4b` | `Qwen/Qwen3-Embedding-4B` | vLLM `--runner pooling --convert embed` | `/v1/embeddings` |
| 重排 | `qwen3-reranker-4b` | `Qwen/Qwen3-Reranker-4B` | vLLM，官方 hf-overrides + 打分模板 | `/v1/rerank` `/rerank` `/v2/rerank` `/v1/score` |
| 语音识别（可选） | `qwen3-asr-1.7b`（备用 `faster-whisper-large-v3`） | `Qwen/Qwen3-ASR-1.7B` / `Systran/faster-whisper-large-v3` | vLLM 原生 / faster-whisper | `/v1/audio/transcriptions` |
| 中文配音（可选） | `cosyvoice3-0.5b` | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | 自写 FastAPI（CosyVoice 官方代码，固定 commit `074ca6d`） | `/v1/audio/speech` `/v1/audio/voices` |

网关还接受 OpenAI 的老名字：`whisper-1`→语音识别、`tts-1`/`tts-1-hd`/`gpt-4o-mini-tts`→配音、`text-embedding-3-small`→向量。
`-fast` 别名会在请求里补 `reasoning_effort:"none"`、`temperature 0.7 / top_p 0.8 / top_k 20`（客户端传了就以客户端为准）。

## 怎么跑
1. Colab 打开 notebook → 运行时类型选 **H100**，勾「高 RAM」→ `全部运行`。
2. 全程约 45–80 分钟（安装 5–15、下载 10–30、启动 20–35）。
3. ⑫ 验收输出 ✅/❌ 汇总；⑬ 打印 Base URL、各角色 model 名、Python 示例、环境变量块（Key 用 `<COLAB_API_KEY>` 占位）。**真实 Key 只在你自己的 Notebook 输出里，并存在 Colab 的 `/content/stack/API_KEY.txt`，不要贴到聊天或提交到 git。**
4. ⑭ 保活会一直跑，不要停。用完把 ⑮ 的 `STOP_NOW` 改成 `True` 单独运行 → 杀进程 + `runtime.unassign()`。

## 显存预算（H100 = 79.6 GiB 可用）
| 服务 | 方式 | 预算 |
|---|---|---|
| Qwen4 FP8 | `--gpu-memory-utilization 0.56`，上下文 131072（不够自动降 65536→32768），并发 16，NVFP4 KV（不支持则自动 FP8 KV），`--language-model-only` | 44.6 GiB（权重 ~37 + 激活/Graph ~3 + KV/线性注意力状态 ~4.5） |
| Embedding-4B | 0.13，eager，单条 8192 token | 10.4 GiB（显存不够自动 FP8 量化重试） |
| Reranker-4B | 0.13，eager | 10.4 GiB（同上） |
| Qwen3-ASR-1.7B | 0.08，eager | 6.4 GiB |
| CosyVoice3 | PyTorch fp16，最后启动，至少要 5 GiB 剩余 | ~3–5 GiB |
| 合计 | | ~76 GiB，余量 ~3.5 GiB |

主机内存：N-gram 表 20.5GB 放内存 + 各进程，要求 ≥ 40GB（建议 ≥ 64GB，勾高 RAM）。磁盘：权重 ~91GB + venv ~30GB。

## 失败策略
- 核心（大模型、向量、重排）失败：停下并打印日志尾部。
- 可选（语音识别、配音）失败/显存不够：记录原因、跳过，其它照常交付；Qwen3-ASR 起不来会自动装 faster-whisper 顶上。
- 每启动一个服务打印一次 `nvidia-smi`。
- 依赖隔离：vLLM（py3.12）、网关（py3.12）、CosyVoice（py3.10 + torch 2.3.1）、faster-whisper（py3.12）各一个 uv venv。

## 源码与本地测试（不需要 GPU）
```
stack/gateway.py            网关（Key 校验、按路径/模型路由、流式透传、音频自动转码 16k wav、配置热加载）
stack/tts_server.py         CosyVoice3 → OpenAI /v1/audio/speech（支持 speed、instructions、克隆声音）
stack/fw_server.py          faster-whisper 备用 ASR
stack/qwen3_reranker.jinja  vLLM 官方 Qwen3-Reranker 打分模板
stack/tests/test_gateway.py     网关 + 5 个假后端：401、路由、别名、流式、转码、热加载（38 项）
stack/tests/test_tts_server.py  配音服务请求处理（假模型，12 项）
stack/tests/dryrun_notebook.py  用假 nvidia-smi / vllm / cloudflared 把整本 Notebook 跑一遍（跳过安装/下载）
stack/tests/check_notebook.py   nbformat 校验 + 每个 Cell py_compile + pyflakes
```
重新生成：`python tools/build_stack_notebook.py`（A100 加 `--gpu a100`）。测试依赖见 `requirements-dev.txt`。

## 已知风险
- **显存紧**：Qwen4 的 KV/线性注意力状态大小是按 config 估算的（10 层全注意力、2 个 KV 头、256 维；30 层 DeltaNet 每序列 ~60MB），没有在真卡上测过；有自动降上下文兜底。
- **NVFP4 KV 在 H100 上**：官方 recipe 的 H100 渲染命令里有 `--kv-cache-dtype nvfp4`，但未实测；报不支持会自动改 FP8 KV。
- **vLLM nightly 漂移**：每天的轮子可能改参数名或坏掉；可在 `VLLM_WHEEL_URL` 固定某个 commit 的轮子。
- **多个 vLLM 进程共卡**：后启动的进程会检查剩余显存，前面的进程实际占用略超比例时，后面的可能起不来（核心会自动 FP8 量化重试；可选的会跳过）。
- **CosyVoice 依赖老**（torch 2.3.1、openai-whisper 构建和运行都需要 `pkg_resources`，所以 venv 里固定 `setuptools<81`）：安装失败只会跳过配音。
- **Cloudflare 临时隧道**：单个非流式请求约 100 秒超时（524），长任务请用 `stream:true`；地址每次重启都变；按 Colab 条款，隧道/代理用途可能被限制。
- **Qwen3-Embedding 查询指令**：官方建议查询加 `Instruct: ...\nQuery:` 前缀，直接发原文效果略低于最优。
- 切到 2560 维向量后需要重建已有向量库；批量请求用 `dimensions` 截断。更多见 [known-issues.md](known-issues.md)。
