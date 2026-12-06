# 已知问题 / Known issues

## 重排分数「挤在一起」（未确认是 bug）
- 一次真实运行里，重排对一组内容很相似的候选打分都落在 0.07–0.45。
- **离线核查**：`stack/qwen3_reranker.jinja` 与 vLLM 官方示例 `examples/pooling/score/template/qwen3_reranker.jinja` 逐字相同；加载参数（`architectures: Qwen3ForSequenceClassification`、`classifier_from_token: ["no","yes"]`、`is_original_qwen3_reranker: true`）也与 vLLM 官方文档一致；新增的 `stack/tests/test_reranker_template.py` 验证渲染结果与 Qwen3-Reranker 模型卡的官方提示词格式一致。离线**无法验证**的是真实 GPU 上的分数分布。
- 更可能的原因：候选只在少数字段值/日期上不同，交叉编码器本来就很难拉开分数；默认指令是通用的「检索相关段落」。
- 自检：部署后运行 `python tools/rerank_selftest.py`（明显相关 vs 无关的文档，应当拉开）。如果这个也拉不开，请怀疑 FP8 在线量化兜底（日志里「重排…FP8 量化重试」）或 vLLM nightly 的回归，并在 Issue 里附日志。
- 缓解：把 `qwen3_reranker.jinja` 里默认的 Instruct 改成贴合你任务的一句话；对「近似重复」的候选，让 LLM 直接阅读候选列表做选择（见 [eval-learnings.md](eval-learnings.md)）。

## 重排反而让 top-1 变差（一次评测）
在「近似重复候选」的消歧评测里，只用向量 top-1 是 38/40；加了这个重排后 top-1 降到 31/40。重排分数还会挤在一起（见上）。需要精确消歧时，优先让 LLM（开思考）直接读完整候选列表，不要默认把重排放在向量后面。

## 结构化输出：JSON-schema 约束解码返回 400
在这套 vLLM nightly 配置上，`response_format={"type":"json_schema",...}`（XGrammar 约束解码）会返回 HTTP 400。可用 `response_format={"type":"json_object"}`（路由评测 84% → 92.4%，同时把 `max_tokens` 放到 1024），并在提示词里写清楚允许的取值。

## 向量批量请求在隧道上很慢
默认 2560 维，批量请求的响应体很大，经 Cloudflare 临时隧道传输慢，容易超过客户端超时。→ 请求里加 `dimensions=1024`（或 512/256，Matryoshka 截断，需自行验证精度），并适当放宽客户端超时（≤100 秒，见下）。示例和 Notebook 输出已默认带 `dimensions`。

## CosyVoice 缺 `pkg_resources`
真实运行时 CosyVoice 报 `ModuleNotFoundError: No module named 'pkg_resources'`（uv 建的 venv 默认没有 setuptools）。**已修**：安装步骤里把 `setuptools<81` 写进配音依赖，并在安装自检里 `import pkg_resources`，缺了会在安装阶段就报出来而不是启动时才失败。**尚未在真 GPU 上重测**；失败仍只会跳过配音，不影响其它服务。

## H100 / G4 / A100 分配失败
`CreateAssignment` HTTP 400 `Precondition check failed`（`AssignFailure`），常见且不一定是 CU 用完：一次真实遭遇里 CU 余额充足，三种大卡都被拒绝，对话框提示 “Check your recurrence date”。可能是按计费周期重置的额度或库存问题（推测，未证实）。重试、换时段，或回退到 A100 80GB。见 [gpu-and-cost.md](gpu-and-cost.md)。

## A100 相关
- A100 40GB 装不下 Qwen4 全套，旧版 Notebook 会在 ② 停止；断开重新分配，或用 `deploy_configurable` 的 `decision-auto` / `rag-mid`（会换成 Qwen3-30B-A3B）。
- `deploy_configurable` 的显存/上下文规划是估算（按一次 A100-80GB 真机运行校准），小模型、T4/L4/A100-40GB/H100/G4 上都还没真机验证；运行时仍会逐档降上下文、换 KV 精度、跳过可选服务。
- 131072 上下文在 A100 80GB 上启动失败，自动降到 65536（FP8 KV）。如果需要更长上下文，需要减小其他服务的显存比例或关掉其中几个。
- A100 没有 FP8 硬件，走 Marlin 仅权重 FP8，吞吐低于 H100。H100 版 Notebook 只在假 GPU 上演练过，没在真 H100/G4 上跑过。

## 其它
- **隧道**：Cloudflare quick tunnel 对单个非流式请求约 100 秒超时（524），长生成请用 `stream=true`；地址每次重启都变；没有 SLA。网关本身不会缩短或延长这个限制（网关到后端的读超时是 900 秒）。配音（`/v1/audio/speech`）和语音识别也是一次性非流式返回，长文本/长音频要拆成小段，每段都在 100 秒内完成。
- **`-fast` 别名只对 `/v1/chat/completions` 补默认参数**（`reasoning_effort:"none"` 等）；用 `/v1/completions` 或 `/v1/responses` 时只会换成主模型名，需要自己传参数。
- **LLM-only Notebook 未经真卡验证**：`deploy_llm_a100`（0.90 显存比例、131072 上下文）只在假 GPU 上演练过。
- **vLLM nightly 漂移**：每天的轮子可能改参数或坏掉；可用 `VLLM_WHEEL_URL` 固定某个 commit 的轮子。
- **多个 vLLM 进程共卡**：后启动的进程看到的剩余显存比预期少时可能起不来；核心服务会自动 FP8 量化重试，可选服务会被跳过。
- **Colab 会话上限和回收**：会话到时或 CU 用完，运行时被回收，服务立刻下线。
- **Qwen3-Embedding 查询指令**：官方建议查询前加 `Instruct: …\nQuery:`；直接发原文效果略低。
