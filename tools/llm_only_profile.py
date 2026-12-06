"""Patches for `--services llm`: a single decision LLM on the whole GPU.

Applied after the GPU profile (H100 or A100). Each patch asserts its anchor exists.
Runtime still parses SERVICES_SET and bumps LLM_GPU_UTIL to 0.90 if it was left at the
full-stack default (0.56/0.57); baking "llm" / 0.90 into the notebook means Run all
needs no edits and the config cell shows the real values.
"""


def apply_llm_only_profile(cell, sub, gpu):
    # ---------------------------------------------------------------- intro
    if gpu == "a100":
        c = cell("# 一键部署「模型全家桶」到 Colab A100-80GB")
        t = c.source
        t = sub(t, "# 一键部署「模型全家桶」到 Colab A100-80GB（Qwen4 + 向量 + 重排 + 语音识别 + 中文配音）",
                "# 在 Colab A100-80GB 上部署 Qwen4 决策大模型（vLLM + OpenAI 兼容 API + Cloudflare 隧道）")
        t = sub(t, "运行时类型选 **A100**（⚠️ 必须是 **80GB** 显存的那种；如果分到 40GB 的 A100，下面 ② 会直接报错，因为 Qwen4 权重本身就要 ~37GiB），建议勾选「高 RAM」",
                "运行时类型选 **A100**（⚠️ 必须是 **80GB** 显存的那种；如果分到 40GB 的 A100，下面 ② 会直接报错，因为 Qwen4 权重本身就要 ~37GiB），建议勾选「高 RAM」。**不用改配置，直接全部运行。**")
        t = sub(t,
                '> 只要决策大模型、不要向量/重排/语音时：把 ① 里的 `SERVICES_SET` 改成 `"llm"`（整卡给大模型，显存比例自动提到 0.90，优先冲 131072 上下文）。也可以直接打开 `deploy_llm_a100.ipynb`，无需改配置。',
                '> 本 Notebook 已预设 `SERVICES_SET="llm"`：只启动大模型（`qwen4-35b-a3b` 与不思考别名 `qwen4-35b-a3b-fast`），显存比例 0.90，上下文优先 131072（不够再自动降到 65536 / 32768）。向量、重排、语音识别、配音都不会下载或启动。')
        c.source = t
    else:
        c = cell("# 一键部署「模型全家桶」到 Colab H100")
        t = c.source
        t = sub(t, "# 一键部署「模型全家桶」到 Colab H100（Qwen4 + 向量 + 重排 + 语音识别 + 中文配音）",
                "# 在 Colab H100 上部署 Qwen4 决策大模型（vLLM + OpenAI 兼容 API + Cloudflare 隧道）")
        t = sub(t,
                '> 只要决策大模型、不要向量/重排/语音时：把 ① 里的 `SERVICES_SET` 改成 `"llm"`（整卡给大模型，显存比例自动提到 0.90，优先冲 131072 上下文）。也可以直接打开 `deploy_llm_a100.ipynb`，无需改配置。',
                '> 本 Notebook 已预设 `SERVICES_SET="llm"`：只启动大模型，显存比例 0.90，上下文优先 131072。向量、重排、语音识别、配音都不会下载或启动。')
        c.source = t

    # Drop the unused-role rows from the intro table (keep the two chat aliases).
    c = cell("| 角色 | 对外 model 名 |")
    t = c.source
    for row in (
        "| 向量 | `qwen3-embedding-4b` | `Qwen/Qwen3-Embedding-4B`（2560 维，支持 `dimensions` 截断） | `/v1/embeddings` |",
        "| 重排 | `qwen3-reranker-4b` | `Qwen/Qwen3-Reranker-4B`（vLLM 官方 hf-overrides + 打分模板） | `/v1/rerank`、`/rerank`、`/v2/rerank`、`/v1/score` |",
        "| 语音识别 | `qwen3-asr-1.7b`（失败时自动换 `faster-whisper-large-v3`） | `Qwen/Qwen3-ASR-1.7B` | `/v1/audio/transcriptions` |",
        "| 中文配音 | `cosyvoice3-0.5b` | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | `/v1/audio/speech`、`/v1/audio/voices` |",
    ):
        t = sub(t, row + "\n", "")
    c.source = t

    c = cell("**流程：**")
    t = c.source
    t = sub(t, "① 配置 → ② 硬件/内存/磁盘校验与显存预算 → ③ 安装 vLLM、网关、cloudflared → ④ 安装配音环境 → ⑤ 下载权重 → ⑥ 生成 Key、写入服务脚本 → ⑦ 启动大模型 → ⑧ 向量+重排 → ⑨ 语音识别 → ⑩ 配音 → ⑪ 网关+隧道 → ⑫ 公网端到端验收 → ⑬ 交付信息 → ⑭ 保活 → ⑮ 停止与清理",
            "① 配置 → ② 硬件校验 → ③ 安装 vLLM、网关、cloudflared → ④⑤ 跳过配音安装/其它权重（本模式不启动）→ ⑥ 生成 Key → ⑦ 启动大模型 → ⑧⑨⑩ 跳过 → ⑪ 网关+隧道 → ⑫ 验收（对话/流式/工具调用/401）→ ⑬ 交付信息 → ⑭ 保活 → ⑮ 停止与清理")
    t = sub(t, "> ⚠️ **显存很紧（80GB 装 5 个模型）。** 启动顺序固定为：大模型 → 向量 → 重排 → 语音识别 → 配音，每启动一个就打印一次 `nvidia-smi`。大模型、向量、重排是**核心**，失败会停下并打印日志；**配音、语音识别是可选的**，失败/显存不够只会记录原因并跳过，其它服务照常交付。",
            "> ⚠️ **本模式只部署大模型**，整张 80GB 显卡都给 Qwen4-35B-A3B-FP8（显存比例 0.90，约 72GiB），优先冲击 131072 上下文。")
    c.source = t

    # ---------------------------------------------------------------- config
    c = cell("SERVICES_SET    =")
    t = c.source
    t = sub(t, 'SERVICES_SET    = "all"', 'SERVICES_SET    = "llm"')
    # Show the 0.90 budget in the config cell (the runtime bump would also do this).
    if "LLM_GPU_UTIL       = 0.57" in t:
        t = sub(t, "LLM_GPU_UTIL       = 0.57     # A100-80GB 总显存 80.0GiB：0.57 × 80 ≈ 45.6GiB = Marlin FP8 权重 ~37.5GiB（比 H100 多 ~0.5GiB 的 Marlin 重排 scale）+ 激活/CUDA Graph ~3GiB + KV(FP8)/线性注意力状态 ~5GiB",
                "LLM_GPU_UTIL       = 0.90     # 只部署大模型：0.90 × 80 ≈ 72GiB，给权重 ~37.5GiB + 激活/CUDA Graph + 131072 上下文的 KV 留足余量（全家桶 0.57 时 131072 启动失败过）")
    elif "LLM_GPU_UTIL       = 0.56" in t:
        t = sub(t, "LLM_GPU_UTIL       = 0.56     # 0.56 × 79.6GiB ≈ 44.6GiB：FP8 权重 ~37GiB + 激活/CUDA Graph ~3GiB + KV/线性注意力状态 ~4.5GiB",
                "LLM_GPU_UTIL       = 0.90     # 只部署大模型：0.90 × 80 ≈ 72GiB，优先冲击 131072 上下文")
    t = sub(t, "ENABLE_ASR      = True    # 语音识别（可选服务）",
            "ENABLE_ASR      = False   # 本 Notebook 只部署大模型；改 SERVICES_SET=\"all\" 可恢复全家桶")
    t = sub(t, "ENABLE_TTS      = True    # CosyVoice3 配音（可选服务）",
            "ENABLE_TTS      = False   # 本 Notebook 只部署大模型")
    c.source = t

    # ---------------------------------------------------------------- markdown about disk / RAM / download
    c = cell("## ② 硬件、主机内存、磁盘校验 + 显存预算")
    t = c.source
    t = sub(t, "- 主机内存：Qwen4 的 N-gram 表（FP8 版 20.5GB）放在**主机内存**，再加 5 个服务进程，至少 40GB，建议 ≥ 64GB（勾选「高 RAM」）。\n- 磁盘：权重约 91GB + 4 个虚拟环境约 30GB。",
            "- 主机内存：Qwen4 的 N-gram 表（FP8 版 20.5GB）放在**主机内存**，至少 40GB，建议勾选「高 RAM」。\n- 磁盘：只要大模型权重约 60GB + vLLM/网关环境约 15–20GB。")
    c.source = t

    c = cell("## ⑤ 下载权重到 Colab 本地盘")
    t = c.source
    t = sub(t, "大模型 60GB + 向量/重排各 8GB + 语音识别 4.7GB + 配音约 6.4GB，视网速 10–30 分钟。",
            "只下载大模型 `Qwen/Qwen4-35B-A3B-FP8`（约 60GB），视网速 10–25 分钟。")
    c.source = t
