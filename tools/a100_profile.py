"""A100-80GB patches for build_stack_notebook.py (`--gpu a100`).

The H100 notebook is built unchanged; for A100 these patches are applied to the built cells (each patch asserts its
anchor text exists, so a drift in the base notebook fails the build loudly instead of silently skipping a patch).

What differs on Ampere (sm_80), all checked against vLLM main source on 2026-12-06:
  * Weights: `Qwen/Qwen4-35B-A3B-FP8` still works. No FP8 tensor cores, but vLLM's FP8 block-quant linear layers
    (MarlinFP8ScaledMMLinearKernel, kFp8Static128BlockSym) and block-FP8 MoE (MarlinExperts, kFp8Static128BlockSym) run
    as weight-only FP8 on compute capability >= 7.5; the Triton/DeepGEMM/CUTLASS/FlashInfer FP8 MoE backends are all
    gated on sm_89/sm_90, so the oracle falls through to Marlin by itself. GPU-resident weights stay ~37 GiB.
  * KV cache: the Qwen4 QSA attention rejects `--kv-cache-dtype nvfp4` below sm_89 (NotImplementedError in
    qwen4_exp/nvidia/qsa.py), accepts `fp8` on sm_80 via a byte-decode Triton path (vLLM PR #60602, merged), or `auto`(bf16).
  * Indexer: `--attention-config.indexer_kv_dtype fp8` raises ValueError below sm_89 (qsa_indexer.py); the default
    (auto -> bf16) works, so the flag is simply not passed (llm_args only adds it for nvfp4).
  * Hopper-only paths (CuTe-DSL hyper-connection/skinny GEMM kernels, cooperative top-k, FlashInfer QSA prefill) are
    capability-gated inside vLLM with Triton/PyTorch fallbacks; this notebook passes no Hopper-specific flag/env.
"""


def apply_a100_profile(cell, sub):
    # ---------------------------------------------------------------- 0. intro markdown
    c = cell("# 一键部署「模型全家桶」到 Colab H100")
    t = c.source
    t = sub(t, "到 Colab H100（Qwen4", "到 Colab A100-80GB（Qwen4")
    t = sub(t, "运行时类型选 **H100（80GB）**，建议勾选「高 RAM」",
            "运行时类型选 **A100**（⚠️ 必须是 **80GB** 显存的那种；如果分到 40GB 的 A100，下面 ② 会直接报错，因为 Qwen4 权重本身就要 ~37GiB），建议勾选「高 RAM」")
    t = sub(t, "（vLLM nightly，qwen4 工具/思考解析器，MTP）",
            "（vLLM nightly，qwen4 工具/思考解析器，MTP；**A100 没有 FP8 硬件，vLLM 自动走 Marlin「仅权重 FP8」内核**）")
    t = sub(t, "> 大模型启动失败会自动降级重试：上下文 131072 → 65536 → 32768；若 H100 不支持 NVFP4 KV 缓存则自动改用 FP8 KV。",
            "> 大模型启动失败会自动降级重试：上下文 131072 → 65536 → 32768；**A100 不支持 NVFP4 KV，直接用 FP8 KV（vLLM 在 sm_80 上用字节解码内核），再不行才退回 BF16 KV**；A100 上不传 `--attention-config.indexer_kv_dtype fp8`（该选项需要 sm_89+）。")
    c.source = t

    # ---------------------------------------------------------------- 1. config cell
    c = cell("LLM_ID    =")
    t = c.source
    t = sub(t, "LLM_GPU_UTIL       = 0.56     # 0.56 × 79.6GiB ≈ 44.6GiB：FP8 权重 ~37GiB + 激活/CUDA Graph ~3GiB + KV/线性注意力状态 ~4.5GiB",
            "LLM_GPU_UTIL       = 0.57     # A100-80GB 总显存 80.0GiB：0.57 × 80 ≈ 45.6GiB = Marlin FP8 权重 ~37.5GiB（比 H100 多 ~0.5GiB 的 Marlin 重排 scale）+ 激活/CUDA Graph ~3GiB + KV(FP8)/线性注意力状态 ~5GiB")
    t = sub(t, "EXTRA_LLM_ARGS     = []       # 额外 vllm serve 参数",
            "EXTRA_LLM_ARGS     = []       # 额外 vllm serve 参数\n"
            "KV_LADDER_AMPERE   = [\"fp8\", \"auto\"]             # sm<89（A100）：NVFP4 KV 不支持；先 FP8 KV（sm_80 字节解码内核），崩了再 BF16(auto)\n"
            "KV_LADDER_NEW      = [\"nvfp4\", \"fp8\", \"auto\"]    # sm>=89（万一分到 H100/G4 等）：沿用 H100 版本的顺序")
    t = sub(t, 'LLM_ID    = "Qwen/Qwen4-35B-A3B-FP8"                 # 60.2GB：GPU 常驻 39.7GB + N-gram 表 20.5GB 放主机内存',
            'LLM_ID    = "Qwen/Qwen4-35B-A3B-FP8"                 # 60.2GB：GPU 常驻 39.7GB + N-gram 表 20.5GB 放主机内存。A100：Marlin 仅权重 FP8（vLLM 源码核实，见 a100_profile.py）')
    # failure classification: FP8-KV kernel problems on Ampere -> fall back to the next KV dtype
    t = sub(t, '''def classify_failure(log):
    t = tail(log, 80)
    if KV_RE.search(t):
        return "kv_dtype"
''', '''FP8KV_RE = re.compile(r"fp8e4nv|e4m3[^\\n]{0,100}(not supported|unsupported|cannot lower|requires)"
                      r"|indexer_kv_dtype='fp8' requires|(fp8|float8)[^\\n]{0,80}requires (SM|sm|compute)", re.I)

def classify_failure(log):
    t = tail(log, 80)
    if KV_RE.search(t):
        return "kv_dtype"
    if FP8KV_RE.search(t):
        return "fp8_kernel"
''')
    c.source = t

    # ---------------------------------------------------------------- 2. hardware check
    c = cell("## ② 硬件、主机内存、磁盘校验 + 显存预算")
    c.source = sub(c.source, "- 必须是 ≥ 78GiB 显存的卡（H100 80GB；G4 96GB 也可以，余量更大）。`ALLOW_H100=True` 已默认打开。",
                   "- 必须是 **A100 80GB**（显存 ≥ 78GiB；H100 80GB / G4 96GB 万一分到也行）。**A100 40GB 会立刻报错停止**（权重放不下）。\n"
                   "- 同时读取 GPU 计算能力（A100 = 8.0）来决定 KV 缓存档位：A100 用 FP8 → BF16，没有 NVFP4。")

    c = cell("print(subprocess.run([\"nvidia-smi\"], capture_output=True, text=True).stdout)\nq = subprocess.run")
    t = c.source
    t = sub(t, "选择 H100 后重新运行", "选择 A100 后重新运行")
    t = sub(t, '"--query-gpu=name,memory.total,driver_version"', '"--query-gpu=name,memory.total,driver_version,compute_cap"')
    t = sub(t, 'gpu_name, mem_mib, driver = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]',
            '_f = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]\n'
            'gpu_name, mem_mib, driver = _f[0], _f[1], _f[2]\n'
            'try:\n'
            '    CC = float(_f[3])\n'
            'except (IndexError, ValueError):\n'
            '    CC = 8.0 if "A100" in gpu_name else 9.0\n'
            'KV_LADDER = list(KV_LADDER_NEW if CC >= 8.9 else KV_LADDER_AMPERE)')
    t = sub(t, 'print(f"GPU: {gpu_name} | 显存 {TOTAL_GIB:.1f} GiB | 驱动 {driver} | 驱动支持 CUDA {cuda_drv}")',
            'print(f"GPU: {gpu_name} | 显存 {TOTAL_GIB:.1f} GiB | 计算能力 {CC} | 驱动 {driver} | 驱动支持 CUDA {cuda_drv}")\n'
            'print("KV 缓存档位（失败自动换下一档）:", KV_LADDER)')
    t = sub(t, '''elif "A100" in gpu_name:
    print("⚠️ A100 没有 FP8/FP4 硬件：FP8 权重走仅权重量化路径、NVFP4 KV 不可用（会自动改 FP8 KV），性能与可用性未验证。")''',
            '''elif "A100" in gpu_name:
    if TOTAL_GIB < 78:
        raise RuntimeError(f"分到的是 A100 40GB（显存只有 {TOTAL_GIB:.0f} GiB）。这套全家桶光 Qwen4-35B-A3B-FP8 的权重就要 ~37GiB，"
                           "再加向量/重排/语音识别/配音至少需要 80GB，40GB 的 A100 装不下，继续跑只会 OOM 浪费时间。"
                           "请：运行时 → 断开并删除运行时 → 重新选 A100 连接，直到显存显示 80GB；若一直是 40GB，请改选 H100(80GB) 或 G4(96GB)。")
    print("ℹ️ A100-80GB：没有 FP8 硬件，Qwen4 的 FP8 权重走 vLLM Marlin「仅权重 FP8」内核（块量化线性层和 MoE 都支持，已对照 vLLM 源码核实）；"
          "NVFP4 KV 不可用，改用 FP8 KV（sm_80 字节解码内核）→ 不行再 BF16 KV；速度会比 H100 慢，且这套组合没有在真卡上实测过。")''')
    t = sub(t, '("大模型 Qwen4-35B-A3B-FP8", LLM_GPU_UTIL * TOTAL_GIB, "核心")', '("大模型 Qwen4-35B-A3B-FP8（A100: Marlin W8A16）", LLM_GPU_UTIL * TOTAL_GIB, "核心")')
    c.source = t

    # ---------------------------------------------------------------- 3. LLM start
    c = cell("## ⑦ 启动大模型 Qwen4-35B-A3B-FP8")
    t = c.source
    t = sub(t, "参数照搬 vLLM 官方 recipe（H100 / FP8 / 工具调用 / 思考 / MTP）", "参数基于 vLLM 官方 recipe（H100 版 / FP8 / 工具调用 / 思考 / MTP），按 A100 改动：去掉 NVFP4 KV 和 indexer fp8（sm_80 不支持）")
    t = sub(t, "另外加了：显存比例 `0.56`", "另外加了：显存比例 `0.57`")
    t = sub(t, "失败时自动降级：上下文 131072 → 65536 → 32768；若报 NVFP4 KV 不支持则改 FP8 KV。加载约 8–20 分钟。",
            "失败时自动降级：上下文 131072 → 65536 → 32768；KV 缓存档位 FP8 → BF16(auto)。A100 上加载（含 Marlin 权重重排、JIT、CUDA Graph）约 10–25 分钟。")
    c.source = t

    c = cell("def llm_args(max_len, kv):")
    t = c.source
    t = sub(t, 'li, kv, attempts = 0, "nvfp4", []', 'ki, li, attempts = 0, 0, []\nkv = KV_LADDER[0]')
    t = sub(t, '''    if kind == "kv_dtype" and kv == "nvfp4":
        kv = "fp8"; print("→ 改用 FP8 KV 缓存重试"); continue
''', '''    if kind in ("kv_dtype", "fp8_kernel") and ki + 1 < len(KV_LADDER):
        ki += 1; kv = KV_LADDER[ki]; print(f"→ 这个 KV 缓存 dtype 在当前 GPU 上不可用，改用 {kv} 重试"); continue
    if kind == "other" and kv == "fp8" and CC < 8.9 and ki + 1 < len(KV_LADDER):
        # Ampere 上 FP8 KV 走的是新加的字节解码内核；报了看不出原因的错就最后兜底试一次 BF16 KV
        ki += 1; kv = KV_LADDER[ki]; print(f"→ 失败原因不明，A100 上最后兜底：改用 {kv} KV 重试一次"); continue
''')
    t = sub(t, "常见原因：vLLM nightly 与驱动不匹配、主机内存不足、显存被其它进程占用。",
            "常见原因：vLLM nightly 与驱动不匹配（nightly 是 CUDA 13 构建）、主机内存不足、显存被其它进程占用、Qwen4 在 A100(sm_80) 上的内核尚无实测（官方 day-0 只列 Hopper/Blackwell）。")
    c.source = t
