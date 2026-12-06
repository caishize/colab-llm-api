# 模型菜单、显存分配与替换方法

## 默认菜单
| 角色 | 模型 | 大小（权重） | 为什么选它 |
|---|---|---|---|
| LLM | `Qwen/Qwen4-35B-A3B-FP8`（MoE，约 3B 激活；GPU 常驻 ~39.7GB + N-gram 表 ~20.5GB 放主机内存） | 60.2GB | 单卡 80GB 能放下的当前最强开放权重之一；官方带 vLLM 工具调用/思考解析器、MTP 投机解码；中文和工具调用好 |
| 向量 | `Qwen/Qwen3-Embedding-4B`（2560 维，Matryoshka 可截断到 32–2560） | 8.1GB | 多语种、32K 上下文 |
| 重排 | `Qwen/Qwen3-Reranker-4B`（vLLM 官方 `hf-overrides` + 打分模板） | 8.1GB | 与上面的向量配套 |
| 语音识别 | `Qwen/Qwen3-ASR-1.7B`，失败时 `Systran/faster-whisper-large-v3` | 4.7GB / 3.1GB | 中文/中英混合效果好；vLLM 原生 |
| 中文配音 | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512`（固定 commit `074ca6d`） | ~6.4GB | 自然的中文；独立 Python 3.10 venv |

对外还有 `qwen4-35b-a3b-fast`：同一个模型，默认加 `reasoning_effort:"none"` 和官方推荐的非思考采样参数（客户端传了就以客户端为准）。

> 模型名、大小、许可证以各自的 Hugging Face 模型卡为准；这些模型的许可证和本仓库的 Apache-2.0 是两回事。

## 80GB 显存分配（`--gpu-memory-utilization` 是占整卡的比例，各进程独立计算）
| 服务 | 比例 | ≈ GiB |
|---|---|---|
| LLM | 0.56（A100 版 0.57） | 44.6（45.6） |
| 向量 | 0.13 | 10.4 |
| 重排 | 0.13 | 10.4 |
| ASR | 0.08 | 6.4 |
| TTS（最后启动，需 ≥5 GiB 空闲） | — | ~4.5 |
| 合计 | | ≈ 76–77（余量 2.7–3.5） |

- 大模型上下文按 131072 → 65536 → 32768 依次尝试，启动失败自动降级。A100 实测最终是 65536。
- KV 缓存档位：H100/G4 `nvfp4 → fp8 → auto`；A100（sm_80）`fp8 → auto`（NVFP4 KV 和 indexer fp8 需要 sm_89+）。
- 向量/重排显存不够时自动用 `--quantization fp8` 重试；ASR/TTS 失败直接跳过。
- 主机内存建议 ≥64GB（勾「高 RAM」），磁盘需要约 90GB 权重 + ~30GB venv。

## 想换模型
全部在 `tools/build_stack_notebook.py` 顶部的配置里（`LLM_ID`、`EMBED_ID` …、各服务显存比例）。改完重新生成 Notebook 并跑离线测试。换成更大的模型前先算显存：70B 级以上单张 80GB 放不下。
