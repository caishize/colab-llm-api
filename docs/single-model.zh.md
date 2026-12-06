# Qwen4-35B-A3B on Colab（vLLM + OpenAI 兼容 API + Cloudflare 隧道）

文件：`notebooks/deploy_single_qwen4.ipynb`（由 `tools/build_single_model_notebook.py` 生成，已用 nbformat 校验）。

> ⚠️ 这是更早的「只部署一个大模型」方案：针对 G4 96GB + BF16 权重编写，**没有在真卡上实测过**，并且启动参数硬编码了 NVFP4 KV / indexer fp8，**在 A100 上不能直接跑**。
> 在 A100 80GB 上只部署决策大模型，请用 [`deploy_llm_a100.ipynb`](llm-a100.zh.md)。想要完整服务（向量/重排/语音）并且已实测，请用 `deploy_stack_a100`，见 [stack-guide.zh.md](stack-guide.zh.md) 和 [a100.zh.md](a100.zh.md)。

## 一、上传 / 打开
1. 打开 <https://colab.research.google.com> → **文件 (File) → 上传笔记本 (Upload notebook)** → 选择 `deploy_single_qwen4.ipynb`。
   （权重只会下载到 Colab 的本地盘 `/content`，不会写入 Google Drive。）
2. **更改运行时类型**：菜单 *代码执行程序 (Runtime) → 更改运行时类型 (Change runtime type)*
   - 硬件加速器选 **G4 (RTX PRO 6000, 96GB)** ← 首选；**不要选 H100**（这个方案的 BF16 权重 80GB 放不下，且 CU 消耗快；Notebook 默认检测到 H100 会终止，`ALLOW_H100=True` 可放开，但要改用 FP8 分支）。
   - G4 暂时没有时：选 **L4**（实验性，见下文「已知限制」）。
   - 如果有「高 RAM」选项请打开：BF16 的 N-gram 表（~41GB）要放在主机内存里，主机内存需 ≥ ~50GB。
3. （可选）左侧 🔑「密钥」里添加名为 `HF_TOKEN` 的 secret 并授权给本 Notebook；这些仓库都是公开的，不填也能下载。
4. *代码执行程序 → 全部运行 (Run all)*。

## 二、各步骤耗时（大致）
| 步骤 | 说明 | 耗时 |
|---|---|---|
| ② 硬件校验 | nvidia-smi、显存/内存/磁盘检查，自动选分支 | 几秒 |
| ③ 安装 vLLM | 独立 venv（/content/vllm-venv），装 vLLM nightly + hf_transfer | 3–8 分钟 |
| ④ cloudflared | 下载二进制 | 几秒 |
| ⑤ 下载权重 | 到 `/content/models`（本地 SSD），BF16 ≈ 114GB | 10–30 分钟 |
| ⑥ 启动 vLLM | 加载权重+编译/捕获 CUDA graph，最长等 15 分钟 | 3–15 分钟 |
| ⑦⑧ 隧道与验收 | 公网地址、401 校验、流式测速 | 1–3 分钟 |

## 三、结果在哪里看
- **⑨ 交付信息 Cell 的输出**：`Base URL`（`https://xxxx.trycloudflare.com/v1`）、`API Key`（`clk-...`）、`Model Name`（`qwen4-35b-a3b`），以及可直接复制的 Python OpenAI SDK / curl 示例。
- **⑧ 验收 Cell 的输出**：`/v1/models`、无 Key 返回 401、非流式/流式（TTFT、tokens/s）、工具调用测试。
- 日志文件（Colab 左侧文件面板）：`/content/qwen4/vllm.log`、`/content/qwen4/tunnel.log`、状态 `/content/qwen4/state.json`。
- **⑩ 保活 Cell** 每 60 秒打印 vLLM/隧道状态和 GPU 显存。它会一直运行，所以 Run all 不会走到后面的清理 Cell（这是设计）。

本地调用示例：
```python
from openai import OpenAI
client = OpenAI(base_url="https://<子域名>.trycloudflare.com/v1", api_key="clk-...")
r = client.chat.completions.create(model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "你好"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}})
print(r.choices[0].message.content)
```
Qwen4 默认开启思考（`reasoning_effort` 可选 `xhigh/high/low`，`enable_thinking: false` 关闭）；思考内容在 `message.reasoning`（或 `reasoning_content`）字段。推荐采样：思考模式 `temperature=1.0, top_p=0.95, top_k=20`；非思考 `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`。

## 四、如何停止并断开 Colab（防止空闲继续扣 Compute Units）
1. 中断保活 Cell（■ 按钮）。
2. 滚动到最底部的 **「⑪ 停止与清理」** Cell，把 `STOP_NOW = False` 改成 `STOP_NOW = True`，单独运行它：
   杀掉 vLLM + 网关 + cloudflared → 释放 GPU → `runtime.unassign()` 自动断开并删除运行时。
3. 兜底：菜单 *代码执行程序 → 断开连接并删除运行时*，或在 <https://colab.research.google.com> 的 *管理会话* 里终止。
> 直接关浏览器标签页**不会**立刻释放运行时，仍会持续计费，务必做第 2 或第 3 步。

## 五、安全说明
- vLLM 只监听 `127.0.0.1:8001`；经隧道公开的是 `stack/gateway.py` 网关（⑥b，监听 8000），除 `/health`（只返回状态）外**所有**路由不带 Key 都是 401；验收 Cell 会实测 `/v1/*`、`/invocations`、`/tokenize`、`/metrics` 等的「无 Key / 错 Key → 401」，不通过则报错。
- 为什么不直接用 vLLM 的 `--api-key`：它只保护 `/v1`、`/v2`、`/inference`、`/cohere` 前缀，`/invocations`（等同 `/v1` 的推理）、`/tokenize`、`/metrics` 等路由在设了 Key 之后仍然**无需认证**（见 vLLM 安全文档 “API Key Authentication Limitations”）。本 Notebook 的早期版本直接把 vLLM 经隧道公开，存在这个问题，已改为网关方案。
- trycloudflare 域名每次启动都会变；不要公开分享 API Key。

## 六、已知限制与注意事项（务必阅读）
1. **BF16 体积**：`Qwen/Qwen4-35B-A3B` 仓库 ≈ **113.7GB**（不是 70GB）：35B MoE + 20B N-gram 嵌入表 + 2B MTP。GPU 常驻 ≈ 72.7GB，N-gram 表（BF16 ≈ 41GB）由 vLLM 放在**主机内存**。G4 96GB × 0.90 ≈ 86GB，扣掉权重后还剩约 13GB 给激活/CUDA graph/KV。Qwen4 的 KV 是原生 NVFP4（1M 上下文约 8GiB），所以 65536 上下文的 KV 很小，显存是够的。
2. **vLLM 版本**：PyPI 稳定版 0.34.0 **不含** `qwen4` tool/reasoning parser；官方给的是 Docker 镜像 `vllm/vllm-openai:qwen4`，Colab 不支持 Docker，因此 Notebook 装 **nightly（main，≥0.35.0rc1，CUDA 13 构建）**。若 Colab 驱动不支持 CUDA 13，安装/启动会失败（Notebook 会提示）。nightly 会变动，想固定可在配置里填 `VLLM_WHEEL_URL`（某个 commit 的轮子）。
3. **RTX PRO 6000（SM120）** 在 vLLM 官方 recipe 里标注为 *supported*（不是 *verified*，verified 的是 B300/GB200/H200 等）。首次启动可能较慢或需调参；日志在 `vllm.log`。
4. **24GB (L4) 降级分支是实验性的**：官方只有 BF16/FP8（40GB 以上）。社区 INT4 版（默认 `Avesed/Qwen4-35B-A3B-INT4-W4A16`，compressed-tensors，作者用 vllm qwen4 镜像测过）GPU 常驻权重仍约 22–24GB，L4 只有 24GB，Notebook 默认加了 `--cpu-offload-gb 6`、关闭 MTP、上下文 16384，仍可能 OOM 或很慢；L4 主机内存也偏小（该版 N-gram 表要 ~35GB 主机内存）。这一分支**未实际验证**。如 G4 拿不到，更稳的是用 48GB+ 显存机型 + `FORCE_BRANCH="fp8"`（官方 FP8，GPU ≈ 39.7GB）。
5. **G4 可用性**：G4 属于 Colab 较新的 GPU 类型，是否可选取决于你的账号/订阅和当时库存；没有时 Colab 不会自动换卡，需手动改运行时类型。
6. **磁盘/内存**：BF16 需要本地盘 ≥ ~130GB、主机内存 ≥ ~50GB；Notebook 下载前会检查，不满足会明确报错（可改用 `FORCE_BRANCH="fp8"`：仓库 ≈ 60GB）。
7. **hf_transfer**：已按要求安装并设置 `HF_HUB_ENABLE_HF_TRANSFER=1`；新版 huggingface_hub 默认走 hf_xet，同时设置了 `HF_XET_HIGH_PERFORMANCE=1`，两者择优即可。
8. **Colab 使用条款**：Colab 可能限制/终止长时间的隧道/代理类用途或空闲会话；Compute Units 用完或会话到上限（Pro/Premium 通常 ≤24 小时）时运行时会被回收，服务和公网地址随之失效。
