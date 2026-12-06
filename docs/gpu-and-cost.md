# GPU 选择与计算单元（CU）成本

> 以下费率来自社区反馈，**仅供估算**，Google 没有公布官方数字且会调整。以 Colab 的资源/用量面板为准。

| GPU | 约每小时 CU | 全套（LLM+向量+重排+ASR+TTS） | 备注 |
|---|---|---|---|
| H100 80GB | ~18 | ✅ `deploy_stack_h100`（未在真卡测过） | 最快；有 FP8 硬件、NVFP4 KV |
| G4 96GB (RTX PRO 6000) | ~10 | ✅ 同上（余量最大） | 新机型，库存因账号/时段而异 |
| A100 80GB | ~7–9 | ✅ `deploy_stack_a100`（已实测） | 无 FP8 硬件，走 Marlin 仅权重 FP8；KV 用 FP8 |
| A100 40GB | ~5–7 | ❌（Qwen4） | Qwen4 FP8 权重就要 ~37GiB，旧版 Notebook 检测到会直接停下；`deploy_configurable` 改用 Qwen3-30B-A3B（见 [config.zh.md](config.zh.md)） |
| L4 24GB / T4 16GB | ~1.5–2 | ❌（Qwen4） | `deploy_configurable` 自动用 Qwen3-8B（L4 FP8 / T4 AWQ）等小模型（未真机验证） |

## 估算
- 全套部署（安装 + 下载 + 加载）约 45–80 分钟，这段时间同样计费。A100 上整个会话（含 1 小时使用）约 15–20 CU，H100 约 30–40 CU。
- 空闲的已分配运行时**也在扣**。用完运行清理 Cell。
- 计算单元通常按月发放、有有效期；Pro/Pro+ 的会话还有单次时长上限（通常 ≤24 小时），到时间运行时会被回收，隧道地址和 Key 随之失效。

## 分配失败怎么办
H100 / G4 / A100 都可能报 `CreateAssignment` HTTP 400 `Precondition check failed`（`AssignFailure`；Colab 界面里有时只显示「无法连接到 GPU」，运行时对话框还可能提示 *“Not seeing the GPUs you'd expect? Check your recurrence date”*）。这**不一定是计算单元耗尽**：一次真实遭遇里 CU 余额充足（数千），G4、H100、A100 在多轮重试中都被拒绝，L4/T4 则正常。
可能的原因（**都是推测，Google 没有公开说明**）：高端 GPU 有按计费周期（recurrence date）重置的额度、账号级限制，或者当时库存不足。先在 Colab 里确认余额和是否有警告横幅。

1. 换时段重试，或「断开并删除运行时」后重新选。
2. 回退到 **A100 80GB**（`deploy_stack_a100`）。
3. 分到 A100 时先看 ② 的输出：显存要 ≈80GB；40GB 就断开重连（或改用 `deploy_configurable` 的 `decision-auto` / `rag-mid`）。
4. 实在没有就等，不要为了拿卡选更大的方案；也不要高频地反复创建/删除运行时（可能触发更严格的限制）。
5. L4（24GB）/ T4（16GB）装不下 Qwen4-35B-A3B-FP8（权重约 37GiB），请用 `deploy_configurable.ipynb`（`decision-auto` / `rag-small` / `voice` 等预设会自动选小模型）。
