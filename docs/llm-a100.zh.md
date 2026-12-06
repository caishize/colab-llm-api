# 在 Colab A100-80GB 上只部署 Qwen4 决策大模型

文件：`notebooks/deploy_llm_a100.ipynb`（`python tools/build_stack_notebook.py --gpu a100 --services llm` 生成；与全家桶共用同一套构建脚本、网关和 A100 适配，只是预设 `SERVICES_SET="llm"`）。

这是把 Colab GPU 变成一个 **OpenAI 兼容聊天接口** 的推荐路径：整张 80GB 显卡都给 `Qwen/Qwen4-35B-A3B-FP8`，优先冲击 131072 上下文（全家桶在显存比例 0.57 时 131072 启动失败过，降到了 65536）。向量、重排、语音识别、配音都不会下载或启动。

> 旧的 `deploy_single_qwen4.ipynb` 是更早的 G4 / BF16 方案，硬编码了 NVFP4 KV，**在 A100 上不能直接跑**。请用本 Notebook。

> ⚠️ **验证状态**：本 Notebook 只在「假 GPU 全流程演练」（`stack/tests/dryrun_notebook.py a100-llm`）里跑通过，**还没有在真卡上跑过**。真卡实测过的是全家桶（显存比例 0.57，131072 失败后落到 65536）；LLM-only 的 0.90 显存比例能否稳定起 131072 上下文、Marlin FP8 + FP8 KV 的吞吐，都还没验证。第一次真机运行后请把结果补进 [known-issues.md](known-issues.md)。
> 另外：客户端超时请设在 100 秒以内（Cloudflare 临时隧道限制），长输出用 `stream=true`。

## 用法（不用改配置）

1. 点 README 里的 **Open in Colab**，或打开  
   https://colab.research.google.com/github/caishize/colab-llm-api/blob/main/notebooks/deploy_llm_a100.ipynb
2. 菜单 *代码执行程序 → 更改运行时类型*：硬件选 **A100**（必须是 **80GB**；分到 40GB 时 ② 会直接报错停下），打开**高 RAM**。
3. *代码执行程序 → 全部运行*。
4. 跑完看 **⑬ 交付信息** 的输出：
   - `Base URL :`（`https://xxxx.trycloudflare.com/v1`）
   - `API Key  :`（`clk-…`，只出现在你自己的 Notebook 输出和 Colab 的 `/content/stack/API_KEY.txt`）
   - 下面还有一段可复制的 `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `CHAT_MODEL` 环境变量块（块里的 Key 是占位符 `<COLAB_API_KEY>`，请换成上面打印的真实 Key）。
5. 用完把最底部 `STOP_NOW` 改成 `True` 单独运行（会 `runtime.unassign()`）。关标签页不会停止计费。

对外 model 名：`qwen4-35b-a3b`（思考）和 `qwen4-35b-a3b-fast`（不思考，低延迟）。验收覆盖：不带/错 Key → 401、非流式对话、流式（TTFT）、工具调用。

## 和全家桶的差异

| 项 | 全家桶 `deploy_stack_a100` | 本 Notebook |
|---|---|---|
| 启动的服务 | 大模型 + 向量 + 重排 + 语音识别 + 配音 | 只有大模型 |
| 显存比例 | 0.57（约 45.6GiB） | **0.90（约 72GiB）** |
| 上下文 | 131072 → 65536 → 32768（实测曾在 131072 失败后落到 65536） | 同一条降级链，但余量更大，优先保住 131072 |
| 下载 | 约 88GB | 约 **60GB**（只要 Qwen4-FP8） |
| 耗时 | 约 45–80 分钟 | 约 **30–60 分钟**（少了其它权重和配音环境） |
| A100 适配 | Marlin 仅权重 FP8、KV 用 FP8→BF16、不传 NVFP4 / indexer fp8 | 相同 |

A100 40GB 仍然装不下（权重就要 ~37GiB）。H100/G4 若能分到也可以跑（KV 档位按计算能力自动选）。

若只是暂时不想跑全家桶，也可以打开 `deploy_stack_a100.ipynb`，在 ① 把 `SERVICES_SET` 改成 `"llm"` 再全部运行，效果相同。

A100 的 KV / Marlin 细节、风险说明见 [a100.zh.md](a100.zh.md)。网关、Key、隧道、清理步骤与全家桶相同，见 [stack-guide.zh.md](stack-guide.zh.md)。
