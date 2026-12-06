# 安全须知 / Security notes

## 威胁模型
- 网关通过 Cloudflare **quick tunnel**（`*.trycloudflare.com`）暴露到公网。地址是随机的，但**不是秘密**——任何知道地址的人都能连到网关。唯一的访问控制是网关里那把 API Key。
- 网关对除 `/health` 之外的所有路由校验 `Authorization: Bearer <key>`，缺失或错误一律 `401`。Notebook 的验收步骤会实测 8 条路由 × 不带/错 Key 的 401。
- 各后端（vLLM、TTS、ASR）只监听 `127.0.0.1`，不直接暴露。**不要把 vLLM 直接挂到隧道上再靠 `--api-key` 保护**：`--api-key` 只覆盖 `/v1`、`/v2`、`/inference`、`/cohere` 前缀，`/invocations`、`/tokenize`、`/metrics` 等仍然免认证。本仓库所有 Notebook 都通过网关公开，验收阶段会实测这些路由返回 401。
- Key 用 `secrets.token_urlsafe(32)` 在 Colab 里运行时生成（前缀 `clk-`），写入 `/content/stack/API_KEY.txt`（权限 600），**只会出现在你自己的 Notebook 输出里**。仓库里没有任何 Key。

## 你要做的
1. **不要提交 Key**：`.gitignore` 已忽略 `API_KEY.txt`、`.env`、`*.key`；用环境变量或密钥管理器保存。
2. **带输出的 Notebook 会泄漏 Key**：Colab 的「文件 → 在 GitHub 中保存副本」「共享」默认带上输出。要分享前先 *编辑 → 清除所有输出*。本仓库的 Notebook 无输出，CI 检查这一点。
3. **轮换 Key**：在 Colab 里删除 `/content/stack/API_KEY.txt`，重跑 ⑥ 号 Cell（网关按文件修改时间重新读取）；或停止运行时、开新运行时。怀疑泄漏就直接停止运行时。
4. **用完就停**：运行最后的清理 Cell（`STOP_NOW=True`，调用 `runtime.unassign()`）。停止后隧道和 Key 都失效，也不再消耗计算单元。关浏览器标签页**不会**释放运行时。
5. 不要把这个端点当成生产服务或对第三方开放；不要在请求里发送你不想让 Colab 上的进程看到的数据（模型跑在 Google 的虚拟机里）。
6. 提交代码前自己扫一遍：`gitleaks detect --no-git -s .`（或 trufflehog），以及 `rg -n "clk-[A-Za-z0-9_-]{20,}"`。

## English
The quick-tunnel URL is public; the key is the only protection. Keys are generated at runtime in Colab and only appear in your own notebook output / `/content/stack/API_KEY.txt`. Never commit keys; never share notebook copies saved with outputs; rotate by deleting the key file and re-running cell ⑥ (or start a new runtime); stop the runtime when done.
