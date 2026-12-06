# 用 Colab GPU + ComfyUI 生成视频（`deploy_comfyui_video.ipynb`）

[English](video.md) · [在 Colab 打开](https://colab.research.google.com/github/caishize/colab-llm-api/blob/main/notebooks/deploy_comfyui_video.ipynb)

> ⚠️ **状态：还没在真 GPU 上跑过。** 整个 Notebook 只用假 `nvidia-smi` + 假 ComfyUI 完整演练过（`stack/tests/dryrun_video.py`），
> 4 个 ComfyUI 工作流图在真实 ComfyUI **v0.47.0**（CPU）上做过节点/参数校验（`stack/tests/validate_comfy_graphs.py`）。
> 下面的耗时都是**根据社区数据估算的，不是实测**。镜头之间的人物一致性靠同一段人物描述 + 固定种子，**接近但不保证是同一个人**。

## 它做什么
分镜表（JSON）→ 每个镜头先文生图出一张写实**关键帧** → 图生视频出 5 秒**片段** → ffmpeg 交叉淡化拼成一条 720p MP4（可选很轻的环境底噪）→ 复制到 Google Drive。

```
全部运行：① 配置 → ② 挂载 Drive → ③ 写入源码 → ④ 读分镜表、识别 GPU、估算时间
         → ⑤ 安装 ComfyUI → ⑥ 下载模型 → ⑦ 启动 ComfyUI（只监听 127.0.0.1）
         → ⑧ 渲染本分片（先全部关键帧，再全部片段）→ ⑨ 等其它分片 + 拼接 → ⑩ 停止运行时
```

* ComfyUI **无界面运行在 127.0.0.1:8188**，默认**不对外开放界面**。
  * 设 `EXPOSE_UI = True` 才会启动带 Key 的反向代理（`stack/comfy_proxy.py`），并开一条 Cloudflare 临时隧道。
  * 除 `/health` 外所有路径都要 Key：打开一次 `/?key=…`（会写入 HttpOnly、SameSite=Strict 的 Cookie），或在请求头里带 `Authorization: Bearer …`。
  * Key 随机生成，以 0600 权限存在虚拟机上，只打印在你自己的 Notebook 输出里。
* **每个镜头互相独立**，不用上一段的最后一帧接下一段。关键帧由「人物 + 服装 + 场景 + 风格」生成，种子是确定的（`sha1(主题种子, 主题 id, 镜头 id)`），所以断点续跑和多运行时并行都安全。
* 每个文件做完就原子地复制到 Drive（先写 `.part` 再改名）。
  * 重跑时，片段已存在且 `ffprobe` 读出的时长 ≥0.5 秒就跳过。
  * 运行时被回收时，已复制到 Drive 的部分不会丢。

## 模型（2026-12-07 选定）
| 用途 | 模型（ComfyUI 打包版） | 大小 | 许可 |
|---|---|---|---|
| 关键帧（文生图） | **Z-Image-Turbo** bf16 + Qwen3-4B 文本编码器 + AE：[Comfy-Org/z_image_turbo](https://huggingface.co/Comfy-Org/z_image_turbo) | 12.3 + 8.0 + 0.3 GB | Apache-2.0 |
| 视频（图生视频） | **Wan 2.2 I2V A14B** fp8_scaled，高噪声 + 低噪声两个专家：[Comfy-Org/Wan-2.2](https://huggingface.co/Comfy-Org/Wan-2.2)（原名 `Wan_2.2_ComfyUI_Repackaged`） | 2 × 14.3 GB | Apache-2.0 |
| 视频文本编码器 / VAE | umt5_xxl fp8（6.7 GB）、wan_2.1_vae（0.25 GB）；14B 用 2.1 的 VAE | | Apache-2.0 |
| 4 步加速 LoRA | LightX2V **260412 rank64**（高 + 低）：[Kijai/WanVideo_comfy](https://huggingface.co/Kijai/WanVideo_comfy/tree/main/LoRAs/Wan22_Lightx2v)；下载失败时自动改用 Comfy-Org 的 `lightx2v_4steps_lora_v1` | 2 × 0.6 GB | 仓库没标许可，LightX2V 原版是 Apache-2.0 |

合计约 57 GB 下载。Colab 本地盘放得下，Notebook 下载前会先检查剩余空间。

为什么选这些：
* **关键帧用 Z-Image-Turbo**：社区对比里，它是写实人像和自然肤质最强的开源模型，东亚面孔区分得好，8 步、CFG 1。
  * 来源：[什么值得买对比](https://post.smzdm.com/p/anv7mvw2/)、[unrealshots](https://www.unrealshots.ai/guide/z-image-vs-krea-2-vs-moss-image)、[同种子对比视频](https://www.youtube.com/watch?v=CkfLso5BbE0)、[r/StableDiffusion](https://www.reddit.com/r/StableDiffusion/comments/1uiyz2u/krea_2_vs_zimage_turbo/)。
  * 已知问题是皮肤容易发蜡。解决办法是 **ModelSamplingAuraFlow shift=2**，本 Notebook 已采用（[robertcreative](https://www.robertcreative.com/blog/z-image-turbo-realistic-skin)）。
  * Krea 2 电影感更好，但许可证限制营收超过一定门槛后的商用，所以不作默认。
* **视频用 Wan 2.2 I2V 14B + LightX2V 4 步**：这是 24 GB 显存能跑的最好的开源图生视频方案。
  * 参数：fp8、832×480、81 帧（16fps 下 5 秒）、高噪声 2 步 + 低噪声 2 步、CFG 1、euler/simple、shift 5。
  * 这组参数在 RTX 3090 Ti 上约 2 分钟一段，显存峰值约 16.5 GB（[samefacekit](https://samefacekit.tech/blog/wan-2-2-image-to-video-settings-24gb/)；步数划分也和 [FlixML 文档](https://flixml.com/docs/workflows/wan22_i2v/)一致）。
  * 旧版 v1 LoRA 容易偏慢动作，260412 版动作更自由（[genvidkit](https://www.genvidkit.com/blog/wan-2-2-lightx2v-lora)、[sakasaai](https://sakasaai.com/comfy-wan_lightx2v-vs-260412-rank64/)、[wanx-troopers](https://wanx-troopers.github.io/loras/part-01.html)）。
* **没选，只作为备选写在这里：**
  * [Wan 2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)：显存要求低，但脸和手明显差一档。
  * LTX-2.5：要 32 GB 以上显存，用的是 LTX 社区许可。
  * [HunyuanVideo 1.5](https://huggingface.co/tencent/HunyuanVideo-1.5)：许可有地区限制。

## 各 GPU 默认值和估算（社区数据，**未实测**）
| GPU | 渲染尺寸 | 每段 5 秒约 | 说明 |
|---|---|---|---|
| **L4 24 GB（首选）** | 832×480，拼接时放大到 1280×720 | ~4 分钟 | 720p 约 10 分钟一段（设 `RESOLUTION="720p"`） |
| T4 16 GB（备选） | 832×480 | ~15 分钟 | sm_75 不支持 bf16/fp8，权重转成 fp16 跑；**必须开高 RAM** |
| A100 40/80 GB | 1280×720 | ~5 / ~4.5 分钟 | |
| H100 / G4 | 1280×720 | ~2.5 / ~3 分钟 | |

估算依据：在 Google Cloud 上，Wan 2.2 I2V 14B Q4 + LightX2V 每步耗时如下（[r/comfyui](https://www.reddit.com/r/comfyui/comments/1naocxi/wan_22_speed_on_16_vs_26gb_vram/)）：
* L4，480×832：40 秒/步
* L4，720×1280：2 分 14 秒/步
* T4：3 分 15 秒/步

4 步加上模型切换、VAE 解码和关键帧，L4 约 4 分钟一段。安装（pip + 57 GB 下载）约 20 分钟。Notebook 在 ④ 会打印自己的估算。

主机内存：Notebook 先渲染全部关键帧，再调 ComfyUI 的 `/free`，然后渲染片段，两套模型不会同时占内存。但还是建议选**高 RAM**，内存小于 40 GiB 时 ④ 会提示。

## 内置主题（`stack/video_shotlists/`）
* 每个主题 26 镜 × 5 秒，算上 0.5 秒交叉淡化约 119 秒；另有 4 镜的预览版，约 19 秒。
* 女主角在所有主题里都一样：中国女性，二十出头，古典东方五官，自然淡妆，皮肤真实不磨皮、有毛孔，手部自然放松。
* 服装得体，内容健康、不涉及性感暗示。

| id | 主题 | 服装 | 预览镜头 |
|---|---|---|---|
| `modern_city` | 上海的一天 | 米白针织毛衣 + 牛仔裤 | s02 s05 s09 s21 |
| `jiangnan_watertown` | 江南水乡（汉服风） | 青瓷色明制汉服风短袄 + 白色马面裙 | s01 s04 s08 s15 |
| `teahouse_bookstore` | 书店与茶馆 | 靛蓝亚麻改良旗袍风连衣裙 + 米色开衫 | s03 s07 s14 s22 |
| `mountain_lake` | 西湖与桂林 | 白色亚麻衬衫 + 灰绿长裙 + 草帽 | s02 s06 s12 s19 |

负面提示词用 Wan 官方的中文负面词，再加上塑料感皮肤、蜡像感、过度磨皮、浓妆、网红脸、大眼特效、五官变形、人物身份变化、换脸、慢动作、卡通、CG感、水印等。

注意：**CFG 为 1 时负面提示词不起作用。**
* 设 `CFG_HIGH = 2.0` 可让它在高噪声阶段生效，但这一阶段会慢 1.5–2 倍。
* Z-Image 始终是 CFG 1，写实感全靠正面描述。

## 分镜表格式
```json
{
  "id": "my_theme",                  // 只用字母、数字、- 或 _（会变成文件夹名）
  "seed": 101,                        // 基础种子，每个镜头的种子由它推出
  "character": "A 24-year-old Chinese woman, ...",   // 所有镜头完全相同 = 一致性
  "outfit": "a cream knit sweater and light jeans",   // 可选；单个镜头可以用 "outfit" 覆盖
  "style": "Candid photograph, 50mm, true-to-life skin with fine pores, ...",
  "motion_style": "Realistic natural motion at normal speed, ...",
  "negative": "...",
  "preview": ["s02", "s05", "s09", "s21"],            // 可选；默认取前 4 镜
  "shots": [
    {"id": "s01", "seconds": 5,
     "scene": "She walks along the Bund at golden hour, medium shot",   // 关键帧提示词
     "motion": "She walks toward camera and smiles, camera tracks back"},  // 视频提示词
    {"id": "s02", "init_image": "/content/my_photo.png", "motion": "..."}   // 用你自己的关键帧
  ]
}
```
* `seconds` 取 1–6（16fps 下帧数为 4k+1）。
* 每个镜头必须有 `scene` 或 `init_image`，并且必须有 `motion`。
* 镜头里写 `"seed"` 可以固定该镜头的关键帧种子。
* 用自己的分镜表：设 `SHOT_LIST = "/content/drive/MyDrive/....json"` 或填一个 URL，它会替换 `THEMES`。

## 流程：A 阶段（预览）→ B 阶段（完整版）
1. **A 阶段**：`STAGE = "preview"`，四个主题共 16 段，每个主题约 19 秒。看 `MyDrive/colab-llm-api/video/preview-v1/<主题>/preview_final.mp4`，挑出最好的 1–2 个主题。
2. **B 阶段**：`STAGE = "full"`，`THEMES = ["<最好的主题>"]`（或两个），每个主题 26 段，约 2 分钟。预览里出现过的镜头用同样的种子重新生成，画面基本一样。
3. 想换一批效果：改 `RUN_ID`（例如 `"full-v2"`）或改主题的 `seed`。`RUN_ID` 不变就是断点续跑。

## 多运行时并行（分片）
* 在 N 个 Colab 标签页里分别打开这个 Notebook（N 个运行时，各有一张 GPU），配置完全一样，只有 `SHARD_INDEX` 不同。
* 任务轮流分配：第 k 段给分片 `k % N`。
* 所有分片都写到同一个 Drive 目录 `MyDrive/colab-llm-api/video/<RUN_ID>/`，已存在的片段直接跳过，所以各分片互不依赖，按任何顺序重跑都行。
* `MODE = "all"` 时**只有分片 0** 会等其它分片（最多 `STITCH_WAIT_MIN` 分钟）并负责拼接，其它分片渲染完就结束。
* 也可以在 GPU 标签页里用 `MODE = "render"` 只渲染，之后在便宜的 **CPU 运行时**里用 `MODE = "stitch"` 拼接。拼接前会等待并检查所有片段，缺哪个会列出来。

预计总耗时（含安装；L4、480p，约 4 分钟一段，未实测）：

| 任务 | 片段数 | 1 × L4 | 2 × L4 | 3 × L4 | 4 × L4 |
|---|---|---|---|---|---|
| A：预览，4 个主题 | 16 | ~84 分钟 | ~52 分钟 | ~44 分钟 | ~36 分钟 |
| B：完整，1 个主题 | 26 | ~124 分钟 | ~72 分钟 | ~56 分钟 | ~48 分钟 |
| B：完整，2 个主题 | 52 | ~228 分钟 | ~124 分钟 | ~92 分钟 | ~72 分钟 |

T4 大约慢 3 倍（预览：~260 / 140 / 110 / 80 分钟）。

**每个标签页的具体配置**。例如 A 阶段用 4 张 L4（只列和默认值不同的行）：
```python
# 标签页 1                    # 标签页 2                    # 标签页 3                    # 标签页 4
STAGE = "preview"            STAGE = "preview"            STAGE = "preview"            STAGE = "preview"
RUN_ID = "preview-v1"        RUN_ID = "preview-v1"        RUN_ID = "preview-v1"        RUN_ID = "preview-v1"
SHARD_INDEX, SHARD_COUNT = 0, 4   # 1, 4                  # 2, 4                       # 3, 4
```
B 阶段用 2 张 L4 做一个主题：
```python
STAGE = "full"; THEMES = ["jiangnan_watertown"]; RUN_ID = "full-v1"
SHARD_INDEX, SHARD_COUNT = 0, 2      # 第二个标签页：1, 2
```
Colab 不一定能同时给你多个 GPU 运行时。起不来的分片可以之后在同一个标签页里，用同一个 `RUN_ID` 依次跑。

## 怎么算完成、文件在哪
* 渲染分片会打印 `✅ 本分片渲染完成 / shard i/N rendered in … min`。
* 负责拼接的运行时会打印 `✅ 全部完成 / ALL DONE`，后面每个主题一行路径。
* **Drive：** `MyDrive/colab-llm-api/video/<RUN_ID>/<主题>/<stage>_final.mp4`。
  * 片段在 `<主题>/clips/`，关键帧在 `<主题>/keyframes/`。
  * 进度在 `<RUN_ID>/progress/<stage>_shard{i}of{N}.json`。
* **本地副本：** `/content/output/<主题>_<stage>_final.mp4`；只有一个主题时另有 `/content/output/final.mp4`。
* 成片格式：H.264、1280×720、24fps，0.5 秒交叉淡化；默认无声，`AUDIO = "ambient"` 时加环境底噪。
* 完成后在最后一个 Cell 设 `STOP_NOW = True` 并运行，释放 GPU。

## 局限 / 还需要真卡验证的地方
* 还没在真 GPU 上跑过：真实速度、显存和内存峰值、画质都没验证。T4 路径（fp8 权重转 fp16）最可能需要调。
* 人物一致性是近似的：同一段描述、固定种子，加上 Z-Image 换种子时变化本来就小，得到的是「同一类型的女生」，不是锁定的同一个人。要锁定得用人脸 LoRA，或者自己挑好关键帧当 `init_image`。
* Wan 输出 16fps、每段 5 秒，拼接时用重复帧升到 24fps（没有插帧）。
* 手部和快速动作仍可能出错，所以分镜里的动作都比较舒缓自然。
* 环境底噪只是滤波后的噪声，没有音乐和人声。
* Colab 会回收运行时：做完的部分都在 Drive 上，用同样的配置重跑即可。
