# Video generation with ComfyUI on a Colab GPU (`deploy_comfyui_video.ipynb`)

[中文](video.zh.md) · [Open in Colab](https://colab.research.google.com/github/caishize/colab-llm-api/blob/main/notebooks/deploy_comfyui_video.ipynb)

> ⚠️ **Status: not yet run on a real GPU.** The whole notebook has been exercised end to end against a fake
> `nvidia-smi` and a fake ComfyUI server (`stack/tests/dryrun_video.py`), and the four ComfyUI graphs were
> validated against the node schemas of a real ComfyUI **v0.47.0** running on CPU (`stack/tests/validate_comfy_graphs.py`).
> Timings below are **estimates from community reports**, not measurements. Character consistency between shots is
> approximate (same character text + fixed seeds), not identity-locked.

## What it does
Shot list (JSON) → for every shot: a photoreal **keyframe** (text-to-image) → a 5 s **image-to-video** clip → all clips
crossfaded with ffmpeg into one 720p MP4 (optional quiet ambient sound bed) → copied to Google Drive.

```
Run all:  ① config → ② mount Drive → ③ write sources → ④ read shot lists, detect GPU, estimate
          → ⑤ install ComfyUI → ⑥ download models → ⑦ start ComfyUI (127.0.0.1 only)
          → ⑧ render this shard (keyframes, then clips) → ⑨ wait for other shards + stitch → ⑩ stop runtime
```

* ComfyUI runs **headless on 127.0.0.1:8188**. The UI is never exposed by default. `EXPOSE_UI = True` starts a
  key-protected reverse proxy (`stack/comfy_proxy.py`) behind a Cloudflare quick tunnel. Every route except `/health`
  needs the key, either as `/?key=…` once (sets an HttpOnly, SameSite=Strict cookie) or as `Authorization: Bearer …`.
  The key is random, stored 0600 on the VM and printed only in your notebook output.
* Every shot is **independent**. Shots are never chained from the previous clip's last frame. Each keyframe comes from
  `character + outfit + scene + style` with a deterministic seed, `sha1(theme seed, theme id, shot id)`. That is what
  makes resume and parallel runtimes safe.
* Results go to Drive as soon as each file is done, with atomic copies (`.part`, then rename). On a re-run, a clip is
  skipped when it already exists and `ffprobe` says it is at least 0.5 s long. A runtime that gets recycled loses
  nothing that was already copied.

## Models (chosen 2026-12-07)
| Role | Model (ComfyUI repackage) | Size | License |
|---|---|---|---|
| Keyframe (T2I) | **Z-Image-Turbo** bf16 + Qwen3-4B text encoder + AE: [Comfy-Org/z_image_turbo](https://huggingface.co/Comfy-Org/z_image_turbo) | 12.3 + 8.0 + 0.3 GB | Apache-2.0 |
| Video (I2V) | **Wan 2.2 I2V A14B** fp8_scaled, high- and low-noise experts: [Comfy-Org/Wan-2.2](https://huggingface.co/Comfy-Org/Wan-2.2) (formerly `Wan_2.2_ComfyUI_Repackaged`) | 2 × 14.3 GB | Apache-2.0 |
| Video text encoder / VAE | umt5_xxl fp8 (6.7 GB), wan_2.1_vae (0.25 GB). The 14B models use the 2.1 VAE | | Apache-2.0 |
| 4-step speed LoRA | LightX2V **260412 rank 64** (high + low): [Kijai/WanVideo_comfy](https://huggingface.co/Kijai/WanVideo_comfy/tree/main/LoRAs/Wan22_Lightx2v). Falls back to Comfy-Org's `lightx2v_4steps_lora_v1` if the download fails | 2 × 0.6 GB | the repo has no license field; the LightX2V originals are Apache-2.0 |

The total download is about 57 GB. Colab's local disk has enough space, and the notebook checks free space first.

Why these models:
* **Z-Image-Turbo for keyframes.** In community comparisons it is the strongest open model for photoreal portraits and
  natural skin, and it tells East-Asian faces apart well. It runs in 8 steps at CFG 1.
  Sources: [smzdm comparison (zh)](https://post.smzdm.com/p/anv7mvw2/),
  [unrealshots](https://www.unrealshots.ai/guide/z-image-vs-krea-2-vs-moss-image),
  [YouTube same-seed test](https://www.youtube.com/watch?v=CkfLso5BbE0),
  [r/StableDiffusion](https://www.reddit.com/r/StableDiffusion/comments/1uiyz2u/krea_2_vs_zimage_turbo/).
  Its known weakness is waxy skin. The fix is **ModelSamplingAuraFlow shift 2**, which this notebook uses
  ([robertcreative](https://www.robertcreative.com/blog/z-image-turbo-realistic-skin)). Krea 2 has a nicer film look
  but restricts commercial use above a revenue threshold, so it is not the default.
* **Wan 2.2 I2V 14B + LightX2V 4-step** is the best open image-to-video setup that fits 24 GB. The settings are fp8,
  832×480, 81 frames (5 s at 16 fps), 2 high + 2 low steps, CFG 1, euler/simple, shift 5.
  At these settings it takes about 2 min per clip on an RTX 3090 Ti with a 16.5 GB peak
  ([samefacekit](https://samefacekit.tech/blog/wan-2-2-image-to-video-settings-24gb/); the step split also matches the
  [FlixML docs](https://flixml.com/docs/workflows/wan22_i2v/)). The v1 LightX2V LoRA tends toward slow motion, and the
  260412 LoRA moves more freely ([genvidkit](https://www.genvidkit.com/blog/wan-2-2-lightx2v-lora),
  [sakasaai](https://sakasaai.com/comfy-wan_lightx2v-vs-260412-rank64/),
  [wanx-troopers](https://wanx-troopers.github.io/loras/part-01.html)).
* **Not chosen, documented as alternatives:**
  * [Wan 2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) is the low-VRAM option, but faces and hands look
    clearly worse.
  * LTX-2.5 wants 32 GB+ and uses the LTX community license.
  * [HunyuanVideo 1.5](https://huggingface.co/tencent/HunyuanVideo-1.5) has territory restrictions in its license.

## Per-GPU defaults and estimates (community data, **not measured**)
| GPU | Render size | Est. per 5 s clip | Notes |
|---|---|---|---|
| **L4 24 GB (preferred)** | 832×480, upscaled to 1280×720 at stitch | ~4 min | 720p is ~10 min/clip (`RESOLUTION="720p"`) |
| T4 16 GB (fallback) | 832×480 | ~15 min | sm_75 has no bf16/fp8, so weights are cast to fp16. **Needs High-RAM** |
| A100 40/80 GB | 1280×720 | ~5 / ~4.5 min | |
| H100 / G4 | 1280×720 | ~2.5 / ~3 min | |

Where these numbers come from: Wan 2.2 I2V 14B Q4 + LightX2V on Google Cloud took **40 s/step on an L4 at 480×832,
2:14/step on an L4 at 720×1280, and 3:15/step on a T4**
([r/comfyui](https://www.reddit.com/r/comfyui/comments/1naocxi/wan_22_speed_on_16_vs_26gb_vram/)). With 4 steps, plus
model swaps, VAE decode and the keyframe, that comes to about 4 min per clip on an L4. Setup (pip and the 57 GB download)
takes about 20 min. The notebook prints its own estimate in cell ④.

Host RAM: the notebook renders all keyframes first, then calls ComfyUI `/free`, then renders the clips, so the two model
sets are never in RAM together. Pick **High-RAM** anyway. Cell ④ warns when the runtime has less than 40 GiB.

## Built-in themes (`stack/video_shotlists/`)
Each theme has 26 shots × 5 s, about 119 s after 0.5 s crossfades, plus a 4-shot preview of about 19 s. The woman is
the same in every theme: Chinese, early 20s, classical Eastern features, natural light makeup, unretouched skin with
pores, natural relaxed hands. The clothing is modest and the content is tasteful and non-sexual.

| id | Theme | Outfit | Preview shots |
|---|---|---|---|
| `modern_city` | 上海的一天 / a day in Shanghai | cream knit sweater, jeans | s02 s05 s09 s21 |
| `jiangnan_watertown` | 江南水乡（汉服风）/ Jiangnan water town | celadon Ming-style hanfu-inspired jacket, white mamian skirt | s01 s04 s08 s15 |
| `teahouse_bookstore` | 书店与茶馆 / bookstore and teahouse | indigo linen qipao-inspired dress, beige cardigan | s03 s07 s14 s22 |
| `mountain_lake` | 西湖与桂林 / West Lake and Guilin | white linen shirt, sage skirt, straw hat | s02 s06 s12 s19 |

The negative prompt is Wan's standard Chinese negative plus 塑料感皮肤, 蜡像感, 过度磨皮, 浓妆, 网红脸, 大眼特效,
五官变形, 人物身份变化, 换脸, 慢动作, 卡通, CG感, 水印 and similar. Note: **at CFG 1 a negative prompt has no effect.**
Set `CFG_HIGH = 2.0` to apply it in the high-noise stage, which is about 1.5–2× slower in that stage. Z-Image always
runs at CFG 1, so realism there comes from the positive prompt.

## Shot-list format
```json
{
  "id": "my_theme",                  // letters, digits, - or _ (becomes a folder name)
  "seed": 101,                        // base seed; per-shot seeds are derived from it
  "character": "A 24-year-old Chinese woman, ...",   // identical for every shot = consistency
  "outfit": "a cream knit sweater and light jeans",   // optional; a shot may override it with "outfit"
  "style": "Candid photograph, 50mm, true-to-life skin with fine pores, ...",
  "motion_style": "Realistic natural motion at normal speed, ...",
  "negative": "...",
  "preview": ["s02", "s05", "s09", "s21"],            // optional; default = first 4 shots
  "shots": [
    {"id": "s01", "seconds": 5,
     "scene": "She walks along the Bund at golden hour, medium shot",   // keyframe prompt
     "motion": "She walks toward camera and smiles, camera tracks back"},  // video prompt
    {"id": "s02", "init_image": "/content/my_photo.png", "motion": "..."}   // use your own keyframe
  ]
}
```
`seconds` can be 1–6 (frames = 4k+1 at 16 fps). A shot needs `scene` or `init_image`, and always needs `motion`.
A shot-level `"seed"` pins its keyframe seed. To use your own list, set `SHOT_LIST = "/content/drive/MyDrive/....json"`
or a URL. It replaces `THEMES`.

## Workflow: stage A (preview) → stage B (full)
1. **Stage A:** `STAGE = "preview"` with all four themes, which is 16 clips (about 19 s per theme). Watch
   `MyDrive/colab-llm-api/video/preview-v1/<theme>/preview_final.mp4` and pick the best 1–2 themes.
2. **Stage B:** `STAGE = "full"` with `THEMES = ["<best>"]` (or two themes), which is 26 clips per theme (about 2 min).
   Shots that were already in the preview are regenerated with the same seeds, so they look the same.
3. Want different takes? Change `RUN_ID` (for example `"full-v2"`) or the theme `seed`. The same `RUN_ID` resumes.

## Parallel runtimes (shards)
Open the notebook in N Colab tabs (N runtimes, each with its own GPU) and give each tab the same config, except for
`SHARD_INDEX`. Jobs are split round-robin: job k goes to shard `k % N`. Every shard writes into the same Drive folder,
`MyDrive/colab-llm-api/video/<RUN_ID>/`, and skips clips that exist, so shards are independent and can be re-run in
any order. With `MODE = "all"`, **only shard 0** waits for the others (up to `STITCH_WAIT_MIN`) and stitches. The
other shards stop after rendering.

You can also render with `MODE = "render"` on GPU tabs and stitch later with `MODE = "stitch"` on a cheap **CPU**
runtime. Stitch waits for and verifies every clip, and if clips are still missing it names them.

Estimated wall time, setup included (L4, 480p, about 4 min per clip, not measured):

| Job | Clips | 1 × L4 | 2 × L4 | 3 × L4 | 4 × L4 |
|---|---|---|---|---|---|
| Stage A: preview, 4 themes | 16 | ~84 min | ~52 min | ~44 min | ~36 min |
| Stage B: full, 1 theme | 26 | ~124 min | ~72 min | ~56 min | ~48 min |
| Stage B: full, 2 themes | 52 | ~228 min | ~124 min | ~92 min | ~72 min |

On a T4 the times are about 3× longer (preview: ~260 / 140 / 110 / 80 min).

**Exact per-tab config**, for example stage A on 4 L4s (only these lines differ from the defaults):
```python
# tab 1                      # tab 2                      # tab 3                      # tab 4
STAGE = "preview"            STAGE = "preview"            STAGE = "preview"            STAGE = "preview"
RUN_ID = "preview-v1"        RUN_ID = "preview-v1"        RUN_ID = "preview-v1"        RUN_ID = "preview-v1"
SHARD_INDEX, SHARD_COUNT = 0, 4   # 1, 4                  # 2, 4                       # 3, 4
```
Stage B on 2 L4s for one theme:
```python
STAGE = "full"; THEMES = ["jiangnan_watertown"]; RUN_ID = "full-v1"
SHARD_INDEX, SHARD_COUNT = 0, 2      # second tab: 1, 2
```
Colab may not give you several GPU runtimes at once. Shards that can't start can run later in the same tab, one after
another: just run them with the same `RUN_ID`.

## How to tell it is done, and where the files are
* A rendering shard prints `✅ 本分片渲染完成 / shard i/N rendered in … min`.
* The stitching runtime prints `✅ 全部完成 / ALL DONE` followed by one path per theme.
* **Drive:** `MyDrive/colab-llm-api/video/<RUN_ID>/<theme>/<stage>_final.mp4`, with clips under `<theme>/clips/` and
  keyframes under `<theme>/keyframes/`. Progress is in `<RUN_ID>/progress/<stage>_shard{i}of{N}.json`.
* **Local copy:** `/content/output/<theme>_<stage>_final.mp4`, plus `/content/output/final.mp4` when there is only one theme.
* Output is H.264, 1280×720, 24 fps, with 0.5 s crossfades, and silent unless `AUDIO = "ambient"`. Then run the last
  cell with `STOP_NOW = True` to release the GPU.

## Limitations / what still needs a real-GPU check
* No real GPU run yet, so real speed, VRAM/RAM peaks and image quality are all unverified. The T4 path (fp16 cast of
  fp8 weights) is the most likely to need tuning.
* Identity consistency is approximate. The same text, fixed seeds and Z-Image's low seed variance give "the same kind
  of woman", not a locked identity. A face LoRA, or `init_image` keyframes you pick yourself, would be needed for that.
* Wan clips are 16 fps and 5 s each. The stitch step upsamples to 24 fps by frame repetition (no interpolation).
* Hands and fast motion can still break. Prompts favour calm, natural motion.
* The ambient audio is plain filtered noise: no music and no voice.
* Colab can recycle runtimes. Everything finished so far is on Drive, so just re-run the same config.
