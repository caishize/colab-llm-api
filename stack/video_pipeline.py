"""Shot list -> ComfyUI -> clips -> one mp4. Stdlib only (runs in Colab and in the offline tests).

Pipeline per shot (every shot is independent, so shards on different Colab runtimes never wait for each other):
  1. keyframe : Z-Image-Turbo text-to-image, prompt = character + outfit + scene + realism style, deterministic seed
                (sha1 of the run seed + theme + shot id), or the shot's own `init_image` if one is given.
  2. clip     : Wan 2.2 I2V A14B (fp8) + lightx2v 4-step LoRAs, image-to-video from that keyframe, 16 fps.
Consistency comes from the identical character text + fixed seeds + Z-Image-Turbo's low seed-to-seed variance, not
from chaining shots, so any shard can (re)render any shot. Identity is close, not guaranteed identical.

Files (OUT = run directory, normally on Google Drive so several runtimes share it):
  OUT/<theme>/keyframes/<shot>.png   OUT/<theme>/clips/<shot>.mp4   OUT/<theme>/<stage>_final.mp4
  OUT/progress/shard<i>of<n>.json    (status per job; a crashed shard is simply run again: finished files are skipped)

CLI (used by the notebook; also handy for a CPU runtime):
  python video_pipeline.py stitch --out DIR --shotlists a.json b.json --stage full [--wait-min 60]
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

FPS = 16                      # Wan 2.2 A14B native frame rate
MAX_SECONDS = 6.0             # 97 frames; longer single clips drift / get slow-mo
DEFAULT_SECONDS = 5.0

# ------------------------------------------------------------------------------------------------ models
# Files ComfyUI loads (HF repo, path in repo, ComfyUI models/ subfolder). Sizes read from the HF API on 2026-12-07.
MODEL_FILES = {
    "zimage_unet": ("Comfy-Org/z_image_turbo", "split_files/diffusion_models/z_image_turbo_bf16.safetensors", "diffusion_models", 12.31),
    "zimage_te": ("Comfy-Org/z_image_turbo", "split_files/text_encoders/qwen_3_4b.safetensors", "text_encoders", 8.04),
    "zimage_vae": ("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors", "vae", 0.34),
    "wan_high": ("Comfy-Org/Wan-2.2", "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "diffusion_models", 14.29),
    "wan_low": ("Comfy-Org/Wan-2.2", "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", "diffusion_models", 14.29),
    "wan_te": ("Comfy-Org/Wan-2.2", "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders", 6.74),
    "wan_vae": ("Comfy-Org/Wan-2.2", "split_files/vae/wan_2.1_vae.safetensors", "vae", 0.25),
    # lightx2v 4-step LoRAs: the 260412 rank-64 release (Kijai repack; more motion than v1), v1 as fallback
    "lora_high": ("Kijai/WanVideo_comfy", "LoRAs/Wan22_Lightx2v/Wan_2_2_I2V_A14B_HIGH_lightx2v_4step_lora_260412_rank_64_fp16.safetensors", "loras", 0.63),
    "lora_low": ("Kijai/WanVideo_comfy", "LoRAs/Wan22_Lightx2v/Wan_2_2_I2V_A14B_LOW_lightx2v_4step_lora_260412_rank_64_fp16.safetensors", "loras", 0.63),
}
LORA_FALLBACK = {
    "lora_high": ("Comfy-Org/Wan-2.2", "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors", "loras", 1.23),
    "lora_low": ("Comfy-Org/Wan-2.2", "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors", "loras", 1.23),
}


def fname(key, files=None):
    return os.path.basename((files or MODEL_FILES)[key][1])


# ------------------------------------------------------------------------------------------------ GPU profiles
# width/height: Wan clip size (multiples of 16); kf_*: Z-Image keyframe size (bigger, same aspect, cropped by Wan).
# sec_per_clip: rough wall time for one 5 s clip (keyframe + I2V + encode), from community numbers, NOT measured here.
PROFILES = {
    "480p": {"width": 832, "height": 480, "kf_width": 1344, "kf_height": 768},
    "720p": {"width": 1280, "height": 720, "kf_width": 1536, "kf_height": 864},
}
GPU_DEFAULTS = {   # label -> (resolution, est. seconds per 5 s clip, note)
    "T4": ("480p", 900, "T4 (sm_75): fp8/bf16 weights are cast to fp16, ~3-4x slower than L4; needs High-RAM"),
    "L4": ("480p", 240, "L4: 480p then upscaled to 720p at stitch time (720p is ~2.5x slower)"),
    "A100-40GB": ("720p", 300, ""),
    "A100-80GB": ("720p", 270, ""),
    "H100": ("720p", 150, ""),
    "G4": ("720p", 170, ""),
}
SEC_PER_CLIP_720P_ON = {"T4": 2400, "L4": 600}


def pick_profile(gpu_label, resolution="auto"):
    res, est, note = GPU_DEFAULTS.get(gpu_label, ("480p", 300, f"unknown GPU {gpu_label!r}: using 480p"))
    if resolution not in ("auto", None, ""):
        if resolution not in PROFILES:
            raise ValueError(f"RESOLUTION must be auto / 480p / 720p, not {resolution!r}")
        if resolution != res:
            est = SEC_PER_CLIP_720P_ON.get(gpu_label, est * 2) if resolution == "720p" else max(60, est // 2)
        res = resolution
    p = dict(PROFILES[res], resolution=res, sec_per_clip=est, note=note, gpu=gpu_label)
    return p


# ------------------------------------------------------------------------------------------------ shot lists
class ShotListError(ValueError):
    pass


REQUIRED_TOP = ("id", "character", "shots")


def load_shotlist(src):
    """src: dict, JSON text, or a path. Returns a normalised dict; raises ShotListError with a readable message."""
    if isinstance(src, dict):
        d = json.loads(json.dumps(src))
    elif isinstance(src, str) and src.lstrip().startswith("{"):
        d = json.loads(src)
    else:
        with open(src, encoding="utf-8") as f:
            d = json.load(f)
    for k in REQUIRED_TOP:
        if not d.get(k):
            raise ShotListError(f"shot list is missing '{k}'")
    tid = str(d["id"])
    if not tid.replace("_", "").replace("-", "").isalnum():
        raise ShotListError(f"shot list id {tid!r}: use letters, digits, '-' or '_' only (it becomes a folder name)")
    d.setdefault("seed", 20261207)
    d.setdefault("outfit", "")
    d.setdefault("style", "")
    d.setdefault("motion_style", "")
    d.setdefault("negative", "")
    seen = set()
    for i, s in enumerate(d["shots"]):
        if not isinstance(s, dict):
            raise ShotListError(f"{tid}: shot #{i + 1} is not an object")
        s.setdefault("id", f"s{i + 1:02d}")
        sid = str(s["id"])
        if sid in seen:
            raise ShotListError(f"{tid}: duplicate shot id {sid!r}")
        seen.add(sid)
        if not s.get("scene") and not s.get("init_image"):
            raise ShotListError(f"{tid}/{sid}: needs 'scene' (keyframe prompt) or 'init_image'")
        if not s.get("motion"):
            raise ShotListError(f"{tid}/{sid}: needs 'motion' (what moves, camera)")
        sec = float(s.get("seconds", DEFAULT_SECONDS))
        if not 1.0 <= sec <= MAX_SECONDS:
            raise ShotListError(f"{tid}/{sid}: seconds must be between 1 and {MAX_SECONDS}, got {sec}")
        s["seconds"] = sec
        s["index"] = i
    pv = d.get("preview") or [s["id"] for s in d["shots"][:4]]
    missing = [p for p in pv if p not in seen]
    if missing:
        raise ShotListError(f"{tid}: preview lists unknown shot ids {missing}")
    d["preview"] = list(pv)
    return d


def stage_shots(sl, stage):
    if stage == "preview":
        keep = set(sl["preview"])
        return [s for s in sl["shots"] if s["id"] in keep]
    if stage == "full":
        return list(sl["shots"])
    raise ShotListError(f"STAGE must be 'preview' or 'full', not {stage!r}")


def jobs_for(shotlists, stage):
    """All (theme, shot) jobs of this stage, in a stable order (theme order, then shot order)."""
    return [(sl, s) for sl in shotlists for s in stage_shots(sl, stage)]


def shard_jobs(jobs, index, count):
    """Round-robin split: shard i gets jobs i, i+n, i+2n, ... (balanced, and stable when re-run)."""
    if count < 1 or not 0 <= index < count:
        raise ValueError(f"need 0 <= SHARD_INDEX < SHARD_COUNT, got {index} / {count}")
    return [j for k, j in enumerate(jobs) if k % count == index]


def shot_seed(sl, shot, salt="kf"):
    if "seed" in shot and salt == "kf":
        return int(shot["seed"])
    h = hashlib.sha1(f"{sl['seed']}:{sl['id']}:{shot['id']}:{salt}".encode()).hexdigest()
    return int(h[:12], 16)   # < 2**48, fine for ComfyUI


def frames_for(seconds, fps=FPS):
    """Wan wants 4k+1 frames."""
    return int(round(seconds * fps / 4.0)) * 4 + 1


def keyframe_prompt(sl, shot):
    """Subject first (Z-Image reads full sentences with a Qwen3 encoder): character, outfit, scene, realism style."""
    outfit = shot.get("outfit", sl.get("outfit", ""))
    parts = [sl["character"].strip().rstrip(".")]
    if outfit:
        parts.append("She wears " + outfit.strip().rstrip("."))
    parts.append(shot["scene"].strip().rstrip("."))
    if sl.get("style"):
        parts.append(sl["style"].strip().rstrip("."))
    return ". ".join(parts) + "."


def motion_prompt(sl, shot):
    p = shot["motion"].strip().rstrip(".")
    if sl.get("motion_style"):
        p += ". " + sl["motion_style"].strip().rstrip(".")
    return p + "."


# ------------------------------------------------------------------------------------------------ ComfyUI graphs (API format)
def keyframe_graph(prompt, seed, width, height, prefix, files=None, shift=2.0, steps=8):
    """Z-Image-Turbo (ComfyUI template image_z_image_turbo): 8 steps, CFG 1, res_multistep. Shift 2 keeps skin
    texture (community test, see docs/video.md). Negative prompts do nothing at CFG 1, so it is zeroed out."""
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": fname("zimage_unet", files), "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": fname("zimage_te", files), "type": "lumina2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": fname("zimage_vae", files)}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": shift}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "seed": seed, "steps": steps, "cfg": 1.0,
                                                  "sampler_name": "res_multistep", "scheduler": "simple",
                                                  "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0], "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": prefix}},
    }


def video_graph(image_name, prompt, negative, seed, width, height, length, prefix, files=None,
                steps=4, split=2, cfg_high=1.0, shift=5.0, lora_strength=1.0):
    """Wan 2.2 I2V A14B (ComfyUI template video_wan2_2_14B_i2v with the 4-step LoRA switch on): high-noise expert
    for steps [0, split), low-noise expert for [split, steps), euler/simple, shift 5. Frames are saved as PNGs and
    encoded by ffmpeg here (no dependency on SaveVideo's options). cfg_high > 1 makes the negative prompt count on
    the high-noise steps (and doubles their cost)."""
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": fname("wan_high", files), "weight_dtype": "default"}},
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": fname("wan_low", files), "weight_dtype": "default"}},
        "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": fname("lora_high", files), "strength_model": lora_strength}},
        "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": fname("lora_low", files), "strength_model": lora_strength}},
        "5": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["3", 0], "shift": shift}},
        "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["4", 0], "shift": shift}},
        "7": {"class_type": "CLIPLoader", "inputs": {"clip_name": fname("wan_te", files), "type": "wan", "device": "default"}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["7", 0]}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["7", 0]}},
        "10": {"class_type": "VAELoader", "inputs": {"vae_name": fname("wan_vae", files)}},
        "11": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "12": {"class_type": "WanImageToVideo", "inputs": {"positive": ["8", 0], "negative": ["9", 0], "vae": ["10", 0],
                                                          "width": width, "height": height, "length": length, "batch_size": 1,
                                                          "start_image": ["11", 0]}},
        "13": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["5", 0], "add_noise": "enable", "noise_seed": seed,
                                                           "steps": steps, "cfg": cfg_high, "sampler_name": "euler", "scheduler": "simple",
                                                           "positive": ["12", 0], "negative": ["12", 1], "latent_image": ["12", 2],
                                                           "start_at_step": 0, "end_at_step": split, "return_with_leftover_noise": "enable"}},
        "14": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["6", 0], "add_noise": "disable", "noise_seed": 0,
                                                           "steps": steps, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
                                                           "positive": ["12", 0], "negative": ["12", 1], "latent_image": ["13", 0],
                                                           "start_at_step": split, "end_at_step": 10000, "return_with_leftover_noise": "disable"}},
        "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["10", 0]}},
        "16": {"class_type": "SaveImage", "inputs": {"images": ["15", 0], "filename_prefix": prefix}},
    }


# ------------------------------------------------------------------------------------------------ ComfyUI HTTP client
class ComfyError(RuntimeError):
    pass


class Comfy:
    def __init__(self, base="http://127.0.0.1:8188", output_dir=None, timeout_s=3600, log=print):
        self.base, self.output_dir, self.timeout_s, self.log = base.rstrip("/"), output_dir, timeout_s, log
        self.client_id = hashlib.sha1(str(time.time()).encode()).hexdigest()[:16]

    def _req(self, path, data=None, method=None, timeout=60):
        body = None
        headers = {}
        if data is not None:
            body = json.dumps(data).encode()
            headers["Content-Type"] = "application/json"
        r = urllib.request.Request(self.base + path, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(r, timeout=timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            raise ComfyError(f"{path}: HTTP {e.code}: {e.read()[:2000].decode(errors='replace')}")
        return json.loads(raw) if raw else {}

    def ready(self):
        try:
            self._req("/system_stats", timeout=5)
            return True
        except Exception:
            return False

    def upload_image(self, path, name):
        boundary = "----clk" + hashlib.sha1(name.encode()).hexdigest()[:16]
        data = open(path, "rb").read()
        parts = [f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
                 "Content-Type: image/png\r\n\r\n".encode() + data + b"\r\n",
                 f"--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n".encode(),
                 f"--{boundary}--\r\n".encode()]
        r = urllib.request.Request(self.base + "/upload/image", data=b"".join(parts),
                                   headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(r, timeout=120) as resp:
            return json.loads(resp.read())["name"]

    def run(self, graph, poll_s=2.0):
        """Queue a graph, wait for it, return the list of output image paths (in ComfyUI's output dir)."""
        res = self._req("/prompt", {"prompt": graph, "client_id": self.client_id})
        if res.get("node_errors"):
            raise ComfyError(f"graph rejected: {json.dumps(res['node_errors'])[:2000]}")
        pid = res["prompt_id"]
        t0 = time.time()
        while time.time() - t0 < self.timeout_s:
            h = self._req(f"/history/{pid}")
            if pid in h:
                st = h[pid].get("status", {})
                if st.get("status_str") == "error":
                    msgs = [m for m in st.get("messages", []) if m[0] == "execution_error"]
                    detail = msgs[0][1] if msgs else st
                    raise ComfyError(f"execution error: {json.dumps(detail)[:3000]}")
                if st.get("completed", True) is not False:
                    files = []
                    for out in h[pid].get("outputs", {}).values():
                        for im in out.get("images", []):
                            files.append(os.path.join(self.output_dir, im.get("subfolder", ""), im["filename"]))
                    if not files:
                        raise ComfyError(f"prompt {pid} finished without images: {json.dumps(h[pid])[:1000]}")
                    return sorted(files)
            time.sleep(poll_s)
        raise ComfyError(f"timed out after {self.timeout_s}s waiting for prompt {pid}")

    def free(self):
        """Unload models from VRAM and RAM (between the Z-Image phase and the Wan phase, so host RAM never holds both)."""
        try:
            self._req("/free", {"unload_models": True, "free_memory": True})
        except Exception as e:
            self.log(f"(free failed, continuing: {e})")


# ------------------------------------------------------------------------------------------------ files / ffmpeg
def atomic_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def ffprobe_duration(path):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                             capture_output=True, text=True, timeout=60).stdout.strip()
        return float(out)
    except Exception:
        return 0.0


def clip_ok(path, min_s=0.5):
    return os.path.exists(path) and os.path.getsize(path) > 1000 and ffprobe_duration(path) >= min_s


def encode_frames(frames, out_mp4, fps=FPS):
    """PNG frames (sorted) -> H.264 mp4 (yuv420p, crf 16)."""
    with tempfile.TemporaryDirectory() as td:
        for i, f in enumerate(frames):
            os.symlink(os.path.abspath(f), os.path.join(td, f"{i:05d}.png"))
        tmp = out_mp4 + ".tmp.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(td, "%05d.png"),
                        "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp],
                       check=True)
        os.replace(tmp, out_mp4)


def theme_dir(out, sl):
    return os.path.join(out, sl["id"])


def clip_path(out, sl, shot):
    return os.path.join(theme_dir(out, sl), "clips", f"{shot['id']}.mp4")


def keyframe_path(out, sl, shot):
    return os.path.join(theme_dir(out, sl), "keyframes", f"{shot['id']}.png")


# ------------------------------------------------------------------------------------------------ render one shard
def render_shard(comfy, shotlists, stage, out, profile, shard_index=0, shard_count=1, files=None,
                 workdir="/tmp/clk-video", log=print, video_opts=None, stop_after=None):
    """Render this shard's jobs. Phase 1 renders all missing keyframes (Z-Image), phase 2 all missing clips (Wan).
    Finished files in `out` are skipped, so re-running after a crash continues where it stopped."""
    os.makedirs(workdir, exist_ok=True)
    jobs = shard_jobs(jobs_for(shotlists, stage), shard_index, shard_count)
    prog_path = os.path.join(out, "progress", f"{stage}_shard{shard_index}of{shard_count}.json")
    prog = {"stage": stage, "shard": shard_index, "count": shard_count, "gpu": profile.get("gpu"),
            "resolution": profile["resolution"], "jobs": {}}

    def save_prog():
        os.makedirs(os.path.dirname(prog_path), exist_ok=True)
        tmp = prog_path + ".part"
        json.dump(prog, open(tmp, "w"), indent=1, ensure_ascii=False)
        os.replace(tmp, prog_path)

    W, H = profile["width"], profile["height"]
    vopts = dict(video_opts or {})
    todo_clips = [(sl, s) for sl, s in jobs if not clip_ok(clip_path(out, sl, s))]
    log(f"[shard {shard_index + 1}/{shard_count}] {len(jobs)} shots in this shard, {len(jobs) - len(todo_clips)} already done, "
        f"{len(todo_clips)} to render at {W}x{H}")
    for sl, s in jobs:
        prog["jobs"][f"{sl['id']}/{s['id']}"] = "done" if (sl, s) not in todo_clips else "todo"
    save_prog()
    # phase 1: keyframes
    need_kf = [(sl, s) for sl, s in todo_clips if not s.get("init_image") and not os.path.exists(keyframe_path(out, sl, s))]
    for n, (sl, s) in enumerate(need_kf, 1):
        t0 = time.time()
        prefix = f"clk/{sl['id']}/kf_{s['id']}"
        imgs = comfy.run(keyframe_graph(keyframe_prompt(sl, s), shot_seed(sl, s), profile["kf_width"], profile["kf_height"], prefix, files))
        atomic_copy(imgs[0], keyframe_path(out, sl, s))
        log(f"  keyframe {n}/{len(need_kf)} {sl['id']}/{s['id']} ({time.time() - t0:.0f}s)")
    if need_kf and todo_clips:
        comfy.free()
    # phase 2: clips
    t_start, done = time.time(), 0
    for n, (sl, s) in enumerate(todo_clips, 1):
        key = f"{sl['id']}/{s['id']}"
        t0 = time.time()
        src = s.get("init_image") or keyframe_path(out, sl, s)
        if not os.path.exists(src):
            raise FileNotFoundError(f"{key}: start image {src} not found")
        up_name = comfy.upload_image(src, f"clk_{sl['id']}_{s['id']}.png")
        prefix = f"clk/{sl['id']}/clip_{s['id']}_{int(time.time())}"
        frames = comfy.run(video_graph(up_name, motion_prompt(sl, s), sl.get("negative", ""), shot_seed(sl, s, "video"),
                                       W, H, frames_for(s["seconds"]), prefix, files, **vopts))
        local = os.path.join(workdir, f"{sl['id']}_{s['id']}.mp4")
        encode_frames(frames, local)
        atomic_copy(local, clip_path(out, sl, s))
        for f in frames:   # keep ComfyUI's output dir small
            try:
                os.remove(f)
            except OSError:
                pass
        done += 1
        dt = time.time() - t0
        avg = (time.time() - t_start) / done
        prog["jobs"][key] = "done"
        prog.setdefault("seconds", {})[key] = round(dt)
        save_prog()
        log(f"  clip {n}/{len(todo_clips)} {key} done in {dt:.0f}s | ETA this shard ~{avg * (len(todo_clips) - n) / 60:.0f} min")
        if stop_after and done >= stop_after:
            break
    prog["finished"] = all(v == "done" for v in prog["jobs"].values())
    save_prog()
    return prog


# ------------------------------------------------------------------------------------------------ stitch
def missing_clips(out, shotlists, stage):
    return [f"{sl['id']}/{s['id']}" for sl, s in jobs_for(shotlists, stage) if not clip_ok(clip_path(out, sl, s))]


def wait_for_clips(out, shotlists, stage, wait_min=0, poll_s=60, log=print):
    t0 = time.time()
    while True:
        miss = missing_clips(out, shotlists, stage)
        if not miss:
            return []
        if time.time() - t0 >= wait_min * 60:
            return miss
        log(f"  waiting for {len(miss)} clip(s) from other shards: {', '.join(miss[:6])}{' ...' if len(miss) > 6 else ''}")
        time.sleep(poll_s)


def ambient_cmd(duration, out_wav):
    """A quiet, soft ambient bed (filtered brown noise + slow fade); generated, so no licensing question."""
    return ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"anoisesrc=color=brown:amplitude=0.05:duration={duration:.2f}",
            "-af", f"lowpass=f=900,highpass=f=60,volume=0.6,afade=t=in:d=2,afade=t=out:st={max(0.0, duration - 3):.2f}:d=3",
            "-ar", "48000", "-ac", "2", out_wav]


def stitch_theme(out, sl, stage, width=1280, height=720, fps=24, xfade=0.5, audio="none", log=print, local_out=None):
    """Normalise every clip (scale+crop to width x height, fps), crossfade them in order, write <stage>_final.mp4."""
    clips = [clip_path(out, sl, s) for s in stage_shots(sl, stage)]
    durs = [ffprobe_duration(c) for c in clips]
    with tempfile.TemporaryDirectory() as td:
        norm = []
        for i, c in enumerate(clips):
            n = os.path.join(td, f"n{i:03d}.mp4")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", c, "-vf",
                            f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height},fps={fps},setsar=1,format=yuv420p",
                            "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "17", n], check=True)
            norm.append(n)
        durs = [ffprobe_duration(n) or d for n, d in zip(norm, durs)]
        xf = min(xfade, min(durs) / 3) if len(norm) > 1 else 0
        cmd = ["ffmpeg", "-y", "-loglevel", "error"]
        for n in norm:
            cmd += ["-i", n]
        total = sum(durs) - xf * (len(norm) - 1)
        if len(norm) == 1:
            fc, last = "[0:v]null[v]", "[v]"
        else:
            parts, prev, off = [], "[0:v]", 0.0
            for i in range(1, len(norm)):
                off += durs[i - 1] - xf
                lab = f"[x{i}]"
                parts.append(f"{prev}[{i}:v]xfade=transition=fade:duration={xf:.3f}:offset={off:.3f}{lab}")
                prev = lab
            fc, last = ";".join(parts), prev
        tmp_final = os.path.join(td, "final.mp4")
        if audio == "ambient":
            wav = os.path.join(td, "amb.wav")
            subprocess.run(ambient_cmd(total, wav), check=True)
            cmd += ["-i", wav, "-filter_complex", fc, "-map", last, "-map", f"{len(norm)}:a", "-c:a", "aac", "-b:a", "128k", "-shortest"]
        else:
            cmd += ["-filter_complex", fc, "-map", last]
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp_final]
        subprocess.run(cmd, check=True)
        dst = os.path.join(theme_dir(out, sl), f"{stage}_final.mp4")
        atomic_copy(tmp_final, dst)
        if local_out:
            atomic_copy(tmp_final, local_out)
    log(f"  {sl['id']}: {len(clips)} clips -> {dst} ({ffprobe_duration(dst):.1f}s, {width}x{height}@{fps})")
    return dst


def stitch_all(out, shotlists, stage, wait_min=0, local_dir=None, log=print, **kw):
    miss = wait_for_clips(out, shotlists, stage, wait_min=wait_min, log=log)
    if miss:
        raise RuntimeError(f"{len(miss)} clip(s) still missing: {', '.join(miss)}. Re-run the shard(s) that own them "
                           "(same RUN_ID / STAGE / SHARD_* values), then stitch again.")
    results = {}
    for sl in shotlists:
        lo = os.path.join(local_dir, f"{sl['id']}_{stage}_final.mp4") if local_dir else None
        results[sl["id"]] = stitch_theme(out, sl, stage, log=log, local_out=lo, **kw)
    return results


def estimate(shotlists, stage, sec_per_clip, shards=1, setup_min=20):
    n = len(jobs_for(shotlists, stage))
    per = -(-n // shards)
    return {"clips": n, "clips_per_shard": per, "render_min": round(per * sec_per_clip / 60), "total_min": round(per * sec_per_clip / 60 + setup_min)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("stitch")
    st.add_argument("--out", required=True)
    st.add_argument("--shotlists", nargs="+", required=True)
    st.add_argument("--stage", default="full", choices=["preview", "full"])
    st.add_argument("--wait-min", type=float, default=0)
    st.add_argument("--xfade", type=float, default=0.5)
    st.add_argument("--audio", default="none", choices=["none", "ambient"])
    st.add_argument("--width", type=int, default=1280)
    st.add_argument("--height", type=int, default=720)
    st.add_argument("--local-dir")
    a = ap.parse_args(argv)
    sls = [load_shotlist(p) for p in a.shotlists]
    stitch_all(a.out, sls, a.stage, wait_min=a.wait_min, local_dir=a.local_dir, xfade=a.xfade, audio=a.audio,
               width=a.width, height=a.height)


if __name__ == "__main__":
    main()
