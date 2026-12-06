"""Config-driven deployment planner for colab-llm-api (stdlib only; runs in Colab and in offline tests).

  catalog  : CATALOG  -- models we know (HF repo per quant, GPU-resident weight size, KV bytes/token, engine, args)
  presets  : PRESETS  -- ready-made service lists; a preset may list alternatives, the first one that fits wins
  planner  : plan(config, gpu, ram_gib, disk_gb) -> dict, or raises PlanError BEFORE anything is downloaded

Sizes are GiB of GPU memory unless the key ends in _gb (decimal GB on disk). Download sizes were read from the
Hugging Face API on 2026-12-07; GPU-resident sizes for Qwen4 come from the model card / one real A100 run,
the others are derived from the safetensors size. Everything is an estimate: the notebook still keeps the runtime
fallbacks (context ladder, KV dtype ladder, FP8 retry for pooling models, skip optional services).
"""
import copy
import json
import math

GIB = 1024 ** 3


class PlanError(Exception):
    """Raised when the requested services cannot run on this GPU. The message says what to change."""


# ---------------------------------------------------------------------------------------------------- GPUs
# Colab GPUs as nvidia-smi reports them (memory.total in GiB, compute capability). TPUs are out of scope.
COLAB_GPUS = {
    "T4": {"name": "Tesla T4", "total_gib": 15.0, "cc": 7.5},
    "L4": {"name": "NVIDIA L4", "total_gib": 22.5, "cc": 8.9},
    "A100-40GB": {"name": "NVIDIA A100-SXM4-40GB", "total_gib": 40.0, "cc": 8.0},
    "A100-80GB": {"name": "NVIDIA A100-SXM4-80GB", "total_gib": 80.0, "cc": 8.0},
    "H100": {"name": "NVIDIA H100 80GB HBM3", "total_gib": 79.6, "cc": 9.0},
    "G4": {"name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "total_gib": 95.6, "cc": 12.0},
}


def gpu_label(gpu):
    n = gpu.get("name", "")
    for k, v in COLAB_GPUS.items():
        if v["name"] == n:
            return k
    if "A100" in n:
        return "A100-80GB" if gpu.get("total_gib", 0) > 60 else "A100-40GB"
    for k in ("H100", "L4", "T4"):
        if k in n:
            return k
    if "RTX PRO 6000" in n or "Blackwell" in n:
        return "G4"
    return n or "unknown GPU"


# Minimum compute capability per weight format, as used with vLLM nightly here.
#   fp8  : native FP8 GEMM needs sm_89+; on sm_80 vLLM falls back to Marlin weight-only FP8 (W8A16)
#   bf16 : sm_80+ (Turing has no bf16; small fp16-capable models are run with --dtype half instead)
#   awq / gptq int4 : sm_75+ (Marlin kernels on sm_80+, slower kernels on Turing); MoE GPTQ needs sm_80
#   nvfp4: Blackwell (sm_100 / sm_120) only
QUANT_MIN_CC = {"fp16": 7.0, "bf16": 8.0, "fp8": 8.0, "awq": 7.5, "gptq": 7.5, "gptq-moe": 8.0, "nvfp4": 10.0}


def quant_note(quant, cc):
    if quant == "fp8" and cc < 8.9:
        return "Marlin weight-only FP8 (no FP8 tensor cores on this GPU)"
    if quant == "fp8":
        return "native FP8"
    if quant in ("awq", "gptq", "gptq-moe") and cc < 8.0:
        return "int4 without Marlin kernels (slow, sm_75)"
    return ""


QWEN4_ARGS = ["--trust-remote-code", "--enable-prefix-caching", "--max-num-batched-tokens", "8192",
              "--disable-flashinfer-autotune", "--enable-auto-tool-choice", "--tool-call-parser", "qwen4",
              "--reasoning-parser", "qwen4", "--language-model-only",
              "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 3,
                                                  "index_share_for_mtp_iteration": True})]
QWEN3_HYBRID_ARGS = ["--enable-prefix-caching", "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
                     "--reasoning-parser", "qwen3"]
QWEN3_INSTRUCT_ARGS = ["--enable-prefix-caching", "--enable-auto-tool-choice", "--tool-call-parser", "hermes"]
POOL_ARGS = ["--runner", "pooling", "--max-num-seqs", "64", "--enforce-eager"]
RERANK_OVERRIDES = {"architectures": ["Qwen3ForSequenceClassification"], "classifier_from_token": ["no", "yes"],
                    "is_original_qwen3_reranker": True}
QWEN4_FAST = {"reasoning_effort": "none", "temperature": 0.7, "top_p": 0.8, "top_k": 20}
QWEN3_FAST = {"chat_template_kwargs": {"enable_thinking": False}, "temperature": 0.7, "top_p": 0.8, "top_k": 20}


def _qwen3_kv(layers, kv_heads=8, head_dim=128):
    return 2 * layers * kv_heads * head_dim * 2   # K and V, bf16 bytes per token


# ---------------------------------------------------------------------------------------------------- catalog
CATALOG = {
    # ---------------- LLMs
    "qwen4-35b-a3b": {
        "role": "llm", "engine": "vllm", "family": "qwen4", "max_context": 131072,
        "variants": [
            {"quant": "fp8", "repo": "Qwen/Qwen4-35B-A3B-FP8", "download_gb": 60.2, "weights_gib": 37.0,
             "marlin_extra_gib": 0.5, "host_ram_gib": 20.5},
            {"quant": "bf16", "repo": "Qwen/Qwen4-35B-A3B", "download_gb": 113.7, "weights_gib": 67.7, "host_ram_gib": 38.2},
        ],
        # activations + CUDA graphs + MTP drafts; calibrated so that the real A100 run (0.57 share) starts at 131072
        "activation_gib": 4.5, "state_gib": 0.96,       # 16 seqs x ~60MB linear-attention state
        "kv_bytes_per_token": {"auto": 27648, "fp8": 13824, "nvfp4": 8192},
        "kv_ladder": {"new": ["nvfp4", "fp8", "auto"], "ampere": ["fp8", "auto"]},
        "args": QWEN4_ARGS, "max_num_seqs": 16, "nvfp4_extra_args": ["--attention-config.indexer_kv_dtype", "fp8"],
        "fast_alias": QWEN4_FAST, "min_cc": 8.0, "license": "apache-2.0",
        "note": "N-gram embedding table lives in host RAM (FP8 20.5GB / BF16 41GB): needs High-RAM",
    },
    "qwen3-30b-a3b-instruct-2507": {
        "role": "llm", "engine": "vllm", "family": "qwen3", "max_context": 65536,
        "variants": [{"quant": "fp8", "repo": "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8", "download_gb": 31.2,
                      "weights_gib": 29.0, "marlin_extra_gib": 0.4}],
        "activation_gib": 3.5, "kv_bytes_per_token": {"auto": _qwen3_kv(48, 4)}, "args": QWEN3_INSTRUCT_ARGS,
        "max_num_seqs": 16, "license": "apache-2.0", "note": "non-thinking instruct model",
    },
    "qwen3-30b-a3b": {
        "role": "llm", "engine": "vllm", "family": "qwen3", "max_context": 32768,
        "variants": [{"quant": "gptq-moe", "repo": "Qwen/Qwen3-30B-A3B-GPTQ-Int4", "download_gb": 16.95, "weights_gib": 15.8}],
        "activation_gib": 3.0, "kv_bytes_per_token": {"auto": _qwen3_kv(48, 4)}, "args": QWEN3_HYBRID_ARGS,
        "max_num_seqs": 16, "fast_alias": QWEN3_FAST, "license": "apache-2.0", "note": "thinking + non-thinking (hybrid)",
    },
    "qwen3-14b": {
        "role": "llm", "engine": "vllm", "family": "qwen3", "max_context": 32768,
        "variants": [{"quant": "awq", "repo": "Qwen/Qwen3-14B-AWQ", "download_gb": 9.99, "weights_gib": 9.3}],
        "activation_gib": 2.5, "kv_bytes_per_token": {"auto": _qwen3_kv(40)}, "args": QWEN3_HYBRID_ARGS,
        "max_num_seqs": 16, "fast_alias": QWEN3_FAST, "license": "apache-2.0",
    },
    "qwen3-8b": {
        "role": "llm", "engine": "vllm", "family": "qwen3", "max_context": 32768,
        "variants": [
            {"quant": "fp8", "repo": "Qwen/Qwen3-8B-FP8", "download_gb": 9.45, "weights_gib": 8.8, "marlin_extra_gib": 0.2},
            {"quant": "awq", "repo": "Qwen/Qwen3-8B-AWQ", "download_gb": 6.11, "weights_gib": 5.7},
        ],
        "activation_gib": 2.0, "kv_bytes_per_token": {"auto": _qwen3_kv(36)}, "args": QWEN3_HYBRID_ARGS,
        "max_num_seqs": 16, "fast_alias": QWEN3_FAST, "license": "apache-2.0",
    },
    "qwen3-4b-instruct-2507": {
        "role": "llm", "engine": "vllm", "family": "qwen3", "max_context": 65536,
        "variants": [{"quant": "fp8", "repo": "Qwen/Qwen3-4B-Instruct-2507-FP8", "download_gb": 5.21, "weights_gib": 4.85,
                      "marlin_extra_gib": 0.1}],
        "activation_gib": 1.5, "kv_bytes_per_token": {"auto": _qwen3_kv(36)}, "args": QWEN3_INSTRUCT_ARGS,
        "max_num_seqs": 16, "license": "apache-2.0", "note": "non-thinking instruct model",
    },
    "qwen3-4b": {
        "role": "llm", "engine": "vllm", "family": "qwen3", "max_context": 32768,
        "variants": [{"quant": "awq", "repo": "Qwen/Qwen3-4B-AWQ", "download_gb": 2.68, "weights_gib": 2.5}],
        "activation_gib": 1.5, "kv_bytes_per_token": {"auto": _qwen3_kv(36)}, "args": QWEN3_HYBRID_ARGS,
        "max_num_seqs": 16, "fast_alias": QWEN3_FAST, "license": "apache-2.0",
    },
    # ---------------- embeddings (vLLM pooling)
    "qwen3-embedding-0.6b": {"role": "embed", "engine": "vllm", "dims": 1024, "variants": [
        {"quant": "bf16", "repo": "Qwen/Qwen3-Embedding-0.6B", "download_gb": 1.21, "weights_gib": 1.11}], "license": "apache-2.0"},
    "qwen3-embedding-4b": {"role": "embed", "engine": "vllm", "dims": 2560, "variants": [
        {"quant": "bf16", "repo": "Qwen/Qwen3-Embedding-4B", "download_gb": 8.06, "weights_gib": 7.5}], "license": "apache-2.0"},
    "qwen3-embedding-8b": {"role": "embed", "engine": "vllm", "dims": 4096, "variants": [
        {"quant": "bf16", "repo": "Qwen/Qwen3-Embedding-8B", "download_gb": 15.15, "weights_gib": 14.1}], "license": "apache-2.0"},
    # ---------------- rerankers (vLLM pooling + official Qwen3-Reranker overrides/template)
    "qwen3-reranker-0.6b": {"role": "rerank", "engine": "vllm", "variants": [
        {"quant": "bf16", "repo": "Qwen/Qwen3-Reranker-0.6B", "download_gb": 1.21, "weights_gib": 1.11}], "license": "apache-2.0"},
    "qwen3-reranker-4b": {"role": "rerank", "engine": "vllm", "variants": [
        {"quant": "bf16", "repo": "Qwen/Qwen3-Reranker-4B", "download_gb": 8.06, "weights_gib": 7.5}], "license": "apache-2.0"},
    # ---------------- speech recognition
    "qwen3-asr-1.7b": {"role": "asr", "engine": "vllm", "min_cc": 8.0, "fallback": "faster-whisper-large-v3", "variants": [
        {"quant": "bf16", "repo": "Qwen/Qwen3-ASR-1.7B", "download_gb": 4.7, "weights_gib": 4.4}], "license": "apache-2.0"},
    "qwen3-asr-0.6b": {"role": "asr", "engine": "vllm", "min_cc": 8.0, "fallback": "faster-whisper-small", "variants": [
        {"quant": "bf16", "repo": "Qwen/Qwen3-ASR-0.6B", "download_gb": 1.88, "weights_gib": 1.75}], "license": "apache-2.0"},
    "faster-whisper-large-v3": {"role": "asr", "engine": "faster-whisper", "fixed_gib": 3.5, "variants": [
        {"quant": "fp16", "repo": "Systran/faster-whisper-large-v3", "download_gb": 3.09, "weights_gib": 2.9}], "license": "mit"},
    "faster-whisper-small": {"role": "asr", "engine": "faster-whisper", "fixed_gib": 1.0, "variants": [
        {"quant": "fp16", "repo": "Systran/faster-whisper-small", "download_gb": 0.49, "weights_gib": 0.45}], "license": "mit"},
    # ---------------- speech synthesis
    "cosyvoice3-0.5b": {"role": "tts", "engine": "cosyvoice", "fixed_gib": 4.5, "min_cc": 7.0, "variants": [
        {"quant": "fp16", "repo": "FunAudioLLM/Fun-CosyVoice3-0.5B-2512", "download_gb": 6.4, "weights_gib": 2.0,
         "ignore": ["flow.decoder.estimator.fp32.onnx", "speech_tokenizer_v3.batch.onnx", "asset/*", "llm.rl.pt"]}],
        "license": "apache-2.0", "note": "CosyVoice runs in its own Python 3.10 venv"},
}

ROLE_ALIASES = {"llm": ["chat", "decision"], "embed": ["embedding", "embeddings"], "rerank": ["reranker"],
                "asr": ["stt", "transcribe"], "tts": ["speech", "voice"]}
ROLES = ("llm", "embed", "rerank", "asr", "tts")
OPENAI_ALIASES = {"embed": ["text-embedding-3-small"], "asr": ["whisper-1"], "tts": ["tts-1", "tts-1-hd", "gpt-4o-mini-tts"]}
OPTIONAL_BY_DEFAULT = {"asr", "tts"}

# ---------------------------------------------------------------------------------------------------- presets
_Q4 = {"role": "llm", "model": "qwen4-35b-a3b"}
PRESETS = {
    "full-stack": {"description": "Qwen4 decision LLM + embeddings + reranker + ASR + TTS (the original stack; 80GB+ GPUs)",
                   "services": [_Q4, {"role": "embed", "model": "qwen3-embedding-4b"}, {"role": "rerank", "model": "qwen3-reranker-4b"},
                                {"role": "asr", "model": "qwen3-asr-1.7b"}, {"role": "tts", "model": "cosyvoice3-0.5b"}]},
    "decision-llm": {"description": "Qwen4-35B-A3B only, whole GPU (what deploy_llm_a100 does; 80GB+ GPUs)",
                     "services": [dict(_Q4, memory=0.90)]},
    "decision-auto": {"description": "best decision LLM that fits the GPU you got: Qwen4 on 80GB+, Qwen3-30B-A3B on A100-40GB, "
                                     "Qwen3-8B on L4/T4", "alternatives": [
        [dict(_Q4, memory=0.90)],
        [{"role": "llm", "model": "qwen3-30b-a3b-instruct-2507", "memory": 0.90}],
        [{"role": "llm", "model": "qwen3-8b", "memory": 0.90}],
        [{"role": "llm", "model": "qwen3-4b", "memory": 0.90}]]},
    "voice": {"description": "speech only: Qwen3-ASR (faster-whisper on T4) + CosyVoice3 TTS; any Colab GPU",
              "services": [{"role": "asr", "model": "qwen3-asr-1.7b", "optional": False},
                           {"role": "tts", "model": "cosyvoice3-0.5b", "optional": False}]},
    "rag-mid": {"description": "Qwen3-30B-A3B (FP8 instruct, or GPTQ-Int4 on A100-40GB) + small embeddings/reranker",
                "alternatives": [[{"role": "llm", "model": "qwen3-30b-a3b-instruct-2507", "min_context": 16384},
                                  {"role": "embed", "model": "qwen3-embedding-0.6b"}, {"role": "rerank", "model": "qwen3-reranker-0.6b"}],
                                 [{"role": "llm", "model": "qwen3-30b-a3b"},
                                  {"role": "embed", "model": "qwen3-embedding-0.6b"}, {"role": "rerank", "model": "qwen3-reranker-0.6b"}]]},
    "rag-small": {"description": "Qwen3-8B (FP8 on L4, AWQ) + small embeddings/reranker; Qwen3-4B-AWQ when 8B leaves < 16k context",
                  "alternatives": [[{"role": "llm", "model": "qwen3-8b", "min_context": 16384},
                                    {"role": "embed", "model": "qwen3-embedding-0.6b"}, {"role": "rerank", "model": "qwen3-reranker-0.6b"}],
                                   [{"role": "llm", "model": "qwen3-4b"},
                                    {"role": "embed", "model": "qwen3-embedding-0.6b"}, {"role": "rerank", "model": "qwen3-reranker-0.6b"}]]},
    "llm-small": {"description": "Qwen3-8B only (L4 / T4)", "services": [{"role": "llm", "model": "qwen3-8b", "memory": 0.90}]},
}
PRESETS["auto"] = {"description": "the largest stack that fits: full-stack, else rag-mid, else rag-small",
                   "alternatives": [PRESETS["full-stack"]["services"]] + PRESETS["rag-mid"]["alternatives"] + PRESETS["rag-small"]["alternatives"]}

# ---------------------------------------------------------------------------------------------------- memory model
CONTEXT_STEPS = (262144, 131072, 65536, 32768, 16384, 8192, 4096)
LLM_SHARE_CAP = 0.92          # vLLM needs some headroom above its own share
RESERVE_GIB = 1.0             # driver / fragmentation
RESERVE_PER_PROC_GIB = 0.15   # CUDA context per process outside the vLLM share
POOL_MAX_LEN = 8192


def pool_need_gib(weights_gib, extra=0.8):
    """vLLM pooling / ASR model: weights + activations for one 8192-token batch.
    Calibrated against the real A100 run: 4B pooling -> ~10.2 GiB (0.13 share), Qwen3-ASR-1.7B -> ~6.3 GiB (0.08)."""
    return weights_gib * 1.25 + extra


def kv_need_gib(entry, kv, ctx):
    per_tok = entry.get("kv_bytes_per_token", {}).get(kv) or entry.get("kv_bytes_per_token", {}).get("auto", 0)
    return per_tok * ctx / GIB + entry.get("state_gib", 0.0)


def kv_ladder_for(entry, cc, requested=None):
    if requested and requested != "auto-ladder":
        return [requested]
    lad = entry.get("kv_ladder")
    if lad:
        return list(lad["new"] if cc >= 8.9 else lad["ampere"])
    return ["auto"]


# ---------------------------------------------------------------------------------------------------- config handling
def normalize_role(r):
    r = (r or "").strip().lower()
    for k, al in ROLE_ALIASES.items():
        if r == k or r in al:
            return k
    raise PlanError(f"unknown role {r!r}; use one of {list(ROLES)}")


def load_config(config=None, preset=None, text=None):
    """Return a config dict. `text` may be JSON or simple YAML (needs PyYAML, which Colab has)."""
    if text is not None:
        try:
            config = json.loads(text)
        except ValueError:
            import yaml   # Colab ships PyYAML
            config = yaml.safe_load(text)
    cfg = copy.deepcopy(config) if config else {}
    if preset and not cfg.get("services"):
        cfg.setdefault("preset", preset)
    if not cfg.get("services") and not cfg.get("preset"):
        raise PlanError("config needs either 'preset' or a non-empty 'services' list")
    if cfg.get("preset") and cfg["preset"] not in PRESETS:
        raise PlanError(f"unknown preset {cfg['preset']!r}; available: {sorted(PRESETS)}")
    return cfg


def entry_from_hf(repo, role, api_json, config_json, quant=None):
    """Best-effort catalog entry for an arbitrary HF repo from the HF API (?blobs=true) and its config.json."""
    files = api_json.get("siblings", [])
    wbytes = sum((s.get("size") or 0) for s in files if s["rfilename"].endswith((".safetensors", ".bin", ".pt")))
    total = sum((s.get("size") or 0) for s in files)
    if not wbytes:
        raise PlanError(f"{repo}: could not read weight sizes from the Hugging Face API; give 'size_gb' in the config")
    c = config_json.get("text_config", config_json) if "num_hidden_layers" not in config_json else config_json
    qm = (config_json.get("quantization_config") or {}).get("quant_method", "")
    if not quant:
        quant = {"fp8": "fp8", "awq": "awq", "gptq": "gptq", "compressed-tensors": "gptq", "modelopt": "nvfp4"}.get(qm)
        if not quant:
            quant = "bf16" if str(config_json.get("torch_dtype", c.get("torch_dtype", "bfloat16"))) in ("bfloat16", "float32") else "fp16"
    if quant == "gptq" and "Moe" in "".join(config_json.get("architectures", [])):
        quant = "gptq-moe"
    weights = wbytes / GIB
    e = {"role": role, "engine": "vllm", "family": "custom", "custom": True, "license": (api_json.get("cardData") or {}).get("license"),
         "variants": [{"quant": quant, "repo": repo, "download_gb": round(total / 1e9, 2), "weights_gib": round(weights, 2)}],
         "activation_gib": round(1.5 + 0.08 * weights, 2), "max_num_seqs": 16, "args": ["--enable-prefix-caching"] if role == "llm" else []}
    L, kvh = c.get("num_hidden_layers"), c.get("num_key_value_heads") or c.get("num_attention_heads")
    hd = c.get("head_dim") or (c.get("hidden_size", 0) // max(1, c.get("num_attention_heads") or 1))
    if role == "llm":
        if not (L and kvh and hd):
            raise PlanError(f"{repo}: config.json has no num_hidden_layers/num_key_value_heads/head_dim; give 'kv_bytes_per_token'")
        e["kv_bytes_per_token"] = {"auto": 2 * L * kvh * hd * 2, "fp8": L * kvh * hd * 2}
        e["max_context"] = int(c.get("max_position_embeddings") or 32768)
    if role == "embed":
        e["dims"] = c.get("hidden_size")
    if c.get("model_type", "").startswith("qwen4"):
        raise PlanError(f"{repo}: Qwen4-family checkpoints need the Qwen4 arguments; use the catalog name 'qwen4-35b-a3b'")
    return e


def custom_entry(svc):
    """Entry for a custom model whose sizes are given directly in the config."""
    role = svc["role"]
    if "size_gb" not in svc:
        return None
    w = svc.get("weights_gib", svc["size_gb"] * 1e9 / GIB)
    e = {"role": role, "engine": svc.get("engine", "vllm"), "family": "custom", "custom": True,
         "variants": [{"quant": svc.get("quant") if svc.get("quant") not in (None, "auto") else "bf16", "repo": svc["model"],
                       "download_gb": svc["size_gb"], "weights_gib": w, "host_ram_gib": svc.get("host_ram_gib", 0)}],
         "activation_gib": svc.get("activation_gib", 1.5 + 0.08 * w), "max_num_seqs": svc.get("max_num_seqs", 16),
         "args": list(svc.get("vllm_args", ["--enable-prefix-caching"] if role == "llm" else [])),
         "max_context": svc.get("max_context", 32768), "dims": svc.get("dims")}
    if role == "llm":
        kv = svc.get("kv_bytes_per_token")
        if not kv:
            raise PlanError(f"custom LLM {svc['model']}: give 'kv_bytes_per_token' (2*layers*kv_heads*head_dim*2 for bf16) "
                            "or leave out 'size_gb' so the notebook reads it from Hugging Face")
        e["kv_bytes_per_token"] = {"auto": kv, "fp8": kv // 2}
    return e


def resolve_entry(svc, custom_entries=None):
    m = svc.get("model")
    if not m:
        raise PlanError(f"service {svc.get('role')!r} has no 'model'")
    if m in CATALOG:
        return copy.deepcopy(CATALOG[m]), m
    for k, e in CATALOG.items():   # allow the HF repo id of a catalog variant
        if any(v["repo"] == m for v in e["variants"]):
            e = copy.deepcopy(e)
            e["variants"] = [v for v in e["variants"] if v["repo"] == m]
            return e, k
    ce = custom_entry(svc) or (custom_entries or {}).get(m)
    if ce:
        return copy.deepcopy(ce), m.split("/")[-1].lower()
    raise PlanError(f"model {m!r} is not in the catalog and has no size info. Use a catalog name ({', '.join(sorted(CATALOG))}), "
                    "or give 'size_gb' (+ 'kv_bytes_per_token' for LLMs), or let the notebook read it from Hugging Face")


def needs_hf_lookup(svc):
    """True when the notebook must read sizes from the Hugging Face API for this service (unknown repo, no size_gb)."""
    m = svc.get("model") or ""
    if m in CATALOG or "size_gb" in svc or "/" not in m:
        return False
    return not any(v["repo"] == m for e in CATALOG.values() for v in e["variants"])


def expand_services(cfg):
    """List of alternative service lists (a preset with alternatives yields several)."""
    if cfg.get("services"):
        return [cfg["services"]]
    p = PRESETS[cfg["preset"]]
    return p["alternatives"] if "alternatives" in p else [p["services"]]


# ---------------------------------------------------------------------------------------------------- planning
def _variant_ok(entry, v, cc):
    need_cc = max(QUANT_MIN_CC.get(v["quant"], 8.0), entry.get("min_cc", 0))
    if entry.get("engine") == "vllm" and v["quant"] == "bf16" and cc < 8.0 and entry["role"] in ("embed", "rerank"):
        need_cc = 7.0   # small bf16 pooling models run in fp16 on Turing (--dtype half)
    return cc >= need_cc, need_cc


def _plan_once(services, gpu, ram_gib, disk_gb, cfg, custom_entries):
    total, cc = gpu["total_gib"], gpu["cc"]
    label = gpu_label(gpu)
    out, warnings, dropped = [], [], []
    fixed = {}   # key -> GiB for non-vLLM-share services (faster-whisper, cosyvoice)
    shares = {}
    counts = {}
    llms = []
    for raw in services:
        svc = dict(raw)
        svc["role"] = normalize_role(svc.get("role"))
        entry, cat_key = resolve_entry(svc, custom_entries)
        if entry["role"] != svc["role"]:
            raise PlanError(f"model {svc['model']!r} is a {entry['role']} model, not {svc['role']}")
        optional = svc.get("optional", svc["role"] in OPTIONAL_BY_DEFAULT)
        # ASR on a GPU the vLLM ASR model cannot use -> configured fallback (faster-whisper)
        if entry.get("fallback") and cc < entry.get("min_cc", 0):
            warnings.append(f"{cat_key}: needs compute capability {entry['min_cc']} (this GPU is {cc}); using {entry['fallback']} instead")
            cat_key = entry["fallback"]
            entry = copy.deepcopy(CATALOG[cat_key])
        want = svc.get("quant", "auto") or "auto"
        cands = [v for v in entry["variants"] if want == "auto" or v["quant"] == want]
        if not cands:
            raise PlanError(f"{cat_key}: no '{want}' variant; available: {[v['quant'] for v in entry['variants']]}")
        reasons = []
        okv = []
        for v in cands:
            ok, need_cc = _variant_ok(entry, v, cc)
            if ok:
                okv.append(v)
            else:
                reasons.append(f"{v['quant']} needs compute capability >= {need_cc} ({label} is {cc})")
        if not okv:
            msg = f"{cat_key}: no variant runs on {label}: " + "; ".join(reasons)
            if optional:
                dropped.append((cat_key, msg)); warnings.append("dropped optional service: " + msg); continue
            raise PlanError(msg)
        role = svc["role"]
        counts[role] = counts.get(role, 0) + 1
        key = role if counts[role] == 1 else f"{role}{counts[role]}"
        name = svc.get("name") or (cat_key if not entry.get("custom") else svc["model"].split("/")[-1].lower())
        p = {"key": key, "role": role, "catalog": cat_key, "engine": entry["engine"], "name": name, "optional": optional,
             "core": not optional, "entry": entry, "variants": okv, "svc": svc, "license": entry.get("license")}
        if entry.get("dims"):
            p["dims"] = entry["dims"]
        out.append(p)
        if role == "llm":
            llms.append(p)
        elif entry["engine"] == "vllm":
            v = okv[0]
            need = pool_need_gib(v["weights_gib"])
            p.update(variant=v, need_gib=need)
            shares[key] = math.ceil(need / total * 100) / 100
        else:
            v = okv[0]
            p.update(variant=v, need_gib=entry.get("fixed_gib", v["weights_gib"] + 1.0))
            fixed[key] = p["need_gib"]
    if not llms and not out:
        raise PlanError("nothing to deploy")
    nproc = len(out)
    reserve = RESERVE_GIB + RESERVE_PER_PROC_GIB * nproc
    used_other = sum(shares[k] * total for k in shares) + sum(fixed.values())
    left = total - used_other - reserve
    # optional services are dropped (largest first) when the core does not fit; LLMs are sized afterwards
    def llm_min_need(p, v):
        e = p["entry"]
        kv = kv_ladder_for(e, cc, p["svc"].get("kv_cache"))[0]
        minctx = int(p["svc"].get("min_context", 4096))
        w = v["weights_gib"] + (v.get("marlin_extra_gib", 0) if v["quant"] == "fp8" and cc < 8.9 else 0)
        return w + e.get("activation_gib", 2.0) + kv_need_gib(e, kv, minctx)
    def llm_floor(p):   # an explicit 'memory' is a requirement too (otherwise optional services would eat it)
        mem = p["svc"].get("memory")
        need = min(llm_min_need(p, v) for v in p["variants"])
        if mem is None:
            return need
        return max(need, min(mem * total if mem <= 1 else float(mem), LLM_SHARE_CAP * total))
    min_llm = sum(llm_floor(p) for p in llms)
    while left < min_llm:
        opt = [p for p in out if p["optional"] and p["role"] != "llm"]
        if not opt:
            break
        big = max(opt, key=lambda p: p["need_gib"])
        out.remove(big)
        shares.pop(big["key"], None); fixed.pop(big["key"], None)
        msg = f"{big['catalog']} (~{big['need_gib']:.1f} GiB) does not fit next to the core services on {label}"
        dropped.append((big["catalog"], msg)); warnings.append("dropped optional service: " + msg)
        nproc = len(out); reserve = RESERVE_GIB + RESERVE_PER_PROC_GIB * nproc
        used_other = sum(shares[k] * total for k in shares) + sum(fixed.values())
        left = total - used_other - reserve
    if not llms and left < 0:
        raise PlanError(f"services need ~{used_other + reserve:.1f} GiB but {label} has {total:.1f} GiB")
    # size each LLM: explicit memory (share or GiB) or an equal split of what is left
    n_auto = sum(1 for p in llms if p["svc"].get("memory") is None)
    explicit = 0.0
    for p in llms:
        mem = p["svc"].get("memory")
        if mem is not None:
            gib = mem * total if mem <= 1 else float(mem)
            if not llms[1:] and len(out) == 1:
                gib = min(gib, left, LLM_SHARE_CAP * total)
            p["budget_gib"] = gib
            explicit += gib
    auto_each = (left - explicit) / n_auto if n_auto else 0
    for p in llms:
        if "budget_gib" not in p:
            p["budget_gib"] = min(auto_each, LLM_SHARE_CAP * total)
        if p["budget_gib"] > left + 1e-6 and len(llms) == 1:
            if p["svc"].get("memory") is not None:
                raise PlanError(f"{p['catalog']}: memory {p['svc']['memory']} (~{p['budget_gib']:.1f} GiB) but only ~{left:.1f} GiB is left "
                                f"on {label} after the other services; lower 'memory' or remove / mark services optional")
            p["budget_gib"] = left
    for p in llms:
        e, svc = p["entry"], p["svc"]
        cap = min(int(svc.get("context") or e.get("max_context", 32768)), e.get("max_context", 10 ** 9) if not svc.get("context") else 10 ** 9)
        minctx = int(svc.get("min_context", 4096))
        steps = [c for c in CONTEXT_STEPS if minctx <= c <= cap] or [cap]
        if cap not in steps and cap > steps[0]:
            steps.insert(0, cap)
        why = []
        chosen = None
        for v in p["variants"]:
            kvl = kv_ladder_for(e, cc, svc.get("kv_cache"))
            w = v["weights_gib"] + (v.get("marlin_extra_gib", 0) if v["quant"] == "fp8" and cc < 8.9 else 0)
            room = p["budget_gib"] - w - e.get("activation_gib", 2.0)
            fit = [c for c in steps if kv_need_gib(e, kvl[0], c) <= room]
            if fit:
                chosen = (v, kvl, fit[0], w)
                break
            why.append(f"{v['quant']} ({v['repo']}): weights {w:.1f} + activations {e.get('activation_gib', 2.0):.1f} + KV for "
                       f"{steps[-1]} tokens {kv_need_gib(e, kvl[0], steps[-1]):.1f} GiB > budget {p['budget_gib']:.1f} GiB")
        if not chosen:
            raise PlanError(f"{p['catalog']} does not fit on {label} ({total:.0f} GiB): " + "; ".join(why))
        v, kvl, ctx, w = chosen
        share = math.floor(p["budget_gib"] / total * 100) / 100
        p.update(variant=v, kv_ladder=kvl, context=ctx, context_ladder=[c for c in CONTEXT_STEPS if minctx <= c <= ctx] or [ctx],
                 util=share, need_gib=round(w + e.get("activation_gib", 2.0) + kv_need_gib(e, kvl[0], ctx), 1),
                 weights_gib=round(w, 1))
    for p in out:
        if p["engine"] == "vllm" and p["role"] != "llm":
            p["util"] = shares[p["key"]]
    # host RAM / disk
    ram_need = 6 + sum(p["variant"].get("host_ram_gib", 0) * GIB / 1e9 for p in out) + 2 * len(out)
    if ram_gib and ram_gib < ram_need:
        hr = [p["catalog"] for p in out if p["variant"].get("host_ram_gib")]
        raise PlanError(f"host RAM {ram_gib:.0f} GB < ~{ram_need:.0f} GB needed" + (f" ({', '.join(hr)} keep tables in host RAM)" if hr else "")
                        + ". Turn on High-RAM in 'Change runtime type'.")
    venv_gb = 12 + (8 if any(p["engine"] == "cosyvoice" for p in out) else 0) + (3 if any(p["engine"] == "faster-whisper" for p in out) else 0)
    disk_need = sum(p["variant"]["download_gb"] for p in out) + venv_gb + 5
    if disk_gb and disk_gb < disk_need:
        raise PlanError(f"local disk {disk_gb:.0f} GB < ~{disk_need:.0f} GB needed (weights + venvs)")
    return out, warnings, dropped, reserve, ram_need, disk_need


def _finish(out, gpu, cfg, warnings, dropped, reserve, ram_need, disk_need, base_port=8001):
    cc, total = gpu["cc"], gpu["total_gib"]
    services = []
    for i, p in enumerate(out):
        e, v, svc = p["entry"], p["variant"], p["svc"]
        s = {"key": p["key"], "role": p["role"], "catalog": p["catalog"], "engine": p["engine"], "name": p["name"],
             "repo": v["repo"], "quant": v["quant"], "quant_note": quant_note(v["quant"], cc), "core": p["core"],
             "port": base_port + i, "download_gb": v["download_gb"], "ignore": v.get("ignore"), "license": p.get("license"),
             "need_gib": round(p["need_gib"], 1)}
        aliases = list(svc.get("aliases", []))
        alias_defaults = {}
        if p["role"] == "llm":
            fast = e.get("fast_alias")
            if fast and svc.get("fast_alias", True):
                fa = s["name"] + "-fast"
                aliases.append(fa); alias_defaults[fa] = fast
            args = list(e.get("args", [])) + ["--max-num-seqs", str(e.get("max_num_seqs", 16))]
            if cc < 8.0:
                args += ["--dtype", "half"]
            args += list(svc.get("vllm_args", [])) if not e.get("custom") else []
            s.update(util=p["util"], context=p["context"], context_ladder=p["context_ladder"], kv_ladder=p["kv_ladder"],
                     args=args, nvfp4_extra_args=e.get("nvfp4_extra_args", []), weights_gib=p["weights_gib"])
        elif p["engine"] == "vllm":
            max_len = int(svc.get("max_len", POOL_MAX_LEN))
            args = list(POOL_ARGS) + ["--max-model-len", str(max_len), "--max-num-batched-tokens", str(max_len)]
            if p["role"] == "embed":
                args += ["--convert", "embed", "--hf-overrides", json.dumps({"is_matryoshka": True})]
            elif p["role"] == "rerank":
                args += ["--hf-overrides", json.dumps(RERANK_OVERRIDES), "--chat-template", "{STACK}/qwen3_reranker.jinja"]
            elif p["role"] == "asr":
                args = ["--max-model-len", str(max_len), "--max-num-seqs", "16", "--enforce-eager"]
            if cc < 8.0:
                args += ["--dtype", "half"]
            args += list(svc.get("vllm_args", []))
            s.update(util=p["util"], args=args)
            if e.get("fallback"):
                fb = CATALOG[e["fallback"]]
                s["fallback"] = {"catalog": e["fallback"], "repo": fb["variants"][0]["repo"],
                                 "download_gb": fb["variants"][0]["download_gb"], "need_gib": fb["fixed_gib"]}
        else:
            s["fixed_gib"] = p["need_gib"]
        aliases += [a for a in OPENAI_ALIASES.get(p["role"], []) if a not in aliases]
        if p.get("dims"):
            s["dims"] = p["dims"]
        s["aliases"], s["alias_defaults"] = aliases, alias_defaults
        services.append(s)
    shares = sum(s.get("util", 0) for s in services) * total
    fixed = sum(s.get("fixed_gib", 0) for s in services)
    plan = {"gpu": dict(gpu, label=gpu_label(gpu)), "services": services, "warnings": warnings, "dropped": dropped,
            "gpu_budget_gib": round(shares + fixed + reserve, 1), "ram_need_gb": round(ram_need), "disk_need_gb": round(disk_need),
            "preset": cfg.get("preset")}
    # names must be unique across the gateway
    seen = {}
    for s in services:
        for n in [s["name"]] + s["aliases"]:
            if n in seen and seen[n] != s["key"]:
                if n in OPENAI_ALIASES.get(s["role"], []):
                    s["aliases"].remove(n); continue
                raise PlanError(f"model name/alias {n!r} is used by two services; give one of them a different 'name'")
            seen[n] = s["key"]
    return plan


def plan(config, gpu, ram_gib=None, disk_gb=None, custom_entries=None, base_port=8001):
    """Plan a deployment. gpu = {"name", "total_gib", "cc"}. Raises PlanError with an actionable message."""
    cfg = load_config(config)
    if gpu.get("cc") is None or not gpu.get("total_gib"):
        raise PlanError("no GPU detected: Runtime -> Change runtime type -> pick a GPU (T4 / L4 / A100 / H100 / G4)")
    alts = expand_services(cfg)
    errors = []
    for i, services in enumerate(alts):
        try:
            res = _plan_once(services, gpu, ram_gib, disk_gb, cfg, custom_entries)
            plan_ = _finish(*res[:1], gpu, cfg, *res[1:], base_port=base_port)
            if len(alts) > 1:
                plan_["alternative"] = i
            return plan_
        except PlanError as e:
            errors.append(str(e))
    label = gpu_label(gpu)
    fits = [n for n in PRESETS if n != (cfg.get("preset") or "") and _fits(n, gpu, ram_gib, disk_gb)]
    hint = (f" Presets that fit {label}: {', '.join(fits)}." if fits else f" No preset fits {label}.")
    bigger = [k for k, g in COLAB_GPUS.items() if g["total_gib"] > gpu["total_gib"] and _fits_cfg(cfg, g)]
    if bigger:
        hint += f" This config fits on: {', '.join(bigger)}."
    raise PlanError((errors[0] if len(errors) == 1 else " | ".join(errors)) + "." + hint)


def _fits_cfg(cfg, gpu, ram_gib=None, disk_gb=None):
    for services in expand_services(cfg):
        try:
            _plan_once(services, gpu, ram_gib, disk_gb, cfg, None)
            return True
        except PlanError:
            pass
    return False


def _fits(preset, gpu, ram_gib=None, disk_gb=None):
    return _fits_cfg({"preset": preset}, gpu, ram_gib, disk_gb)


def fit_table(presets=None, gpus=None):
    """Preset x GPU matrix (strings) for the docs and the tests."""
    rows = []
    for pn in presets or [p for p in PRESETS]:
        row = [pn]
        for gk in gpus or list(COLAB_GPUS):
            try:
                p = plan({"preset": pn}, COLAB_GPUS[gk], ram_gib=None, disk_gb=None)
                llm = [s for s in p["services"] if s["role"] == "llm"]
                cell = ", ".join(f"{s['catalog']} {s['quant']} {s['context'] // 1024}k" for s in llm) if llm else "ok"
                if p["dropped"]:
                    cell += " (drops " + ", ".join(d[0] for d in p["dropped"]) + ")"
                fb = [s["catalog"] for s in p["services"] if s["engine"] == "faster-whisper"]
                if fb and pn in ("voice", "full-stack", "auto"):
                    cell += " (ASR: " + fb[0] + ")"
                row.append(cell)
            except PlanError:
                row.append("no")
        rows.append(row)
    return rows


def describe(plan_):
    """Human-readable plan summary (printed by the notebook before anything is downloaded)."""
    g = plan_["gpu"]
    lines = [f"GPU: {g['label']} ({g.get('name')}) | {g['total_gib']:.1f} GiB | compute capability {g['cc']}"]
    for s in plan_["services"]:
        mem = f"share {s['util']:.2f} (~{s['util'] * g['total_gib']:.1f} GiB)" if "util" in s else f"~{s['fixed_gib']:.1f} GiB"
        extra = f" | context {s['context']} | KV {'/'.join(s['kv_ladder'])}" if s["role"] == "llm" else ""
        note = f" [{s['quant_note']}]" if s.get("quant_note") else ""
        lines.append(f"  {s['key']:<7} {s['name']:<30} {s['repo']:<40} {s['quant']}{note} | {mem}{extra} | "
                     f"{'core' if s['core'] else 'optional'} | download {s['download_gb']} GB")
    lines.append(f"GPU budget ~{plan_['gpu_budget_gib']} / {g['total_gib']:.1f} GiB | host RAM ~{plan_['ram_need_gb']} GB | disk ~{plan_['disk_need_gb']} GB")
    for w in plan_["warnings"]:
        lines.append("  ! " + w)
    return "\n".join(lines)


if __name__ == "__main__":
    gp = list(COLAB_GPUS)
    print("| preset | " + " | ".join(gp) + " |")
    print("|---|" + "---|" * len(gp))
    for r in fit_table():
        print("| " + " | ".join(r) + " |")
