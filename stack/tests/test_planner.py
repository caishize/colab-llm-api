"""Offline unit tests for stack/planner.py: every preset on every Colab GPU, rejection messages, quant / dtype /
KV choices, custom models, config parsing. Plain script (no pytest needed): python test_planner.py"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import planner as P   # noqa: E402

G = P.COLAB_GPUS
FAILS = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  -- {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def plan(preset=None, gpu="A100-80GB", **kw):
    cfg = kw.pop("config", None) or {"preset": preset}
    return P.plan(cfg, G[gpu], **kw)


def reject(cfg, gpu, **kw):
    try:
        P.plan(cfg, G[gpu] if isinstance(gpu, str) else gpu, **kw)
        return None
    except P.PlanError as e:
        return str(e)


def llm(p):
    return [s for s in p["services"] if s["role"] == "llm"]


# ---------------------------------------------------------------- 1. preset x GPU matrix (the documented fit table)
EXPECT = {   # preset -> GPU -> (llm catalog key, quant, context) | "ok" (no LLM) | None (rejected)
    "full-stack": {"T4": None, "L4": None, "A100-40GB": None, "A100-80GB": ("qwen4-35b-a3b", "fp8", 131072),
                   "H100": ("qwen4-35b-a3b", "fp8", 131072), "G4": ("qwen4-35b-a3b", "fp8", 131072)},
    "decision-llm": {"T4": None, "L4": None, "A100-40GB": None, "A100-80GB": ("qwen4-35b-a3b", "fp8", 131072),
                     "H100": ("qwen4-35b-a3b", "fp8", 131072), "G4": ("qwen4-35b-a3b", "fp8", 131072)},
    "decision-auto": {"T4": ("qwen3-8b", "awq", 32768), "L4": ("qwen3-8b", "fp8", 32768),
                      "A100-40GB": ("qwen3-30b-a3b-instruct-2507", "fp8", 32768), "A100-80GB": ("qwen4-35b-a3b", "fp8", 131072),
                      "H100": ("qwen4-35b-a3b", "fp8", 131072), "G4": ("qwen4-35b-a3b", "fp8", 131072)},
    "voice": {g: "ok" for g in G},
    "rag-mid": {"T4": None, "L4": None, "A100-40GB": ("qwen3-30b-a3b", "gptq-moe", 32768),
                "A100-80GB": ("qwen3-30b-a3b-instruct-2507", "fp8", 65536), "H100": ("qwen3-30b-a3b-instruct-2507", "fp8", 65536),
                "G4": ("qwen3-30b-a3b-instruct-2507", "fp8", 65536)},
    "rag-small": {"T4": ("qwen3-4b", "awq", 32768), **{g: ("qwen3-8b", "fp8", 32768) for g in ("L4", "A100-40GB", "A100-80GB", "H100", "G4")}},
    "llm-small": {"T4": ("qwen3-8b", "awq", 32768), **{g: ("qwen3-8b", "fp8", 32768) for g in ("L4", "A100-40GB", "A100-80GB", "H100", "G4")}},
    "auto": {"T4": ("qwen3-4b", "awq", 32768), "L4": ("qwen3-8b", "fp8", 32768), "A100-40GB": ("qwen3-30b-a3b", "gptq-moe", 32768),
             "A100-80GB": ("qwen4-35b-a3b", "fp8", 131072), "H100": ("qwen4-35b-a3b", "fp8", 131072), "G4": ("qwen4-35b-a3b", "fp8", 131072)},
}
check("every preset is covered by the matrix", set(EXPECT) == set(P.PRESETS), sorted(set(P.PRESETS) ^ set(EXPECT)))
for pn, row in EXPECT.items():
    for gk, want in row.items():
        msg = reject({"preset": pn}, gk)
        if want is None:
            check(f"{pn} on {gk}: rejected", msg is not None)
            continue
        if msg:
            check(f"{pn} on {gk}: fits", False, msg); continue
        p = plan(pn, gk)
        if want == "ok":
            check(f"{pn} on {gk}: fits, no LLM", not llm(p))
        else:
            got = [(s["catalog"], s["quant"], s["context"]) for s in llm(p)]
            check(f"{pn} on {gk}: {want}", got == [want], got)
        check(f"{pn} on {gk}: GPU budget <= GPU memory", p["gpu_budget_gib"] <= G[gk]["total_gib"] + 0.05,
              f"{p['gpu_budget_gib']} > {G[gk]['total_gib']}")
        check(f"{pn} on {gk}: LLM share <= {P.LLM_SHARE_CAP}", all(s["util"] <= P.LLM_SHARE_CAP for s in llm(p)))
        check(f"{pn} on {gk}: unique ports", len({s["port"] for s in p["services"]}) == len(p["services"]))
        check(f"{pn} on {gk}: no service dropped", not p["dropped"], p["dropped"])

table = P.fit_table()
check("fit_table has one row per preset and one column per GPU", len(table) == len(P.PRESETS) and all(len(r) == len(G) + 1 for r in table))

# ---------------------------------------------------------------- 2. rejection messages are actionable
m = reject({"preset": "full-stack"}, "A100-40GB")
check("A100-40 full-stack: names the model", m and "qwen4-35b-a3b" in m, m)
check("A100-40 full-stack: lists presets that fit", m and "Presets that fit A100-40GB:" in m and "decision-auto" in m, m)
check("A100-40 full-stack: names bigger GPUs", m and "This config fits on: A100-80GB, H100, G4" in m, m)
m = reject({"preset": "decision-llm"}, "T4")
check("T4 qwen4: says compute capability", m and "compute capability" in m and "7.5" in m, m)
m = reject({"preset": "full-stack"}, {"name": "", "total_gib": 0, "cc": None})
check("no GPU: tells you to pick a runtime", m and "Change runtime type" in m, m)

# ---------------------------------------------------------------- 3. quant / dtype / KV per GPU generation
p = plan("full-stack", "A100-80GB")
q = llm(p)[0]
check("A100-80 full-stack: LLM share 0.57-0.58", 0.57 <= q["util"] <= 0.58, q["util"])
check("A100-80 full-stack: KV ladder fp8 -> auto (no nvfp4 on sm_80)", q["kv_ladder"] == ["fp8", "auto"], q["kv_ladder"])
check("A100-80 full-stack: Marlin FP8 note", "Marlin" in q["quant_note"], q["quant_note"])
check("A100-80 full-stack: five services", [s["key"] for s in p["services"]] == ["llm", "embed", "rerank", "asr", "tts"])
check("A100-80 full-stack: ASR via vLLM with faster-whisper fallback", p["services"][3]["engine"] == "vllm" and p["services"][3].get("fallback"))
check("A100-80 full-stack: pooling shares 0.13 / ASR 0.08", [s.get("util") for s in p["services"][1:4]] == [0.13, 0.13, 0.08],
      [s.get("util") for s in p["services"][1:4]])
p = plan("full-stack", "H100")
check("H100: KV ladder nvfp4 -> fp8 -> auto", llm(p)[0]["kv_ladder"] == ["nvfp4", "fp8", "auto"], llm(p)[0]["kv_ladder"])
check("H100: native FP8", llm(p)[0]["quant_note"] == "native FP8")
p = plan("decision-llm", "H100")
check("decision-llm H100: share 0.90, 131072", llm(p)[0]["util"] == 0.9 and llm(p)[0]["context"] == 131072, (llm(p)[0]["util"], llm(p)[0]["context"]))
p = plan("auto", "T4")
check("T4: --dtype half on every vLLM service", all("--dtype" in s["args"] and s["args"][s["args"].index("--dtype") + 1] == "half"
                                                    for s in p["services"] if s["engine"] == "vllm"))
check("T4: AWQ note says slow sm_75", "sm_75" in llm(p)[0]["quant_note"])
p = plan("voice", "T4")
check("T4 voice: Qwen3-ASR replaced by faster-whisper-large-v3", [s["catalog"] for s in p["services"]] == ["faster-whisper-large-v3", "cosyvoice3-0.5b"],
      [s["catalog"] for s in p["services"]])
check("T4 voice: warning explains the swap", any("faster-whisper" in w for w in p["warnings"]))
p = plan("voice", "L4")
check("L4 voice: Qwen3-ASR via vLLM", p["services"][0]["catalog"] == "qwen3-asr-1.7b")
p = plan("llm-small", "L4")
check("L4 llm-small: no --dtype half on sm_89", "--dtype" not in llm(p)[0]["args"])
check("qwen4 fast alias", "qwen4-35b-a3b-fast" in plan("decision-llm", "H100")["services"][0]["aliases"])

# ---------------------------------------------------------------- 4. explicit config
cfg = {"services": [{"role": "chat", "model": "qwen3-8b", "quant": "awq", "context": 8192, "name": "brain", "aliases": ["decider"]},
                    {"role": "embedding", "model": "Qwen/Qwen3-Embedding-0.6B"}]}
p = P.plan(cfg, G["L4"])
s0 = p["services"][0]
check("role aliases (chat/embedding) normalised", [s["role"] for s in p["services"]] == ["llm", "embed"])
check("forced quant awq honoured", s0["quant"] == "awq" and s0["repo"] == "Qwen/Qwen3-8B-AWQ", (s0["quant"], s0["repo"]))
check("explicit context honoured", s0["context"] == 8192, s0["context"])
check("custom name + aliases + fast alias", s0["name"] == "brain" and s0["aliases"] == ["decider", "brain-fast"], s0["aliases"])
check("HF repo id of a catalog model resolves", p["services"][1]["catalog"] == "qwen3-embedding-0.6b" and p["services"][1]["dims"] == 1024)
m = reject({"services": [{"role": "llm", "model": "qwen3-8b", "quant": "nvfp4"}]}, "H100")
check("unknown quant variant rejected", m and "no 'nvfp4' variant" in m, m)
m = reject({"services": [{"role": "llm", "model": "qwen3-8b", "memory": 0.5, "min_context": 262144}]}, "L4")
check("min_context too large rejected", m is not None)
m = reject({"services": [{"role": "llm", "model": "qwen3-embedding-4b"}]}, "H100")
check("wrong role for model rejected", m and "is a embed model" in m, m)
m = reject({"services": [{"role": "vision", "model": "x"}]}, "H100")
check("unknown role rejected", m and "unknown role" in m, m)
try:
    P.load_config({"preset": "nope"}); ok = False
except P.PlanError as e:
    ok = "unknown preset" in str(e)
check("unknown preset rejected", ok)
try:
    P.load_config({}); ok = False
except P.PlanError:
    ok = True
check("empty config rejected", ok)
m = reject({"services": [{"role": "llm", "model": "qwen3-8b", "name": "x"}, {"role": "llm", "model": "qwen3-4b", "name": "x"}]}, "A100-80GB")
check("duplicate model name rejected", m and "used by two services" in m, m)
p = P.plan({"services": [{"role": "llm", "model": "qwen3-8b"}, {"role": "llm", "model": "qwen3-4b"}]}, G["A100-80GB"])
check("two LLMs: second key llm2, equal split of the rest",
      [s["key"] for s in p["services"]] == ["llm", "llm2"] and p["services"][0]["util"] == p["services"][1]["util"],
      [(s["key"], s.get("util")) for s in p["services"]])
p = P.plan({"services": [{"role": "embed", "model": "qwen3-embedding-0.6b"}, {"role": "embed", "model": "qwen3-embedding-4b"}]}, G["H100"])
check("two embedders: OpenAI alias text-embedding-3-small kept only once",
      sum("text-embedding-3-small" in s["aliases"] for s in p["services"]) == 1)
cfg = P.load_config(text=json.dumps({"preset": "voice"}))
check("load_config from JSON text", cfg == {"preset": "voice"})
check("load_config: services win over preset", P.load_config({"services": [{"role": "tts", "model": "cosyvoice3-0.5b"}]}, preset="auto").get("preset") is None)

# ---------------------------------------------------------------- 5. optional services, host RAM, disk
cfg = {"services": [{"role": "llm", "model": "qwen4-35b-a3b", "memory": 0.80}, {"role": "embed", "model": "qwen3-embedding-4b"},
                    {"role": "asr", "model": "qwen3-asr-1.7b"}, {"role": "tts", "model": "cosyvoice3-0.5b"}]}
p = P.plan(cfg, G["A100-80GB"])
check("tight: optional ASR/TTS dropped, embed kept", [s["key"] for s in p["services"]] == ["llm", "embed"] and len(p["dropped"]) == 2,
      ([s["key"] for s in p["services"]], p["dropped"]))
cfg["services"][3]["optional"] = False
cfg["services"][2]["optional"] = False
check("optional=False keeps the service and fails instead", reject(cfg, "A100-80GB") is not None)
m = reject({"preset": "decision-llm"}, "H100", ram_gib=12)
check("host RAM too small rejected with High-RAM hint", m and "High-RAM" in m, m)
m = reject({"preset": "full-stack"}, "H100", disk_gb=60)
check("disk too small rejected", m and "local disk" in m, m)
check("enough RAM/disk passes", reject({"preset": "full-stack"}, "H100", ram_gib=170, disk_gb=200) is None)

# ---------------------------------------------------------------- 6. custom models
cfg = {"services": [{"role": "llm", "model": "someorg/tiny-chat", "size_gb": 2.0, "kv_bytes_per_token": 65536, "name": "tiny"}]}
p = P.plan(cfg, G["L4"])
check("custom LLM with size_gb + kv_bytes_per_token", p["services"][0]["repo"] == "someorg/tiny-chat" and p["services"][0]["context"] == 32768,
      p["services"][0])
check("custom LLM without kv_bytes_per_token rejected", reject({"services": [{"role": "llm", "model": "a/b", "size_gb": 2}]}, "L4") is not None)
check("unknown model without sizes rejected", "not in the catalog" in (reject({"services": [{"role": "llm", "model": "a/b"}]}, "L4") or ""))
check("needs_hf_lookup: unknown repo yes, catalog repo / size_gb no",
      P.needs_hf_lookup({"model": "a/b"}) and not P.needs_hf_lookup({"model": "Qwen/Qwen3-8B-AWQ"}) and not P.needs_hf_lookup({"model": "a/b", "size_gb": 1}))
api = {"siblings": [{"rfilename": "model-00001.safetensors", "size": 6_000_000_000}, {"rfilename": "config.json", "size": 1000}],
       "cardData": {"license": "apache-2.0"}}
conf = {"architectures": ["LlamaForCausalLM"], "num_hidden_layers": 32, "num_key_value_heads": 8, "hidden_size": 4096,
        "num_attention_heads": 32, "max_position_embeddings": 131072, "torch_dtype": "bfloat16"}
e = P.entry_from_hf("org/llama-ish", "llm", api, conf)
check("entry_from_hf: bf16, KV bytes 2*32*8*128*2", e["variants"][0]["quant"] == "bf16" and e["kv_bytes_per_token"]["auto"] == 131072)
p = P.plan({"services": [{"role": "llm", "model": "org/llama-ish"}]}, G["L4"], custom_entries={"org/llama-ish": e})
check("custom HF entry plans on L4", llm(p)[0]["repo"] == "org/llama-ish" and llm(p)[0]["context"] >= 8192, llm(p)[0].get("context"))
check("custom bf16 entry rejected on T4 (no bf16 on sm_75)",
      reject({"services": [{"role": "llm", "model": "org/llama-ish"}]}, "T4", custom_entries={"org/llama-ish": e}) is not None)
conf_q = dict(conf, quantization_config={"quant_method": "awq"})
check("entry_from_hf: detects awq", P.entry_from_hf("org/x-awq", "llm", api, conf_q)["variants"][0]["quant"] == "awq")
try:
    P.entry_from_hf("org/empty", "llm", {"siblings": []}, conf); ok = False
except P.PlanError as ex:
    ok = "size_gb" in str(ex)
check("entry_from_hf: no weights -> asks for size_gb", ok)

# ---------------------------------------------------------------- 7. catalog sanity
for k, e in P.CATALOG.items():
    for v in e["variants"]:
        check(f"catalog {k}/{v['quant']}: known quant + sizes", v["quant"] in P.QUANT_MIN_CC and v["download_gb"] > 0 and v["weights_gib"] > 0)
    if e["role"] == "llm":
        check(f"catalog {k}: kv_bytes_per_token", e.get("kv_bytes_per_token", {}).get("auto", 0) > 0)
    if e.get("fallback"):
        check(f"catalog {k}: fallback exists", e["fallback"] in P.CATALOG)
for pn, pr in P.PRESETS.items():
    for alt in pr.get("alternatives", [pr.get("services")]):
        check(f"preset {pn}: models in catalog", all(s["model"] in P.CATALOG for s in alt))

print("\nPLANNER TESTS:", "PASS" if not FAILS else f"FAIL ({len(FAILS)}): {FAILS}")
sys.exit(1 if FAILS else 0)
