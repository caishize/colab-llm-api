"""Run notebooks/deploy_configurable.ipynb end to end WITHOUT a GPU, once per scenario (GPU x preset/config).

Fakes: nvidia-smi / vllm / cloudflared (tests/fakes), fake CosyVoice + torch for the real tts_server.py, fake
faster_whisper for the real fw_server.py; the real planner.py and gateway.py. Install/download cells are skipped and
/content is redirected to a temp dir. The cleanup cell only runs in its locked mode (never pkill on this box).

  python dryrun_configurable.py            # all scenarios
  python dryrun_configurable.py t4-auto    # one scenario
"""
import collections, glob, json, os, shutil, sys, tempfile, traceback, types

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
FAKES = os.path.join(HERE, "fakes")
NB = os.path.join(HERE, "..", "..", "notebooks", "deploy_configurable.ipynb")
GPUS = {"T4": ("Tesla T4", 15360, "7.5"), "L4": ("NVIDIA L4", 23034, "8.9"), "A100-40GB": ("NVIDIA A100-SXM4-40GB", 40960, "8.0"),
        "A100-80GB": ("NVIDIA A100-SXM4-80GB", 81920, "8.0"), "H100": ("NVIDIA H100 80GB HBM3", 81559, "9.0"),
        "G4": ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 97887, "12.0")}

# scenario -> (gpu, preset, config, expected {served name: repo}, extra checks, fail-first LLM name)
SCENARIOS = {
    "a100-full": ("A100-80GB", "full-stack", None,
                  {"qwen4-35b-a3b": "Qwen4-35B-A3B-FP8", "qwen3-embedding-4b": None, "qwen3-reranker-4b": None,
                   "qwen3-asr-1.7b": None, "cosyvoice3-0.5b": None}, ["no_nvfp4", "kv=fp8", "ladder"], "qwen4-35b-a3b"),
    "h100-decision": ("H100", "decision-llm", None, {"qwen4-35b-a3b": "Qwen4-35B-A3B-FP8"}, ["kv=nvfp4", "util=0.90"], None),
    "g4-auto": ("G4", "auto", None, {"qwen4-35b-a3b": None, "qwen3-embedding-4b": None, "qwen3-reranker-4b": None,
                                     "qwen3-asr-1.7b": None, "cosyvoice3-0.5b": None}, ["kv=nvfp4"], None),
    "a100-40-decision-auto": ("A100-40GB", "decision-auto", None, {"qwen3-30b-a3b-instruct-2507": "Qwen3-30B-A3B-Instruct-2507-FP8"},
                              ["util=0.90", "no_nvfp4"], None),
    "l4-rag-small": ("L4", "rag-small", None, {"qwen3-8b": "Qwen3-8B-FP8", "qwen3-embedding-0.6b": None, "qwen3-reranker-0.6b": None}, [], None),
    "t4-auto": ("T4", "auto", None, {"qwen3-4b": "Qwen3-4B-AWQ", "qwen3-embedding-0.6b": None, "qwen3-reranker-0.6b": None},
                ["dtype=half"], None),
    "t4-voice": ("T4", "voice", None, {"faster-whisper-large-v3": None, "cosyvoice3-0.5b": None}, ["asr_roundtrip"], None),
    "h100-custom": ("H100", None, {"services": [
        {"role": "llm", "model": "qwen3-8b", "name": "decision", "context": 16384},
        {"role": "llm", "model": "someorg/tiny-chat", "size_gb": 2.0, "kv_bytes_per_token": 65536, "name": "tiny"},
        {"role": "embed", "model": "qwen3-embedding-0.6b"}]},
        {"decision": "Qwen3-8B-FP8", "tiny": "tiny-chat", "qwen3-embedding-0.6b": None}, ["two_llms"], None),
    "a100-40-full-reject": ("A100-40GB", "full-stack", None, None, ["reject"], None),
    "t4-qwen4-reject": ("T4", "decision-llm", None, None, ["reject"], None),
}


def run_scenario(name):
    gpu, preset, config, expect, checks, fail_first = SCENARIOS[name]
    gname, mib, cc = GPUS[gpu]
    TMP = tempfile.mkdtemp(prefix=f"cfg-dryrun-{name}-")
    ROOT = os.path.join(TMP, "content")
    os.makedirs(ROOT); os.makedirs(f"{TMP}/gpu")
    env_backup = dict(os.environ)
    os.environ.update({"FAKE_GPU_NAME": gname, "FAKE_GPU_MIB": str(mib), "FAKE_GPU_CC": cc, "FAKE_GPU_DIR": f"{TMP}/gpu",
                       "PATH": FAKES + ":" + os.path.dirname(sys.executable) + ":" + env_backup["PATH"]})
    os.environ.pop("FAKE_FAIL_FIRST", None)
    if fail_first:
        os.environ["FAKE_FAIL_FIRST"] = fail_first
    open(f"{TMP}/meminfo", "w").write("MemTotal:       175000000 kB\nMemAvailable:   170000000 kB\n")
    for v, extra in (("venv-gw", ""), ("venv-tts", ""), ("venv-fw", f"PYTHONPATH={FAKES}/fw_fake "), ("venv-vllm", "")):
        os.makedirs(f"{ROOT}/{v}/bin")
        w = f"{ROOT}/{v}/bin/python"
        open(w, "w").write(f'#!/bin/sh\n{extra}exec {sys.executable} "$@"\n'); os.chmod(w, 0o755)
    fake_shutil = types.ModuleType("shutil"); fake_shutil.__dict__.update(shutil.__dict__)
    fake_shutil.disk_usage = lambda p: collections.namedtuple("u", "total used free")(600e9, 100e9, 500e9)
    nb = nbformat.read(NB, as_version=4)
    ns = {"__name__": "__main__"}
    err, ok = "", True
    try:
        for i, c in enumerate(nb.cells):
            if c.cell_type != "code":
                continue
            src = c.source.replace("/content", ROOT).replace("/proc/meminfo", f"{TMP}/meminfo")
            if src.startswith("%%writefile"):
                first, body = src.split("\n", 1)
                open(first.split()[1], "w").write(body); continue
            if "AUDIO_DEPS" in src:
                ns["mods"] = {"vllm.tool_parsers.qwen4_engine_tool_parser": True, "vllm.reasoning.qwen4_engine_reasoning_parser": True,
                              "vllm.model_executor.models.qwen3_asr": True}
                continue
            if "TTS_INSTALL_OK = False" in src:
                ns["TTS_INSTALL_OK"] = True; continue
            if "def download(" in src:
                ns["download"] = lambda *a, **k: None
                ns["DL_OK"] = {s["key"]: True for s in ns["SVCS"]}; continue
            if "STOP_NOW = False" in src:
                exec(compile(src, f"cell{i}", "exec"), ns); continue
            if "保活开始" in src:
                src = src.replace("time.sleep(60)", "raise KeyboardInterrupt")
            exec(compile(src, f"cell{i}", "exec"), ns)
            if "PRESET =" in src:
                ns.update(PRESET=preset, CONFIG=config, PORT_BASE=18300, VLLM_BIN=os.path.join(FAKES, "vllm"),
                          COSYVOICE_REPO=os.path.join(FAKES, "cosyvoice_fake"), LLM_TIMEOUT_S=90, SVC_TIMEOUT_S=90, shutil=fake_shutil)
            if "gw_cfg =" in src:
                ns["PUBLIC_URL"] = f"http://127.0.0.1:{ns['GW_PORT']}"; ns["BASE_URL"] = ns["PUBLIC_URL"] + "/v1"
    except Exception:
        err = traceback.format_exc(); ok = False
    finally:
        for p in list(ns.get("PROCS", {})):
            ns["stop_proc"](p, wait_gpu=False)
        os.environ.clear(); os.environ.update(env_backup)
    res = {}
    if "reject" in checks:
        started = glob.glob(f"{TMP}/gpu/args_*.jsonl")
        res["rejected before any download/start"] = (not ok and "放不进这张卡" in err and not started and "DL_OK" not in ns)
        res["message names presets that fit"] = "Presets that fit" in err
        print(err.strip().splitlines()[-1][:400])
        return res
    if not ok:
        print(err)
        return {"notebook ran": False}
    results = ns.get("RESULTS", [])
    res["acceptance has no failures"] = bool(results) and not [n for n, r, _ in results if r is False]
    res["acceptance skipped nothing"] = not [n for n, r, _ in results if r is None]
    served = {sv["id"]: sv["root"] for sv in ns["SERVICES"].values()}
    res["services == expected"] = set(served) == set(expect)
    for n, repo_part in expect.items():
        if repo_part:
            res[f"{n} uses {repo_part}"] = repo_part in (served.get(n) or "")
    args = {os.path.basename(p)[5:-6]: [json.loads(l) for l in open(p)] for p in glob.glob(f"{TMP}/gpu/args_*.jsonl")}
    llm = next((s for s in ns["SVCS"] if s["role"] == "llm"), None)
    if llm:
        la = args[llm["name"]]
        last = la[-1]
        kv = last[last.index("--kv-cache-dtype") + 1]
        if "no_nvfp4" in checks:
            res["no nvfp4 / indexer fp8 attempted"] = all("nvfp4" not in a and "--attention-config.indexer_kv_dtype" not in a for a in la)
        for c in checks:
            if c.startswith("kv="):
                want = c[3:]
                res[f"KV {want} ({'first attempt' if want == 'nvfp4' else 'final'})"] = (la[0][la[0].index("--kv-cache-dtype") + 1] == want
                                                                                        if want == "nvfp4" else kv == want)
            if c.startswith("util="):
                res[f"util {c[5:]}"] = last[last.index("--gpu-memory-utilization") + 1] == c[5:]
        if "ladder" in checks:
            res["context ladder 131072 -> 65536"] = [a[a.index("--max-model-len") + 1] for a in la] == ["131072", "65536"]
        if "dtype=half" in checks:
            res["--dtype half on every vLLM process (sm_75)"] = all("--dtype" in a[-1] and a[-1][a[-1].index("--dtype") + 1] == "half"
                                                                    for a in args.values())
    if "asr_roundtrip" in checks:
        res["ASR round trip passed"] = any(n.startswith("语音识别回环") and r for n, r, _ in results)
    if "two_llms" in checks:
        res["two chat models behind one gateway"] = sum(1 for sv in ns["SERVICES"].values() if sv["role"] == "chat") == 2
    return res


if __name__ == "__main__":
    names = sys.argv[1:] or list(SCENARIOS)
    allok = True
    for n in names:
        print(f"\n==================== {n} ====================", flush=True)
        r = run_scenario(n)
        good = bool(r) and all(r.values())
        allok &= good
        for k, v in r.items():
            print(("  PASS " if v else "  FAIL ") + k)
        print("SCENARIO", n, "PASS" if good else "FAIL", flush=True)
    print("\nDRYRUN RESULT:", "PASS" if allok else "FAIL")
    sys.exit(0 if allok else 1)
