"""Execute deploy_stack_<gpu>.ipynb end to end on a machine WITHOUT a GPU, using fakes:
fake nvidia-smi / vllm / cloudflared (tests/fakes), a fake CosyVoice package for the real tts_server.py,
and the real gateway.py. Install/download cells are skipped; /content is redirected to a temp dir.
The first LLM start is forced to fail with a KV-cache OOM message to exercise the context-length ladder.
Run: python dryrun_notebook.py [h100|a100|a100-40gb|a100-fp8crash|a100-llm]   (default h100; never runs the cleanup cell's pkill on the shared box)
 h100           : H100 80GB fake, deploy_stack_h100.ipynb
 a100           : A100-80GB (cc 8.0) fake, deploy_stack_a100.ipynb; fake vLLM rejects nvfp4 KV / indexer fp8 like the real one
 a100-40gb      : A100-40GB fake: the notebook must stop at the GPU guard with the 40GB message (expected failure => PASS)
 a100-fp8crash  : A100 fake whose FP8-KV kernel crashes: the notebook must fall back to bf16 KV ('auto')
 a100-llm       : A100-80GB, deploy_llm_a100.ipynb (SERVICES_SET=llm): only the LLM starts, util 0.90, context stays 131072, no first-attempt failure"""
import os, sys, json, glob, shutil, tempfile, types, collections, traceback
import nbformat
HERE = os.path.dirname(os.path.abspath(__file__))
FAKES = os.path.join(HERE, "fakes")
SCEN = sys.argv[1] if len(sys.argv) > 1 else "h100"
if SCEN == "a100-llm":
    NB = os.path.join(HERE, "..", "..", "notebooks", "deploy_llm_a100.ipynb")
else:
    NB = os.path.join(HERE, "..", "..", "notebooks", "deploy_stack_%s.ipynb" % ("h100" if SCEN == "h100" else "a100"))
if SCEN != "h100":
    os.environ.update({"FAKE_GPU_NAME": "NVIDIA A100-SXM4-80GB", "FAKE_GPU_MIB": "81920", "FAKE_GPU_CC": "8.0"})
if SCEN == "a100-40gb":
    os.environ.update({"FAKE_GPU_NAME": "NVIDIA A100-SXM4-40GB", "FAKE_GPU_MIB": "40960"})
if SCEN == "a100-fp8crash":
    os.environ["FAKE_FP8KV_CRASH"] = "1"
TMP = tempfile.mkdtemp(prefix="stack-dryrun-")
ROOT = os.path.join(TMP, "content")
os.makedirs(ROOT); os.makedirs(f"{TMP}/gpu")
os.environ["PATH"] = FAKES + ":" + os.path.dirname(sys.executable) + ":" + os.environ["PATH"]
os.environ["FAKE_GPU_DIR"] = f"{TMP}/gpu"
if SCEN != "a100-llm":
    os.environ["FAKE_FAIL_FIRST"] = "qwen4-35b-a3b"   # llm-only: let 131072 succeed (0.90 memory share)
open(f"{TMP}/meminfo", "w").write("MemTotal:       175000000 kB\nMemAvailable:   170000000 kB\n")
for v in ("venv-gw", "venv-tts"):
    os.makedirs(f"{ROOT}/{v}/bin"); w = f"{ROOT}/{v}/bin/python"
    open(w, "w").write(f'#!/bin/sh\nexec {sys.executable} "$@"\n'); os.chmod(w, 0o755)

real_shutil = shutil
fake_shutil = types.ModuleType("shutil"); fake_shutil.__dict__.update(real_shutil.__dict__)
fake_shutil.disk_usage = lambda p: collections.namedtuple("u", "total used free")(600e9, 100e9, 500e9)

nb = nbformat.read(NB, as_version=4)
ns = {"__name__": "__main__"}
executed, skipped = [], []
try:
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code":
            continue
        src = c.source.replace("/content", ROOT).replace("/proc/meminfo", f"{TMP}/meminfo")
        if src.startswith("%%writefile"):
            first, body = src.split("\n", 1)
            open(first.split()[1], "w").write(body); executed.append(f"{i}:writefile"); continue
        if "AUDIO_DEPS" in src:          # install cell -> skip, emulate results
            ns["mods"] = {"vllm.tool_parsers.qwen4_engine_tool_parser": True, "vllm.reasoning.qwen4_engine_reasoning_parser": True,
                          "vllm.model_executor.models.qwen3_asr": True}
            skipped.append(f"{i}:install"); continue
        if "TTS_INSTALL_OK = False" in src:
            ns["TTS_INSTALL_OK"] = True; skipped.append(f"{i}:tts-install"); continue
        if "def download(" in src:
            ns["ASR_DL_OK"] = ns["TTS_DL_OK"] = True; ns["download"] = lambda *a, **k: None
            skipped.append(f"{i}:download"); continue
        if "STOP_NOW = False" in src:    # cleanup: run only in locked mode (never pkill on the shared box)
            exec(compile(src, f"cell{i}", "exec"), ns); executed.append(f"{i}:cleanup(locked)"); continue
        if "保活开始" in src:
            src = src.replace("time.sleep(60)", "raise KeyboardInterrupt")
        print(f"\n################ executing cell {i} ################", flush=True)
        exec(compile(src, f"cell{i}", "exec"), ns)
        executed.append(str(i))
        if "LLM_ID    =" in src:        # after config: redirect to fakes, shorter timeouts, free ports
            ns["PORTS"].update({"gateway": 18200, "llm": 18201, "embed": 18202, "rerank": 18203, "asr": 18204, "tts": 18205})
            ns["VLLM_BIN"] = os.path.join(FAKES, "vllm")
            ns["COSYVOICE_REPO"] = os.path.join(FAKES, "cosyvoice_fake")
            ns["LLM_TIMEOUT_S"] = ns["SVC_TIMEOUT_S"] = 90
            ns["shutil"] = fake_shutil
        if "gw_cfg =" in src:           # after tunnel: talk to the local gateway instead of trycloudflare
            print("dry-run: fake tunnel URL was", ns["PUBLIC_URL"])
            ns["PUBLIC_URL"] = f"http://127.0.0.1:{ns['PORTS']['gateway']}"; ns["BASE_URL"] = ns["PUBLIC_URL"] + "/v1"
    ok = True
except Exception:
    err = traceback.format_exc(); print(err); ok = False
    if SCEN == "a100-40gb":      # expected: fail fast at the GPU guard, nothing started
        started = glob.glob(f"{TMP}/gpu/args_*.jsonl")
        good = "A100 40GB" in err and "装不下" in err and not started
        print("EXPECTED-FAILURE CHECK:", "PASS" if good else "FAIL", "| services started:", started)
        sys.exit(0 if good else 1)
finally:
    for name in list(ns.get("PROCS", {})):
        ns["stop_proc"](name, wait_gpu=False)
print("\nexecuted:", executed, "\nskipped:", skipped)
res = ns.get("RESULTS", [])
fails = [n for n, r, _ in res if r is False]
print("acceptance:", [(n, r) for n, r, _ in res])
sf = f"{ROOT}/stack/state.json"
print("STATUS:", ns.get("STATUS"), "\nLLM attempts:", json.load(open(sf)).get("llm") if os.path.exists(sf) else None)
if SCEN != "h100":
    llm_args = [json.loads(l) for l in open(f"{TMP}/gpu/args_qwen4-35b-a3b.jsonl")]
    last = llm_args[-1]
    kv_used = last[last.index("--kv-cache-dtype") + 1]
    want_kv = "auto" if SCEN == "a100-fp8crash" else "fp8"
    checks = {"final kv == " + want_kv: kv_used == want_kv,
              "no nvfp4 / indexer fp8 flag in the winning command": "nvfp4" not in last and "--attention-config.indexer_kv_dtype" not in last,
              "no nvfp4 attempt ever made": all("nvfp4" not in a for a in llm_args)}
    if SCEN == "a100-llm":
        util = last[last.index("--gpu-memory-utilization") + 1]
        started = {os.path.basename(p)[5:-6] for p in glob.glob(f"{TMP}/gpu/args_*.jsonl")}  # args_<name>.jsonl
        checks.update({
            "gpu-memory-utilization == 0.90": util in ("0.90", "0.9"),
            "context stays 131072 (no downgrade)": last[last.index("--max-model-len") + 1] == "131072" and len(llm_args) == 1,
            "only the LLM process started": started == {"qwen4-35b-a3b"},
            "gateway SERVICES has only llm": set(ns.get("SERVICES", {})) == {"llm"},
        })
    else:
        checks["context ladder still works (first attempt 131072, final <= 65536)"] = (
            llm_args[0][llm_args[0].index("--max-model-len") + 1] == "131072"
            and int(last[last.index("--max-model-len") + 1]) <= 65536)
    print("A100 CHECKS:", checks); ok = ok and all(checks.values())
    print("LLM attempts (max_len, kv):", [(a[a.index("--max-model-len") + 1], a[a.index("--kv-cache-dtype") + 1]) for a in llm_args])
print("DRYRUN RESULT:", "PASS" if ok and not fails and res else f"FAIL ok={ok} fails={fails}")
print("temp dir:", TMP)
sys.exit(0 if ok and not fails and res else 1)
