#!/usr/bin/env python3
"""Sanity-check a deployed reranker through your gateway: clearly relevant vs clearly irrelevant documents should be
well separated (relevant > ~0.8, irrelevant < ~0.2 for Qwen3-Reranker). Scores for near-duplicate candidates are
naturally compressed -- that is a property of the task, not necessarily a broken deployment.

  export COLAB_LLM_BASE_URL=https://xxxx.trycloudflare.com/v1   # from the notebook output
  export COLAB_LLM_API_KEY=...                                   # from the notebook output (never commit it)
  python tools/rerank_selftest.py
"""
import json, os, sys, urllib.request

base = os.environ.get("COLAB_LLM_BASE_URL", "").rstrip("/")
key = os.environ.get("COLAB_LLM_API_KEY", "")
if not base or not key:
    sys.exit("set COLAB_LLM_BASE_URL and COLAB_LLM_API_KEY first")
model = os.environ.get("COLAB_LLM_RERANK_MODEL", "qwen3-reranker-4b")
cases = [
    ("What is the capital of China?", ["The capital of China is Beijing.", "Python is a programming language.", "Bananas are yellow."]),
    ("吉隆坡晚上去哪里吃路边摊美食？", ["亚罗街夜市是吉隆坡最有名的夜间路边摊美食街。", "Python 入门教程：变量与循环。", "今天的股票市场小幅上涨。"]),
]
bad = 0
for q, docs in cases:
    req = urllib.request.Request(base + "/rerank", data=json.dumps({"model": model, "query": q, "documents": docs}).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    res = json.load(urllib.request.urlopen(req, timeout=60))["results"]
    scores = {r["index"]: r["relevance_score"] for r in res}
    print(q, {i: round(s, 3) for i, s in sorted(scores.items())})
    ok = scores[0] > 0.5 and scores[0] > max(scores[1], scores[2]) + 0.3
    bad += not ok
    print("  ->", "OK" if ok else "SUSPICIOUS: relevant doc not clearly separated")
sys.exit(1 if bad else 0)
