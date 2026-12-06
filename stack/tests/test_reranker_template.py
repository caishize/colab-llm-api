"""Offline check that stack/qwen3_reranker.jinja renders exactly the prompt format Qwen3-Reranker was trained with
(official model-card format: system judge prompt, <Instruct>/<Query>/<Document> user turn, empty <think> block).
Run: python test_reranker_template.py   (needs only jinja2)"""
import os, sys
from jinja2 import Environment

HERE = os.path.dirname(os.path.abspath(__file__))
tpl = Environment().from_string(open(os.path.join(HERE, "..", "qwen3_reranker.jinja")).read())

PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct '
          'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
DEFAULT_INSTR = "Given a web search query, retrieve relevant passages that answer the query"


def official(instruction, query, doc):  # Qwen3-Reranker model card, format_instruction() + prefix/suffix
    return PREFIX + f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}" + SUFFIX


fails = []
def check(name, got, want):
    ok = got.rstrip("\n") == want.rstrip("\n")
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        print("--- got\n" + repr(got) + "\n--- want\n" + repr(want)); fails.append(name)

msgs = [{"role": "query", "content": "吉隆坡哪里好吃"}, {"role": "document", "content": "亚罗街夜市"}]
check("default instruction", tpl.render(messages=msgs), official(DEFAULT_INSTR, "吉隆坡哪里好吃", "亚罗街夜市"))
check("system message used as instruction",
      tpl.render(messages=[{"role": "system", "content": "Find the entity record"}] + msgs),
      official("Find the entity record", "吉隆坡哪里好吃", "亚罗街夜市"))
check("instruction variable", tpl.render(messages=msgs, instruction="X"), official("X", "吉隆坡哪里好吃", "亚罗街夜市"))
sys.exit(1 if fails else 0)
