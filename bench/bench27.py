#!/usr/bin/env python3
"""OpenAI-compatible chat decode benchmark: chat, code, and edit mixes via /v1/chat/completions.

  chat: 6 mixed prompts, temperature 1.0 / top_p 0.95, max 700 tokens (realistic sampled chat)
  code: 6 coding prompts, greedy (temperature 0), thinking off, max 700 tokens
  edit: 3 C++ source editing prompts (~2.4K tokens each), greedy, thinking off, max 1500 tokens

Primary metrics (`tg_tps`, `ttft_med_ms`, `ttft_p95_ms`, `itl_med_ms`) are measured client-side
from SSE token arrival timestamps identically across all OpenAI-compatible endpoints:
  tg_tps = sum(completion_tokens - 1) / sum(t_last_tok - t_first_tok)

Server-reported metrics (`srv_tg_tps`, `ttft_srv_med_ms`, `accept`) are recorded alongside when
the endpoint exposes `timings`.

usage: bench27.py LABEL [chat,code,edit]
env DUMP=FILE appends each response (label, mix, index, text) as JSON lines to compare greedy outputs.
"""
import json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import chat_post_ttft, memavail, ttft_stats

CHAT = [
    "Write a Python function that parses an ISO-8601 duration string like 'P3DT4H12M' into a timedelta, with tests.",
    "Explain the difference between optimistic and pessimistic locking in databases, with a concrete example of each.",
    "Write a bash script that finds the 10 largest files under a directory, excluding .git, and prints human-readable sizes.",
    "Refactor this JavaScript into async/await and explain the changes:\nfunction load(u,cb){fetch(u).then(r=>r.json()).then(d=>cb(null,d)).catch(e=>cb(e))}",
    "Write a Go HTTP handler that accepts a JSON body {\"items\":[...]} and returns the count and the sum of numeric items, with error handling.",
    "Summarize the CAP theorem and then argue which two properties a shopping-cart service should prioritize.",
]
CODE = [
    "Write a Python class LRUCache with get/put in O(1) using a dict and a doubly linked list, with docstrings and pytest tests.",
    "Implement a Go function that merges overlapping intervals ([][2]int), sorts by start, and include table-driven tests.",
    "Write a TypeScript function debounce<T extends (...args:any[])=>void>(fn:T, ms:number) with cancel() and flush(), plus Jest tests.",
    "Write a Rust function that parses a CSV line with quoted fields (commas and escaped quotes inside quotes) into Vec<String>, with unit tests.",
    "Refactor this Python into a dataclass-based design with type hints and explain each change:\nclass P:\n def __init__(s,n,a): s.n=n; s.a=a\n def older(s,o): return s.a>o.a\n def __repr__(s): return 'P('+s.n+','+str(s.a)+')'",
    "Write a SQL schema for orders, order_items and products, then a query returning the top 5 products by revenue in the last 30 days, with indexes.",
]


def _edit_slice(text, inc_end, start_line, end_line):
    lines = text.splitlines(True)
    head = "".join(lines[:inc_end]).rstrip("\n")
    body = "".join(lines[start_line - 1:end_line]).strip("\n")
    return (head + "\n\n" + body) if head else body


def _edit_tasks():
    ed = os.environ.get("TALUS_EDITSRC_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "editsrc"))
    specs = [
        (
            "sampling.cpp", 15, 448, 688,
            "Add a short doc comment above every function that lacks one. Output the complete updated file, nothing else.",
        ),
        (
            "speculative.cpp", 11, 2286, 2529,
            "Change every `std::invalid_argument` to `std::runtime_error` and prefix each error message with `[spec] `. Output the complete updated file, nothing else.",
        ),
        (
            "llama-batch.cpp", 13, 989, 1151,
            "Change every `LLAMA_LOG_DEBUG` call to `LLAMA_LOG_INFO` and prefix each format string with `[batch] `. Output the complete updated file, nothing else.",
        ),
    ]
    out = []
    for fname, inc_end, start_line, end_line, ask in specs:
        src = _edit_slice(open(os.path.join(ed, fname)).read(), inc_end, start_line, end_line)
        out.append(f"Here is a C++ source file:\n```cpp\n{src}\n```\n{ask}")
    return out


if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    mixes = (sys.argv[2] if len(sys.argv) > 2 else "chat,code").split(",")
    EDIT = _edit_tasks() if "edit" in mixes else []

    for mix in mixes:
        tasks = CHAT if mix == "chat" else (EDIT if mix == "edit" else CODE)
        total_comp = 0
        decode_tok = 0
        decode_ms = 0.0
        srv_tok = 0
        srv_ms = 0.0
        dn = da = 0
        tf = []
        tfs = []
        itls = []
        for i, t in enumerate(tasks):
            max_tok = 700 if mix != "edit" else 1500
            temp = 1.0 if mix == "chat" else 0.0
            top_p = 0.95 if mix == "chat" else None
            r = chat_post_ttft(
                [{"role": "user", "content": t}],
                max_tokens=max_tok,
                temperature=temp,
                top_p=top_p,
                seed=i,
                enable_thinking=False,
            )
            c = r["_client"]
            s = r["_server"]
            tf.append(c["ttft_ms"])
            tfs.append(s["prompt_ms"])
            if c["itl_ms"] is not None:
                itls.append(c["itl_ms"])
            if os.environ.get("DUMP"):
                with open(os.environ["DUMP"], "a") as df:
                    df.write(json.dumps({
                        "label": label, "mix": mix, "i": i,
                        "text": r["choices"][0]["message"].get("content"),
                        "reasoning": r["choices"][0]["message"].get("reasoning_content"),
                    }) + "\n")
            total_comp += c["completion_tokens"] or 0
            if c["decode_tokens"] and c["decode_ms"] and c["decode_ms"] > 0:
                decode_tok += c["decode_tokens"]
                decode_ms += c["decode_ms"]
            if s["predicted_n"] and s["predicted_ms"] and s["predicted_ms"] > 0:
                srv_tok += s["predicted_n"]
                srv_ms += s["predicted_ms"]
            dn += s["draft_n"] or 0
            da += s["draft_accepted"] or 0

        tg_tps = round(decode_tok / (decode_ms / 1000.0), 2) if decode_ms > 0 else None
        srv_tg_tps = round(srv_tok / (srv_ms / 1000.0), 2) if srv_ms > 0 else None
        ttft_med, ttft_p95 = ttft_stats(tf)
        rec = {
            "label": label,
            "test": mix,
            "timing_mode": "client_sse",
            "tg_tps": tg_tps,
            "srv_tg_tps": srv_tg_tps,
            "itl_med_ms": ttft_stats(itls)[0],
            "tokens": total_comp,
            "accept": round(da / dn, 3) if dn else None,
            "mem": memavail(),
            "time": time.strftime("%F %T"),
            "ttft_med_ms": ttft_med,
            "ttft_p95_ms": ttft_p95,
            "ttft_srv_med_ms": ttft_stats(tfs)[0],
            "ttft_n": sum(x is not None for x in tf),
        }
        print(json.dumps(rec), flush=True)
        with open(os.environ.get("TALUS_RESULTS_JSONL", "results.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
