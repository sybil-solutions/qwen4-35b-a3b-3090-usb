#!/usr/bin/env python3
"""bench.py - speed cells for the Strata server on the mini (HOM-496).

Every prompt is unique and cold (nonce first line + a random slice of public-domain prose), so prefill is never a
cache hit.  No output caps are sent anywhere: prompts ask for an answer that ends on its own.

  bench.py cell  --ctx 8000 --conc 1 --task prose --out RUN_DIR [--waves 3] [--warm 1]
  bench.py ladder --sizes 1000,4000,8000,... --out RUN_DIR         (needle question per size)

Per stream: prefill = prompt_tokens / client TTFT, decode = (completion_tokens - 1) / (last - first token time).
Aggregate decode of a wave = all output tokens / (latest last-token time - earliest first-token time).
"""
import argparse, glob, json, os, random, re, threading, time, urllib.request

BASE = os.environ.get("Q4_BASE", "http://127.0.0.1:8097")
MODEL = "qwen4-35b-a3b-exl3-mcg-k3-q4lite"
ENGINE_LOG = os.path.expanduser("~/q4speed/logs/engine.log")
CORPUS_DIR = os.path.expanduser("~/q4speed/corpus")
_corpus = None
_cpt = None  # characters per token, measured once through the server's own tokenizer


def corpus():
    global _corpus
    if _corpus is None:
        parts = []
        for p in sorted(glob.glob(CORPUS_DIR + "/pg*.txt")):
            t = open(p, encoding="utf-8", errors="ignore").read()
            a = t.find("*** START OF"); b = t.find("*** END OF")
            parts.append(t[t.find("\n", a) + 1 if a >= 0 else 0: b if b >= 0 else len(t)])
        _corpus = re.sub(r"\n{3,}", "\n\n", "\n\n".join(parts).replace("\r", ""))
    return _corpus


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def count_tokens(content):
    return post("/v1/messages/count_tokens", {"model": MODEL, "messages": [{"role": "user", "content": content}]})["input_tokens"]


def cpt():
    global _cpt
    if _cpt is None:
        sample = corpus()[200000:260000]
        _cpt = len(sample) / max(1, count_tokens(sample) - 12)
    return _cpt


TAILS = {
    "prose": "\n\nEND OF EXCERPT.\nWrite about 300 words of flowing prose describing what happens in the last scene of the "
             "excerpt above and what it suggests about the people in it, then stop.",
    "code": "\n\nEND OF EXCERPT.\nIgnore the story. Write a complete, commented Python module implementing an LRU cache "
            "class with get, put, delete and a small self-test under __main__, then stop.",
    "needle": "\n\nEND OF EXCERPT.\nQuestion: What exact five-digit retrieval code was stated in the archive note inside "
              "the excerpt? Respond with only the digits.",
}


PANEL = [  # zero-context prose panel (fixed, seeded order): the headline decode cell
    "Write about 400 words of flowing prose on how a lighthouse keeper spends a winter storm night, then stop.",
    "Explain in about 400 words of plain prose why the Roman Republic turned into an empire, then stop.",
    "Write about 400 words describing how bread dough changes from mixing to baking, in plain prose, then stop.",
    "Describe in about 400 words of prose how a river shapes a valley over ten thousand years, then stop.",
    "Write about 400 words of prose on what makes a good neighbour in a small apartment building, then stop.",
    "Explain in about 400 words of prose how sailors navigated before satellites, then stop.",
    "Write about 400 words of prose about a day in the life of a night-shift nurse, then stop.",
    "Explain in about 400 words of prose how a bicycle stays upright while moving, then stop.",
]


def make_prompt(target_tokens, seed, task, exact=False):
    """A unique prompt of about target_tokens (server-rendered).  Returns (content, needle_code)."""
    rng = random.Random(seed)
    if target_tokens < 200:   # zero context: one panel prompt behind a unique nonce line
        return "[session %08x-%016x]\n%s" % (seed & 0xffffffff, rng.getrandbits(64), PANEL[(seed // 1000) % len(PANEL)]), 0
    text = corpus()
    head = "[session %08x-%016x]\nRead the excerpt, then follow the instruction after END OF EXCERPT.\n\n" % (seed & 0xffffffff, rng.getrandbits(64))
    tail = TAILS[task]
    code = rng.randint(10000, 99999)
    note = "\n\n[Archive note: the retrieval code for this session is %d.]\n\n" % code
    frac = rng.uniform(0.15, 0.85)

    def build(nchars, off):
        body = text[off: off + nchars]
        if task == "needle":
            cut = body.find("\n\n", int(len(body) * frac))
            cut = cut if cut >= 0 else int(len(body) * frac)
            body = body[:cut] + note + body[cut:].lstrip("\n")
        return head + body + tail

    overhead = 90  # head + tail + chat template, tokens (rough; exact mode corrects it)
    nchars = max(200, int((target_tokens - overhead) * cpt()))
    nchars = min(nchars, len(text) - 1000)
    off = rng.randrange(0, max(1, len(text) - nchars))
    off = text.find("\n\n", off) + 2 if text.find("\n\n", off) >= 0 and text.find("\n\n", off) + 2 + nchars < len(text) else off
    content = build(nchars, off)
    if exact:  # trim/extend against the server's own count so the rendered prompt lands within 64 tokens below target
        for _ in range(6):
            n = count_tokens(content)
            if 0 <= target_tokens - n <= 64:
                break
            nchars = max(200, int(nchars + (target_tokens - 32 - n) * cpt()))
            content = build(nchars, off)
    return content, code


def engine_lines():
    try:
        return [l for l in open(ENGINE_LOG, errors="ignore") if l.startswith("strata serve: prompt ")]
    except OSError:
        return []


ABORT_S = float(os.environ.get("Q4_ABORT_S", "0"))  # debug only: drop the connection this long after the first token


def one_request(content, think, temperature, top_p, result, idx, t_wave):
    body = {"model": MODEL, "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": content}], "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": bool(think)}}
    if top_p is not None:
        body["top_p"] = top_p
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = last = None; text = ""; reasoning = ""; usage = None; err = None; finish = None
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            for line in r:
                line = line.decode("utf-8", "ignore").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                d = json.loads(line[5:])
                if d.get("usage"):
                    usage = d["usage"]
                if d.get("error"):
                    err = json.dumps(d["error"])[:400]
                for c in d.get("choices", []):
                    dl = c.get("delta", {})
                    piece = dl.get("content") or ""; rp = dl.get("reasoning_content") or dl.get("reasoning") or ""
                    if piece or rp:
                        now = time.time(); first = first or now; last = now
                    text += piece; reasoning += rp
                    finish = c.get("finish_reason") or finish
                if ABORT_S and first and time.time() - first > ABORT_S:
                    err = "ABORTED after %.0f s of output (runaway)" % ABORT_S
                    break
    except Exception as e:  # noqa: BLE001 - a failed request is a recorded REQ_FAIL, not a crash
        err = repr(e)[:400]
    t1 = time.time()
    u = usage or {}
    pt = u.get("prompt_tokens"); ct = u.get("completion_tokens")
    ttft = (first - t0) if first else None
    result[idx] = {
        "stream": idx, "t_start": round(t0 - t_wave, 3), "ttft_s": round(ttft, 3) if ttft else None, "total_s": round(t1 - t0, 3),
        "t_first": first, "t_last": last, "prompt_tokens": pt, "completion_tokens": ct,
        "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "prefill_tok_s": round(pt / ttft, 1) if pt and ttft else None,
        "decode_tok_s": round((ct - 1) / (last - first), 2) if ct and ct > 1 and last and first and last > first else None,
        "finish": finish, "error": err, "text": text, "reasoning": reasoning,
    }


def wave(ctx, conc, task, think, temperature, top_p, seed0, exact=False):
    prompts = [make_prompt(ctx, seed0 + i * 1000 * 37 + i, task, exact) for i in range(conc)]
    before = len(engine_lines())
    res = [None] * conc; t_wave = time.time()
    th = [threading.Thread(target=one_request, args=(prompts[i][0], think, temperature, top_p, res, i, t_wave)) for i in range(conc)]
    for t in th: t.start()
    for t in th: t.join()
    wall = time.time() - t_wave
    eng = engine_lines()[before:]
    firsts = [r["t_first"] for r in res if r["t_first"]]; lasts = [r["t_last"] for r in res if r["t_last"]]
    out = sum((r["completion_tokens"] or 0) for r in res)
    flags = []
    for i, r in enumerate(res):
        r["needle"] = prompts[i][1]
        if r["error"] or r["completion_tokens"] is None: flags.append("REQ_FAIL")
        if r["cached_tokens"]: flags.append("CACHE_HIT")
        if task == "needle": r["needle_ok"] = str(prompts[i][1]) in (r["text"] or "")
    return {"ctx_target": ctx, "conc": conc, "task": task, "think": think, "temperature": temperature, "top_p": top_p,
            "seed0": seed0, "wall_s": round(wall, 3), "output_tokens": out,
            "aggregate_decode_tok_s": round(out / (max(lasts) - min(firsts)), 2) if firsts and max(lasts) > min(firsts) else None,
            "end_to_end_tok_s": round(out / wall, 2), "flags": sorted(set(flags)), "engine": [l.strip() for l in eng], "streams": res}


def med(xs):
    xs = sorted(x for x in xs if x is not None)
    return xs[len(xs) // 2] if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cell", "ladder"])
    ap.add_argument("--ctx", type=int, default=8000); ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--task", default="prose"); ap.add_argument("--think", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.7); ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--waves", type=int, default=3); ap.add_argument("--warm", type=int, default=1)
    ap.add_argument("--sizes", default="1000,4000,8000,16000,32000"); ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", required=True); ap.add_argument("--label", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seed = a.seed if a.seed is not None else int(time.time() * 1000) & 0x7fffffff
    cells = open(os.path.join(a.out, "cells.jsonl"), "a")
    if a.mode == "ladder":
        for k, size in enumerate(int(s) for s in a.sizes.split(",")):
            w = wave(size, 1, "needle", 0, 0.0, None, seed + 1000 * k, exact=size > 100000)
            w["label"] = a.label or "ladder"; cells.write(json.dumps(w) + "\n"); cells.flush()
            s = w["streams"][0]
            print("ladder ctx=%-7d prompt=%-7s ttft=%-8s prefill=%-8s decode=%-7s ok=%s answer=%r flags=%s" % (
                size, s["prompt_tokens"], s["ttft_s"], s["prefill_tok_s"], s["decode_tok_s"], s.get("needle_ok"),
                (s["text"] or "")[:40], w["flags"]), flush=True)
        return
    rows = []
    for k in range(a.warm + a.waves):
        w = wave(a.ctx, a.conc, a.task, a.think, a.temperature, a.top_p, seed + 1000 * k)
        w["label"] = a.label; w["warmup"] = k < a.warm
        cells.write(json.dumps(w) + "\n"); cells.flush()
        st = w["streams"]
        print("%s ctx=%d C%d wave %d%s: prompt=%s prefill=%s decode/stream=%s agg=%s out=%s ttft=%s flags=%s" % (
            a.label, a.ctx, a.conc, k, " (warm-up)" if w["warmup"] else "", [s["prompt_tokens"] for s in st],
            [s["prefill_tok_s"] for s in st], [s["decode_tok_s"] for s in st], w["aggregate_decode_tok_s"],
            [s["completion_tokens"] for s in st], [s["ttft_s"] for s in st], w["flags"]), flush=True)
        if not w["warmup"]: rows.append(w)
    first_streams = [min(w["streams"], key=lambda s: s["t_first"] or 1e18) for w in rows]
    summary = {"label": a.label, "ctx": a.ctx, "conc": a.conc, "task": a.task, "think": a.think, "waves": len(rows),
               "prompt_tokens": med([s["prompt_tokens"] for w in rows for s in w["streams"]]),
               "prefill_tok_s_first_stream": med([s["prefill_tok_s"] for s in first_streams]),
               "decode_tok_s_per_stream": med([s["decode_tok_s"] for w in rows for s in w["streams"]]),
               "aggregate_decode_tok_s": med([w["aggregate_decode_tok_s"] for w in rows]),
               "ttft_s_p50": med([s["ttft_s"] for w in rows for s in w["streams"]]),
               "ttft_s_max": max([s["ttft_s"] or 0 for w in rows for s in w["streams"]] or [0]),
               "output_tokens_mean": round(sum(w["output_tokens"] for w in rows) / max(1, len(rows) * a.conc), 1),
               "flags": sorted({f for w in rows for f in w["flags"]})}
    open(os.path.join(a.out, "summary.jsonl"), "a").write(json.dumps(summary) + "\n")
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
