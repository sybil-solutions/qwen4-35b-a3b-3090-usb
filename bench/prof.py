#!/usr/bin/env python3
# prof.py [n] [model]: fixed essay prompt, temperature 0, thinking off, no output cap; prints decode tok/s per request
import json, sys, time, urllib.request
n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
model = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else "qwen4-35b-a3b-exl3-mcg-k3-q4lite"
temp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
P = "Write a detailed essay of about 600 words on the history of the printing press and its effects on European science."
for i in range(n):
    body = {"model": model, "stream": True, "temperature": temp, "top_p": 0.95, "seed": 1234 + i, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": P}]}
    req = urllib.request.Request("http://127.0.0.1:8097/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = None; text = ""; usage = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            for c in d.get("choices", []):
                p = c.get("delta", {}).get("content") or ""
                if p and first is None: first = time.time()
                text += p
    dt = time.time() - first
    ct = usage["completion_tokens"] if usage else 0
    print(json.dumps({"i": i, "tokens": ct, "decode_tok_s": round((ct - 1) / dt, 2), "ttft": round(first - t0, 3), "head": text[:160], "tail": text[-120:], "sha": __import__("hashlib").sha1(text.encode()).hexdigest()[:12]}), flush=True)
