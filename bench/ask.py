#!/usr/bin/env python3
# ask.py "prompt" [think]: one streamed chat completion against the local server, no output cap; prints text + timings
import json, sys, time, urllib.request
body = {"model": "qwen4-35b-a3b-exl3-mcg-k3-q4lite", "stream": True, "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": sys.argv[1]}]}
if len(sys.argv) > 2 and sys.argv[2] == "nothink": body["chat_template_kwargs"] = {"enable_thinking": False}
req = urllib.request.Request("http://127.0.0.1:8097/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
t0 = time.time(); first = None; last = None; n = 0; text = ""; think = ""; usage = None
with urllib.request.urlopen(req, timeout=float(sys.argv[3]) if len(sys.argv) > 3 else 600) as r:
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"): continue
        d = json.loads(line[5:])
        if d.get("usage"): usage = d["usage"]
        for c in d.get("choices", []):
            dl = c.get("delta", {})
            piece = dl.get("content") or ""; rp = dl.get("reasoning_content") or dl.get("reasoning") or ""
            if piece or rp:
                now = time.time(); first = first or now; last = now; n += 1
            text += piece; think += rp
print("THINK:", think[:600]); print("TEXT:", text[:1500])
print(json.dumps({"ttft_s": round((first or t0) - t0, 3), "total_s": round(time.time() - t0, 3), "chunks": n, "usage": usage}))
