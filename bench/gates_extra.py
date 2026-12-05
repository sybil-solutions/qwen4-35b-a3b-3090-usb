#!/usr/bin/env python3
"""Extra correctness checks against the serving engine: vision (an image with text), tools round trip, reasoning split.
No output caps.  gates_extra.py [image.png]"""
import base64, json, sys, time, urllib.request
EP = "http://127.0.0.1:8097/v1"
def post(body, timeout=600):
    req = urllib.request.Request(EP + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return d, time.time() - t
model = json.loads(urllib.request.urlopen(EP + "/models", timeout=10).read())["data"][0]["id"]
out = {"model": model}
# reasoning
d, s = post({"model": model, "messages": [{"role": "user", "content": "What is 17 + 113? Think briefly, then answer with the number."}],
             "chat_template_kwargs": {"enable_thinking": True}})
m = d["choices"][0]["message"]
out["reasoning"] = {"ok": bool(m.get("reasoning_content")) and "130" in (m.get("content") or ""), "finish": d["choices"][0]["finish_reason"],
                    "reasoning_chars": len(m.get("reasoning_content") or ""), "content": (m.get("content") or "")[:120], "s": round(s, 2)}
# tools
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
msgs = [{"role": "user", "content": "Use the get_weather tool for Warsaw, then tell me the confirmation code from its result."}]
d, s1 = post({"model": model, "messages": msgs, "tools": tools, "chat_template_kwargs": {"enable_thinking": False}})
m = d["choices"][0]["message"]; calls = m.get("tool_calls") or []
t = {"called": bool(calls), "finish1": d["choices"][0]["finish_reason"]}
if calls:
    t["name"] = calls[0]["function"]["name"]; t["args"] = calls[0]["function"]["arguments"]
    msgs += [m, {"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"city": "Warsaw", "temp_c": 3, "confirmation_code": "KX-48213"})}]
    d, s2 = post({"model": model, "messages": msgs, "tools": tools, "chat_template_kwargs": {"enable_thinking": False}})
    c = d["choices"][0]["message"].get("content") or ""
    t.update(ok="KX-48213" in c, finish2=d["choices"][0]["finish_reason"], content=c[:160], s=round(s1 + s2, 2))
else:
    t.update(ok=False, content=(m.get("content") or "")[:200])
out["tools"] = t
# vision
if len(sys.argv) > 1:
    b64 = base64.b64encode(open(sys.argv[1], "rb").read()).decode()
    try:
        d, s = post({"model": model, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
            {"type": "text", "text": "Read the text in this image and reply with exactly that text."}]}],
            "chat_template_kwargs": {"enable_thinking": False}})
        out["vision"] = {"content": (d["choices"][0]["message"].get("content") or "")[:200], "finish": d["choices"][0]["finish_reason"],
                         "prompt_tokens": d["usage"]["prompt_tokens"], "s": round(s, 2)}
    except Exception as e:
        out["vision"] = {"error": repr(e)[:300]}
print(json.dumps(out, indent=1))
