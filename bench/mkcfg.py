#!/usr/bin/env python3
"""mkcfg.py BASE.json OUT.json [arg:--flag=value | arg:--flag | noarg:--flag | env:NAME=value | noenv:NAME]...
One config per experiment, derived from the current best (inference-optimisation ground rule 1)."""
import json, sys
base, out, ops = sys.argv[1], sys.argv[2], sys.argv[3:]
c = json.load(open(base))
def find(o, key):
    if isinstance(o, dict):
        if key in o: return o
        for v in o.values():
            r = find(v, key)
            if r is not None: return r
    elif isinstance(o, list):
        for v in o:
            r = find(v, key)
            if r is not None: return r
    return None
args = find(c, "args")["args"]
env = find(c, "Q4_BIN")
FLAGS_NOVAL = {"--native", "--canonical-dense", "--no-prefill-borrow", "--mmap-experts"}
def drop(flag):
    while flag in args:
        i = args.index(flag)
        has_val = i + 1 < len(args) and not str(args[i + 1]).startswith("--")
        del args[i:i + (2 if has_val else 1)]
for op in ops:
    kind, _, rest = op.partition(":")
    if kind == "arg":
        flag, eq, val = rest.partition("=")
        drop(flag); args.append(flag)
        if eq: args.append(val)
    elif kind == "noarg": drop(rest)
    elif kind == "env":
        k, _, v = rest.partition("="); env[k] = v
    elif kind == "noenv": env.pop(rest, None)
    else: raise SystemExit("bad op " + op)
json.dump(c, open(out, "w"), indent=1)
print(out, "args:", " ".join(str(a) for a in args[-12:]))
