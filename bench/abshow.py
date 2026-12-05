import sys, json
for l in open(sys.argv[1]):
    if l.startswith("AB "):
        d = json.loads(l[3:])
        print("%-12s dec0 %6.2f  dec8k %6.2f  dec32k %6.2f  pf8k %7.1f  pf32k %7.1f  ttft %.3f %s" % (d["label"], d["decode_c1_0ctx"], d["decode_c1_8k"], d["decode_c1_32k"], d["prefill_8k"], d["prefill_32k"], d["ttft_0ctx"], d["flags"]))
    elif "FAIL" in l or "NOT READY" in l:
        print(l.strip()[:200])
