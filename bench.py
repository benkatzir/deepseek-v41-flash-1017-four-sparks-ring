#!/usr/bin/env python3
"""bench.py CONC PROMPT_TOKENS MAX_TOKENS [code|prose]  - unique cold prompts, streaming"""
import sys, json, time, random, threading, http.client
conc, ptoks, mtoks = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
kind = sys.argv[4] if len(sys.argv) > 4 else "code"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
W = "alpha beta gamma delta request handler queue worker retry timeout config parse token buffer index cache node ring shard commit merge deploy".split()
def filler(n, seed):
    r = random.Random(seed); out = []
    # ~1 token per word for common words; pad as fake log lines
    while len(out) < n * 0.72:
        out += [f"[{r.randint(0,99999):05d}]"] + [r.choice(W) for _ in range(9)] + ["\n"]
    return " ".join(out)
ASK = {"code": "Write a complete Python module implementing an LRU cache with TTL, thread safety, and unit tests. Output code only.",
       "prose": "Write a detailed essay on the history of container shipping and its economic effects."}[kind]
res = []
def run(i):
    seed = random.random()
    content = f"session {seed}\n" + (("Here is a log for context:\n" + filler(ptoks, seed) + "\n\n") if ptoks > 200 else "") + ASK
    body = json.dumps({"model": MODEL, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": mtoks,
                       "temperature": 0.6, "messages": [{"role": "user", "content": content}]})
    c = http.client.HTTPConnection("127.0.0.1", 8000, timeout=3600)
    t0 = time.time(); c.request("POST", "/v1/chat/completions", body, {"content-type": "application/json"})
    r = c.getresponse(); tf = None; usage = None; err = None
    if r.status != 200: err = f"{r.status} {r.read()[:200]}"
    else:
        for line in r:
            if not line.startswith(b"data: "): continue
            d = line[6:].strip()
            if d == b"[DONE]": break
            j = json.loads(d)
            if j.get("usage"): usage = j["usage"]
            for ch in j.get("choices", []):
                dl = ch.get("delta", {})
                if tf is None and (dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning")): tf = time.time()
    t1 = time.time(); res.append((t0, tf, t1, usage, err))
T0 = time.time(); th = [threading.Thread(target=run, args=(i,)) for i in range(conc)]
[t.start() for t in th]; [t.join() for t in th]; wall = time.time() - T0
ok = [x for x in res if x[3] and x[1]]
if not ok: print("ALL FAILED", [x[4] for x in res][:2]); sys.exit(1)
ct = sum(x[3]["completion_tokens"] for x in ok); pt = ok[0][3]["prompt_tokens"]
ttft = sorted(x[1]-x[0] for x in ok); per = [x[3]["completion_tokens"]/(x[2]-x[1]) for x in ok]
print(f"conc={conc} kind={kind} prompt={pt} out={ct//len(ok)} ok={len(ok)}/{conc} ttft_med={ttft[len(ttft)//2]:.1f}s ttft_max={ttft[-1]:.1f}s "
      f"decode_per_stream={sum(per)/len(per):.1f} tok/s aggregate={ct/wall:.1f} tok/s wall={wall:.0f}s")
