"""BOS-collapse and tool-call probe for the home DeepSeek. Usage: VLLM_API_KEY=... python3 probe2.py [N]"""
import json, os, re, sys, urllib.request, concurrent.futures as cf
K = os.environ["VLLM_API_KEY"]; M = "deepseek-home"; N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
def post(path, body):
    r = urllib.request.Request("http://127.0.0.1:8000" + path, json.dumps(body).encode(),
                               {"content-type": "application/json", "authorization": "Bearer " + K})
    try: return json.load(urllib.request.urlopen(r, timeout=300))
    except urllib.error.HTTPError as e: return {"err": e.code, "body": e.read()[:300].decode("utf8", "replace")}
def chat(msgs, thinking, **kw):
    d = post("/v1/chat/completions", dict(model=M, messages=msgs, max_tokens=kw.pop("max_tokens", 300), temperature=kw.pop("temperature", 0.6),
                                          chat_template_kwargs={"thinking": thinking, "enable_thinking": thinking}, **kw))
    return d["choices"][0]["message"] if "choices" in d else {"content": "ERR " + str(d)}
COUNT = " ".join(str(i) for i in range(1, 21))
SYS_LONG = ("You are a careful assistant inside an engineering team's tooling. Follow the user's formatting instructions exactly, "
            "do not add commentary, do not use markdown, and keep answers as short as the task allows. ") * 3
tests = {
  "count, terse system": ([{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Output the integers 1 to 20 separated by single spaces. Nothing else."}],
                          lambda c: c.strip() == COUNT),
  "count, no system": ([{"role": "user", "content": "Output the integers 1 to 20 separated by single spaces. Nothing else."}], lambda c: c.strip() == COUNT),
  "count, long system": ([{"role": "system", "content": SYS_LONG}, {"role": "user", "content": "Output the integers 1 to 20 separated by single spaces. Nothing else."}],
                         lambda c: c.strip() == COUNT),
  "hi": ([{"role": "user", "content": "hi"}], lambda c: bool(re.match(r"^\s*[A-Za-z]", c or "")) and len(c) < 400 and "<" not in c[:3] and "#" not in c[:3]),
  "json": ([{"role": "user", "content": 'Reply with exactly this JSON and nothing else: {"ok": true, "n": 3}'}],
           lambda c: (lambda s: s.startswith("{") and json.loads(s) == {"ok": True, "n": 3})((c or "").strip().strip("`").removeprefix("json").strip()) if True else False),
}
def safe(fn, c):
    try: return bool(fn(c))
    except Exception: return False
for thinking in (False, True):
    for name, (msgs, ok) in tests.items():
        with cf.ThreadPoolExecutor(N) as p:
            outs = list(p.map(lambda _: (chat(msgs, thinking).get("content") or ""), range(N)))
        bad = [o for o in outs if not safe(ok, o)]
        print(f"thinking={thinking!s:5} {name:20} ok {N-len(bad)}/{N}" + (f"   e.g. {bad[0][:70]!r}" if bad else ""))
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "get_time", "description": "Local time in a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
for thinking in (False, True):
    good = 0
    for _ in range(5):
        m = chat([{"role": "user", "content": "Get the weather and the local time in Paris, Tokyo and Lima. Use the tools; call them all at once."}], thinking, tools=tools, max_tokens=2000)
        calls = sorted((t["function"]["name"], json.loads(t["function"]["arguments"]).get("city")) for t in (m.get("tool_calls") or []))
        good += calls == sorted((f, c) for f in ("get_weather", "get_time") for c in ("Paris", "Tokyo", "Lima"))
    print(f"thinking={thinking!s:5} parallel tool calls (6 expected in one turn) ok {good}/5" + ("" if good == 5 else f"   last: {calls}"))
