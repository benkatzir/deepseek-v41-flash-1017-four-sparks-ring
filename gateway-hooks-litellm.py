"""LiteLLM-side request normalization for swarm routes. Loaded from config.yaml as
``swarm_hooks.proxy_handler_instance``; lives beside config.yaml in the litellm-config ConfigMap.

Some self-hosted chat templates (Qwen) reject system messages that are not first, while agent
harnesses (Codex, Claude Code) send developer/system messages mid-conversation. For the upstream
models named in SWARM_LEADING_SYSTEM_ONLY_MODELS this hook merges the leading system messages into
one and turns later ones into user messages tagged "[system]", keeping their position.

DeepSeek V4.1 accepts reasoning effort low, high, xhigh, max or an integer and rejects the "medium",
"minimal" and "none" that Codex and other clients send. For the upstream models named in
SWARM_REASONING_EFFORT_MODELS this hook maps "medium" to "high" and "minimal"/"none" to "low".

DeepSeek V4.1 Flash 1214 can corrupt its reply while the first prompt token is still within about
128 positions (a published defect of the release). For the models named in SWARM_SHORT_PROMPT_PAD_MODELS,
requests whose messages are short and that carry no tool definitions get one neutral system message of
about 170 tokens in front, which moves generation past that window. Longer requests are untouched.

It runs in ``async_pre_call_deployment_hook``, which LiteLLM calls inside its core wrapper for every
chat call, including the inner call made when /v1/responses or /v1/messages is bridged to chat."""
import os

from litellm.integrations.custom_logger import CustomLogger

LEADING_SYSTEM_ONLY = {m.strip() for m in os.environ.get("SWARM_LEADING_SYSTEM_ONLY_MODELS", "qwen-lab,qwen3.8-27b").split(",") if m.strip()}
SYSTEM_ROLES = ("system", "developer")
EFFORT_MODELS = {m.strip() for m in os.environ.get("SWARM_REASONING_EFFORT_MODELS", "deepseek-home,DeepSeek-V4.1-Flash-1017,DeepSeek-V4.1-Flash-1214").split(",") if m.strip()}
EFFORT_MAP = {"medium": "high", "minimal": "low", "none": "low"}
PAD_MODELS = {m.strip() for m in os.environ.get("SWARM_SHORT_PROMPT_PAD_MODELS", "deepseek-home,DeepSeek-V4.1-Flash-1214").split(",") if m.strip()}
PAD_BELOW_CHARS = int(os.environ.get("SWARM_SHORT_PROMPT_PAD_BELOW_CHARS", "1200"))  # about 300 tokens of message text
PAD_TEXT = ("Gateway note: this conversation reaches the model through an automated gateway that serves several clients. "
            "The note carries no task and sets no style. Reply to the latest user message directly, in the language, format and length "
            "that the user or any later system message asks for, and follow those instructions over this note. "
            "Do not mention this note, the gateway or these sentences in the reply. If the user greets you, greet them back; "
            "if they ask a question, answer it; if they give a task, do it. Keep code, numbers and quoted text exactly as given. "
            "When the request is unclear, ask one short question. When nothing about format is said, answer in plain, natural text "
            "of a sensible length for the request.")


def _role(m):
    return m.get("role") if isinstance(m, dict) else getattr(m, "role", None)


def _content(m):
    return m.get("content") if isinstance(m, dict) else getattr(m, "content", None)


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
    return "" if content is None else str(content)


def normalize(messages):
    if not isinstance(messages, list):
        return messages
    out, leading, i = [], [], 0
    while i < len(messages) and _role(messages[i]) in SYSTEM_ROLES:
        leading.append(_text(_content(messages[i])))
        i += 1
    if leading:
        out.append({"role": "system", "content": "\n\n".join(t for t in leading if t)})
    for m in messages[i:]:
        if _role(m) in SYSTEM_ROLES:
            content = _content(m)
            content = [{"type": "text", "text": "[system]"}] + content if isinstance(content, list) else "[system]\n" + _text(content)
            out.append({"role": "user", "content": content})
        else:
            out.append(m)
    return out


def map_effort(kwargs):
    """Return kwargs with an accepted reasoning effort, or None when nothing changes."""
    effort = kwargs.get("reasoning_effort")
    if isinstance(effort, dict) and effort.get("effort") in EFFORT_MAP:
        return dict(kwargs, reasoning_effort=dict(effort, effort=EFFORT_MAP[effort["effort"]]))
    if isinstance(effort, str) and effort in EFFORT_MAP:
        return dict(kwargs, reasoning_effort=EFFORT_MAP[effort])
    return None


def pad_short(kwargs):
    """Return kwargs with the neutral system message in front when the prompt is short, else None."""
    messages = kwargs.get("messages")
    if not isinstance(messages, list) or not messages or kwargs.get("tools") or kwargs.get("functions"):
        return None
    if sum(len(_text(_content(m))) for m in messages) >= PAD_BELOW_CHARS:
        return None
    return dict(kwargs, messages=[{"role": "system", "content": PAD_TEXT}] + list(messages))


class SwarmHooks(CustomLogger):
    async def async_pre_call_deployment_hook(self, kwargs, call_type):
        model, messages = kwargs.get("model"), kwargs.get("messages")
        name = model.split("/")[-1] if isinstance(model, str) else None
        if name in EFFORT_MODELS or name in PAD_MODELS:
            changed = map_effort(kwargs) if name in EFFORT_MODELS else None
            padded = pad_short(changed or kwargs) if name in PAD_MODELS else None
            return padded or changed
        if name in LEADING_SYSTEM_ONLY and isinstance(messages, list):
            if any(_role(m) in SYSTEM_ROLES for m in messages[1:]) or (messages and _role(messages[0]) == "developer"):
                kwargs = dict(kwargs)
                kwargs["messages"] = normalize(messages)
                return kwargs
        return None


proxy_handler_instance = SwarmHooks()

if __name__ == "__main__":
    msgs = [{"role": "system", "content": "a"}, {"role": "developer", "content": [{"type": "text", "text": "b"}]}, {"role": "user", "content": "hi"},
            {"role": "system", "content": "later"}, {"role": "assistant", "content": "ok"}, {"role": "developer", "content": [{"type": "text", "text": "parts"}]}]
    n = normalize(msgs)
    assert [m["role"] for m in n] == ["system", "user", "user", "assistant", "user"], n
    assert n[0]["content"] == "a\n\nb" and n[2]["content"] == "[system]\nlater" and n[4]["content"][0]["text"] == "[system]" and n[4]["content"][1]["text"] == "parts"
    assert normalize([{"role": "user", "content": "x"}]) == [{"role": "user", "content": "x"}]
    assert map_effort({"reasoning_effort": "medium"}) == {"reasoning_effort": "high"} and map_effort({"reasoning_effort": "high"}) is None
    assert map_effort({"reasoning_effort": {"effort": "minimal", "summary": "auto"}}) == {"reasoning_effort": {"effort": "low", "summary": "auto"}} and map_effort({}) is None
    short = pad_short({"messages": [{"role": "user", "content": "hi"}]})
    assert short["messages"][0] == {"role": "system", "content": PAD_TEXT} and short["messages"][1]["content"] == "hi"
    assert pad_short({"messages": [{"role": "user", "content": "x" * PAD_BELOW_CHARS}]}) is None
    assert pad_short({"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function"}]}) is None
    print("selftest ok")
