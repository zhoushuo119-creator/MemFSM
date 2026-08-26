"""Lightweight LLM client adapter for cross-model spot-checks.

Two transports:
  - OpenAI-compatible chat.completions via the `openai` SDK (`call_old`).
  - Anthropic-style Messages API over HTTP (`call_claude`).

`call(model_key, messages, ...)` dispatches to the right one by model key; see
the MODELS table below for the keys and an important note on provenance.

Used by:
    code/spot_check/cross_llm_validmem_full.py
    code/spot_check/cross_llm_validmem_hard.py
    code/spot_check/cross_llm_validmem_hard_E.py
    code/analysis/mixed_workload_figure.py
    code/analysis/lme_ku_ablation_E.py
    code/eval/eval_validmem_graphiti.py
    code/eval/eval_graphiti_partC.py
    code/eval/judge_qwen3_replication.py
"""
import os, re, json, time
import requests

# New endpoint (Claude via Messages API)
NEW_KEY = os.environ.get("OPUS_API_KEY", "").strip()
NEW_BASE = os.environ.get("OPUS_BASE_URL", "https://api.anthropic.com/v1/messages")
NEW_MODEL = os.environ.get("OPUS_MODEL", "claude-opus-4-7")

# Old endpoint (OpenAI-compatible)
OLD_KEY = re.sub(r'[^\x20-\x7E]', '',
    os.environ.get("LLM_API_KEY", "")).strip()
OLD_BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
OLD_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")


def call_claude(messages, max_tokens=80, temperature=0.0,
                system=None, model=NEW_MODEL, retries=3,
                key=None, base=None, timeout=60):
    """Call the new Claude endpoint via Messages API.

    messages: list of {"role": "user"|"assistant", "content": str}
    system: optional system prompt string (goes into top-level "system" field)
    Returns the assistant's text reply (str). Empty string on failure.
    """
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if system:
        payload["system"] = system
    if temperature is not None:
        payload["temperature"] = temperature

    _key = NEW_KEY if key is None else key
    _base = NEW_BASE if base is None else base
    headers = {
        # Bearer for OpenAI-compatible proxies; x-api-key for the public Anthropic API.
        "Authorization": f"Bearer {_key}",
        "x-api-key": _key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.post(_base, headers=headers, json=payload, timeout=timeout)
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                time.sleep(2 ** attempt)
                continue
            j = r.json()
            content = j.get("content", [])
            for block in content:
                if block.get("type") == "text":
                    return block.get("text", "").strip()
            return ""
        except Exception as e:
            last_err = str(e)
            time.sleep(2 ** attempt)
    print(f"    [claude] all retries failed: {last_err}", flush=True)
    return ""


def call_old(messages, max_tokens=80, temperature=0.0,
             system=None, model=OLD_MODEL, key=None, base=None, timeout=None):
    """Call the old endpoint via OpenAI chat.completions."""
    from openai import OpenAI
    client = OpenAI(api_key=OLD_KEY if key is None else key,
                    base_url=OLD_BASE if base is None else base)
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.extend(messages)
    try:
        kw = {} if timeout is None else {"timeout": timeout}
        r = client.chat.completions.create(
            model=model, max_tokens=max_tokens, temperature=temperature,
            messages=msgs, **kw)
        return r.choices[0].message.content.strip()
    except Exception as e:
        print(f"    [old] error: {e}", flush=True)
        return ""


# --------------------------------------------------------------------------
# Multi-model dispatch
# --------------------------------------------------------------------------
# The model keys used by the cross-LLM scripts, mapped to the public model
# identifiers reported in the paper.
#
# PROVENANCE, PLEASE READ. The paper's cross-LLM numbers were produced against
# an internal gateway that fronted all ten models behind a single
# OpenAI-compatible endpoint, addressed by opaque per-model endpoint ids. That
# gateway is not public, so this dispatcher routes each key to the
# corresponding vendor API instead. Prompts, decoding parameters, retrieval
# sets and the constant judge (`old` = GPT-4o-mini) are unchanged; only the
# transport differs. Re-running against public endpoints can therefore drift
# slightly from the published cross-LLM table, and vendors may have retired or
# silently revised a checkpoint since. Override any key's model id with
# MEMFSM_MODEL_<KEY> and its credentials with MEMFSM_KEY_<KEY> /
# MEMFSM_BASE_<KEY> to pin an exact deployment.
MODELS = {
    "claude":   ("anthropic", "claude-opus-4-7"),
    "sonnet":   ("anthropic", "claude-sonnet-4-6"),
    "gpt5":     ("openai",    "gpt-5"),
    "gpt4o":    ("openai",    "gpt-4o"),
    "old":      ("openai",    "gpt-4o-mini"),
    "deepseek": ("openai",    "deepseek-v3"),
    "glm5":     ("openai",    "glm-5"),
    "qwen3":    ("openai",    "qwen3-32b"),
    "qwen25":   ("openai",    "qwen2.5-7b"),
    "gemini":   ("openai",    "gemini-2.5-pro"),
}


def call(model_key, messages, max_tokens=80, temperature=0.0,
         system=None, timeout=60, retries=3):
    """Dispatch one chat completion to `model_key`.

    model_key: one of MODELS ("old", "claude", "sonnet", "gpt5", "gpt4o",
        "qwen3", "qwen25", "gemini", "deepseek", "glm5").
    messages: list of {"role": "user"|"assistant", "content": str}.
    system: optional system prompt, passed in the family's native slot.
    Returns the assistant's text reply (str), or "" on failure.
    """
    if model_key not in MODELS:
        raise ValueError(
            f"unknown model key {model_key!r}; expected one of "
            f"{sorted(MODELS)}")
    family, default_model = MODELS[model_key]
    env = model_key.upper()
    model = os.environ.get(f"MEMFSM_MODEL_{env}", default_model)
    key = os.environ.get(f"MEMFSM_KEY_{env}") or None
    base = os.environ.get(f"MEMFSM_BASE_{env}") or None

    if family == "anthropic":
        return call_claude(messages, max_tokens=max_tokens,
                           temperature=temperature, system=system,
                           model=model, retries=retries,
                           key=key, base=base, timeout=timeout)
    return call_old(messages, max_tokens=max_tokens,
                    temperature=temperature, system=system,
                    model=model, key=key, base=base, timeout=timeout)


if __name__ == "__main__":
    print("Testing Claude endpoint...")
    t0 = time.time()
    r = call_claude([{"role": "user", "content": "Reply with exactly: PING_CLAUDE"}])
    print(f"  Claude: '{r}'  ({(time.time()-t0)*1000:.0f}ms)")

    print("Testing old endpoint...")
    t0 = time.time()
    r = call_old([{"role": "user", "content": "Reply with exactly: PING_OLD"}])
    print(f"  Old:    '{r}'  ({(time.time()-t0)*1000:.0f}ms)")
