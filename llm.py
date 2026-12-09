"""Provider wrapper (Google Gemini, `google-genai` SDK). One provider, no provider types leak out of this file.

chat()   -> ChatResult(text, tool_calls, input_tokens, output_tokens, message)   native function calling + JSON mode
embed()  -> list of vectors, one per input text, in order (batched, retried per batch, never duplicated)

Every call is metered into the per-question Meter and reported to trace_ctx. Tool calls are never executed by
the SDK: the caller dispatches them, so every step is written to the trace by our own code.

Conversation messages are provider neutral dicts:
  {"role": "system"|"user", "content": str}
  assistant: r.message   (built by chat(); carries the tool calls and, privately, the raw provider content)
  {"role": "tool", "name": str, "tool_call_id": str, "content": str}   (result of one tool call)
"""
import json
import math
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from dotenv import load_dotenv

import trace_ctx

load_dotenv()


def _need(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and fill it in.")
    return v


# Read lazily so that importing this module (tests, tooling) does not need credentials.
def chat_model() -> str:
    return _need("GEMINI_CHAT_MODEL")


def embed_model() -> str:
    return _need("GEMINI_EMBED_MODEL")


def embed_dim() -> int:
    return int(os.getenv("GEMINI_EMBED_DIM", "768"))


SEED = int(os.getenv("LLM_SEED", "7"))
EMBED_BATCH = 100


class Meter:
    """Accumulates LLM usage for one question/pipeline run."""

    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.embed_tokens = 0
        self.llm_calls = 0
        self.llm_seconds = 0.0

    @property
    def total_tokens(self):
        return self.input_tokens + self.output_tokens

    def as_dict(self):
        return {"llm_input_tokens": self.input_tokens, "llm_output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens, "embed_tokens": self.embed_tokens,
                "llm_calls": self.llm_calls, "llm_seconds": round(self.llm_seconds, 3)}


_local = threading.local()  # per-thread meter stack: questions run in parallel threads


def _stack():
    if not hasattr(_local, "s"):
        _local.s = []
    return _local.s


@contextmanager
def metering():
    m = Meter()
    _stack().append(m)
    try:
        yield m
    finally:
        _stack().pop()


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class ChatResult:
    text: str = ""
    tool_calls: list = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str = ""
    cached_tokens: int = 0   # prompt tokens served from the provider's implicit cache (billed lower; still counted in input_tokens)
    raw: object = None  # provider content, replayed verbatim on the next turn (keeps thought signatures)

    @property
    def message(self) -> dict:
        """The assistant message to append to the conversation."""
        return {"role": "assistant", "content": self.text, "tool_calls": self.tool_calls, "_raw": self.raw}


# ----------------------------------------------------------------------------- provider layer
_client = None
_client_lock = threading.Lock()


def _get_client():
    global _client
    with _client_lock:
        if _client is None:
            from google import genai
            _client = genai.Client(api_key=_need("GEMINI_API_KEY"))
        return _client


def _to_contents(messages):
    """Neutral messages -> (system_instruction, Gemini contents). Consecutive tool results share one turn."""
    from google.genai import types
    system, contents = [], []
    for m in messages:
        role = m["role"]
        if role == "system":
            system.append(m["content"])
        elif role == "user":
            contents.append(types.Content(role="user", parts=[types.Part(text=m["content"])]))
        elif role == "assistant":
            if m.get("_raw") is not None:
                contents.append(m["_raw"])
            else:
                parts = [types.Part(text=m["content"])] if m.get("content") else []
                parts += [types.Part(function_call=types.FunctionCall(name=c.name, args=c.args)) for c in m.get("tool_calls") or []]
                contents.append(types.Content(role="model", parts=parts or [types.Part(text="")]))
        elif role == "tool":
            try:
                payload = json.loads(m["content"])
                payload = payload if isinstance(payload, dict) else {"result": payload}
            except (ValueError, TypeError):
                payload = {"result": m["content"]}
            part = types.Part(function_response=types.FunctionResponse(name=m["name"], response=payload))
            if contents and contents[-1].role == "user" and contents[-1].parts and contents[-1].parts[0].function_response:
                contents[-1].parts.append(part)
            else:
                contents.append(types.Content(role="user", parts=[part]))
        else:
            raise ValueError(f"unknown message role {role!r}")
    return "\n\n".join(system) or None, contents


def _tool_config(tools):
    """OpenAI style tool schemas ({"type":"function","function":{name,description,parameters}}) -> Gemini Tool."""
    from google.genai import types
    decls = []
    for t in tools:
        f = t.get("function", t)
        decls.append(types.FunctionDeclaration(name=f["name"], description=f.get("description", ""),
                                               parameters_json_schema=f.get("parameters") or {"type": "object", "properties": {}}))
    return [types.Tool(function_declarations=decls)]


def _call_gemini(model, system, contents, tools, json_mode, temperature, max_tokens):
    """One generate_content call. Returns a ChatResult. The only place that touches chat response objects."""
    from google.genai import types
    cfg = dict(temperature=temperature, max_output_tokens=max_tokens, seed=SEED, system_instruction=system)
    if tools:
        cfg["tools"] = _tool_config(tools)
        cfg["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
    if json_mode:
        cfg["response_mime_type"] = "application/json"
    budget = os.getenv("GEMINI_THINKING_BUDGET")
    if budget not in (None, ""):
        cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=int(budget))
    r = _get_client().models.generate_content(model=model, contents=contents, config=types.GenerateContentConfig(**cfg))
    u = r.usage_metadata
    in_tok = (u.prompt_token_count or 0) if u else 0
    out_tok = ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) if u else 0  # thinking tokens are billed as output
    cached = (getattr(u, "cached_content_token_count", 0) or 0) if u else 0
    cand = r.candidates[0] if r.candidates else None
    content = cand.content if cand else None
    text, calls = "", []
    for i, p in enumerate((content.parts if content and content.parts else [])):
        if p.function_call:
            calls.append(ToolCall(id=p.function_call.id or f"call_{i}", name=p.function_call.name, args=dict(p.function_call.args or {})))
        elif p.text and not getattr(p, "thought", False):
            text += p.text
    reason = str(cand.finish_reason) if cand and cand.finish_reason else ""
    return ChatResult(text=text.strip(), tool_calls=calls, input_tokens=in_tok, output_tokens=out_tok, finish_reason=reason, cached_tokens=cached, raw=content)


def _embed_call(model, texts, task_type, dim):
    """One batch embedding call -> list of vectors (same length as texts)."""
    from google.genai import types
    r = _get_client().models.embed_content(model=model, contents=texts,
                                           config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=dim))
    return [list(e.values) for e in r.embeddings]


def _retryable(e: Exception) -> bool:
    """Retry provider/network failures only. A coding error (AttributeError, KeyError...) must surface at once."""
    from google.genai import errors
    if isinstance(e, errors.ServerError):
        return True
    if isinstance(e, errors.APIError):
        return e.code in (408, 429, 500, 502, 503, 504)
    return isinstance(e, (ConnectionError, TimeoutError, OSError)) or type(e).__module__.startswith(("httpx", "httpcore", "requests"))


def _is_rate_limit(e: Exception) -> bool:
    s = str(e)
    return "429" in s or "RESOURCE_EXHAUSTED" in s or "quota" in s.lower()


# ----------------------------------------------------------------------------- public API
def chat(messages, model=None, temperature=0.0, max_tokens=1500, tools=None, response_format=None) -> ChatResult:
    """One model turn. `tools`: OpenAI style function schemas. `response_format={"type":"json_object"}`: JSON output."""
    system, contents = _to_contents(messages)
    json_mode = bool(response_format and response_format.get("type") in ("json_object", "json"))
    m = model or chat_model()
    for attempt in range(4):
        try:
            t0 = time.time()
            r = _call_gemini(m, system, contents, tools, json_mode, temperature, max_tokens)
            dt = time.time() - t0
            break
        except Exception as e:
            fail_ms = round((time.time() - t0) * 1000)
            if attempt == 3 or not _retryable(e):
                trace_ctx.note_attempt("llm", f"{type(e).__name__}: {str(e)[:150]}", fail_ms, 0)
                raise
            wait = (8 if _is_rate_limit(e) else 1) * 2 ** attempt
            trace_ctx.note_attempt("llm", f"{type(e).__name__}: {str(e)[:150]}", fail_ms, wait * 1000)
            time.sleep(wait)
    if _stack():
        meter = _stack()[-1]
        meter.input_tokens += r.input_tokens
        meter.output_tokens += r.output_tokens
        meter.llm_calls += 1
        meter.llm_seconds += dt
    trace_ctx.note_llm(r.input_tokens, r.output_tokens, r.cached_tokens)
    return r


def _estimate_tokens(texts) -> int:
    return sum(max(1, len(t) // 4) for t in texts)  # the embedding API reports no usage: ~4 characters per token


def _normalise(vec):
    n = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / n for x in vec]  # truncated Matryoshka vectors are not unit length


def embed(texts, model=None, kind="query"):
    """Embed texts. kind: "query" (questions at search time) or "document" (chunks at index time).
    Each batch either fully succeeds or is retried from scratch, so the output always has exactly one vector
    per input text, in input order."""
    if isinstance(texts, str):
        texts = [texts]
    texts = [t[:7000] for t in texts]  # ~1,750 tokens: inside the 2,048-token limit of gemini-embedding-001
    task = {"query": "RETRIEVAL_QUERY", "document": "RETRIEVAL_DOCUMENT"}[kind]
    m, dim = model or embed_model(), embed_dim()
    out = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i:i + EMBED_BATCH]
        for attempt in range(10):
            t_try = time.time()
            try:
                vecs = _embed_call(m, batch, task, dim)
                break
            except Exception as e:
                fail_ms = round((time.time() - t_try) * 1000)
                if attempt == 9 or not _retryable(e):
                    trace_ctx.note_attempt("embed", f"{type(e).__name__}: {str(e)[:150]}", fail_ms, 0)
                    raise
                wait = min((10 if _is_rate_limit(e) else 2) * (attempt + 1), 60)
                trace_ctx.note_attempt("embed", f"{type(e).__name__}: {str(e)[:150]}", fail_ms, wait * 1000)
                time.sleep(wait)
        if len(vecs) != len(batch):
            raise RuntimeError(f"embedding API returned {len(vecs)} vectors for {len(batch)} texts")
        if any(len(v) != dim for v in vecs):
            raise RuntimeError(f"embedding dimension {len(vecs[0])} differs from GEMINI_EMBED_DIM={dim}")
        out.extend(_normalise(v) for v in vecs)  # extended only after the whole batch succeeded
    tokens = _estimate_tokens(texts)
    if _stack():
        _stack()[-1].embed_tokens += tokens
    trace_ctx.note_embed(tokens)
    return out


def check():
    """`python llm.py`: verify the configured models answer, with tool calling, JSON mode and embeddings."""
    tools = [{"type": "function", "function": {"name": "ping", "description": "Reply by calling this.", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}}}]
    r = chat([{"role": "user", "content": "Call the ping tool with x='a'."}], tools=tools, max_tokens=200)
    print("chat model", chat_model(), "tool_calls:", [(c.name, c.args) for c in r.tool_calls], "tokens", r.input_tokens, r.output_tokens)
    j = chat([{"role": "user", "content": 'Reply with JSON {"ok": true}.'}], response_format={"type": "json_object"}, max_tokens=50)
    print("json mode:", j.text)
    v = embed(["hello world"])
    print("embed model", embed_model(), "dim", len(v[0]))


if __name__ == "__main__":
    check()
