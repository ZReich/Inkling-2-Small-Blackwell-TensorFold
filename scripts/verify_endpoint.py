#!/usr/bin/env python3
"""
Local AI Lab — OpenAI-Compatible Endpoint Verification & Benchmark Harness
==========================================================================
Stdlib-only Python 3.10+ verification suite for any OpenAI-compatible local
LLM server (TensorFold, vLLM, SGLang, llama.cpp, etc.).

Measures BOTH serving throughput AND output correctness in a single run:
  1. Throughput Sweep (1x, 2x, 3x concurrent SSE streams):
       Aggregate tok/s, per-stream tok/s, TTFT (ms), and wall-clock time.
  2. Determinism / Bit-Exact Smoke Check:
       Runs a pinned-seed (temperature=0, seed=42) prompt twice and checks
       exact string identity (PASS / DIFF).
  3. Quality Smoke Suite (5 deterministic Code + Math + JSON-Schema checks):
       Exact numeric / AST+unit-test / strict JSON-schema validation.
  4. Verbatim Needle-in-a-Haystack Check:
       Deterministic filler context with a unique passkey at 50% depth,
       verifying exact recall and estimating prefill speed (tok/s).
  5. GitHub-Ready Markdown Scorecard + Optional JSON Report (--json-out).

Zero third-party dependencies. Includes `--self-test` which starts an
ephemeral local mock OpenAI HTTP server on 127.0.0.1:0 and runs the full
suite end-to-end.

Examples:
  python scripts/verify_endpoint.py --self-test
  python scripts/verify_endpoint.py --base-url http://127.0.0.1:8000/v1 --model Inkling-2-Small
  python scripts/verify_endpoint.py --base-url http://127.0.0.1:8000/v1 --concurrency 1,2,3 --json-out report.json
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import dataclasses
from dataclasses import dataclass, field
import datetime
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import statistics
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class CompletionResult:
    text: str
    reasoning: str
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    total_ms: float
    used_streaming: bool
    error: str | None = None


@dataclass
class ConcurrencyResult:
    concurrency: int
    ok_streams: int
    total_streams: int
    total_tokens: int
    wall_s: float
    aggregate_tok_s: float
    per_stream_tok_s: float
    mean_ttft_ms: float
    max_ttft_ms: float
    used_streaming: bool
    passed: bool
    errors: list[str] = field(default_factory=list)


@dataclass
class DeterminismResult:
    passed: bool
    status: str  # "PASS" | "DIFF" | "ERROR"
    len_run1: int
    len_run2: int
    sha256_run1: str
    sha256_run2: str
    first_diff_index: int | None
    latency_ms: float
    detail: str


@dataclass
class QualityCheckResult:
    check_id: str
    category: str
    passed: bool
    latency_ms: float
    detail: str


@dataclass
class NeedleResult:
    target_depth: int
    prompt_tokens: int
    passkey: str
    passed: bool
    ttft_ms: float
    total_ms: float
    est_prefill_tok_s: float
    detail: str


# ---------------------------------------------------------------------------
# Token Estimation & Formatting Helpers
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight fallback token estimator (~4 chars/token)."""
    if not text:
        return 0
    word_est = int(round(len(text.split()) * 1.3))
    char_est = max(1, (len(text) + 3) // 4)
    return max(1, word_est, char_est)


def parse_int_csv(raw: str, flag_name: str) -> list[int]:
    items: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        try:
            val = int(s)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"Invalid integer '{s}' in {flag_name}"
            ) from exc
        if val <= 0:
            raise argparse.ArgumentTypeError(
                f"Values in {flag_name} must be positive (got {val})"
            )
        items.append(val)
    if not items:
        raise argparse.ArgumentTypeError(f"{flag_name} cannot be empty")
    return items


# ---------------------------------------------------------------------------
# Stdlib OpenAI-Compatible HTTP/SSE Client
# ---------------------------------------------------------------------------


class OpenAIClient:
    """Minimal zero-dependency OpenAI-compatible client with SSE streaming."""

    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
            "User-Agent": "local-ai-lab-verify-endpoint/1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def list_models(self) -> list[str]:
        url = f"{self.base_url}/models"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        data = payload.get("data", [])
        return [str(item["id"]) for item in data if isinstance(item, dict) and "id" in item]

    def chat_completion(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.0,
        seed: int | None = None,
        stream: bool = True,
    ) -> CompletionResult:
        prompt_text = "\n".join(m.get("content", "") for m in messages)
        est_prompt = estimate_tokens(prompt_text)

        if stream:
            res = self._chat_stream(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                include_usage=True,
                est_prompt=est_prompt,
            )
            if res.error is None:
                return res
            # Retry without stream_options if server rejects it (HTTP 400/422)
            if "HTTP 400" in res.error or "HTTP 422" in res.error:
                res2 = self._chat_stream(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=seed,
                    include_usage=False,
                    est_prompt=est_prompt,
                )
                if res2.error is None:
                    return res2
            # Clean fallback to non-streaming if SSE failed
            fallback = self._chat_non_stream(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                est_prompt=est_prompt,
            )
            if fallback.error is None:
                return fallback
            return res

        return self._chat_non_stream(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            est_prompt=est_prompt,
        )

    def _build_payload(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        seed: int | None,
        stream: bool,
        include_usage: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 1.0,
            "stream": stream,
        }
        if seed is not None:
            payload["seed"] = seed
        if stream and include_usage:
            payload["stream_options"] = {"include_usage": True}
        return payload

    def _chat_stream(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        seed: int | None,
        include_usage: bool,
        est_prompt: int,
    ) -> CompletionResult:
        url = f"{self.base_url}/chat/completions"
        payload = self._build_payload(
            model, messages, max_tokens, temperature, seed, stream=True, include_usage=include_usage
        )
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=self._headers(), method="POST")

        t_start = time.perf_counter()
        t_first: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        chunk_tokens = 0
        prompt_tokens = 0
        completion_tokens = 0

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                # Some servers ignore stream=True and return a plain JSON body
                if "application/json" in ctype and "text/event-stream" not in ctype:
                    raw = resp.read().decode("utf-8", errors="replace")
                    t_end = time.perf_counter()
                    return self._parse_json_response(
                        raw, t_start, t_end, est_prompt, used_streaming=False
                    )

                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    usage = event.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens"):
                            prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens"):
                            completion_tokens = int(usage["completion_tokens"])

                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    c_piece = delta.get("content")
                    r_piece = delta.get("reasoning_content") or delta.get("reasoning")
                    if c_piece:
                        if t_first is None:
                            t_first = time.perf_counter()
                        content_parts.append(str(c_piece))
                        chunk_tokens += 1
                    if r_piece:
                        if t_first is None:
                            t_first = time.perf_counter()
                        reasoning_parts.append(str(r_piece))
                        chunk_tokens += 1

            t_end = time.perf_counter()
            text = "".join(content_parts)
            reasoning = "".join(reasoning_parts)
            ttft_ms = ((t_first if t_first is not None else t_end) - t_start) * 1000.0
            total_ms = (t_end - t_start) * 1000.0

            if prompt_tokens <= 0:
                prompt_tokens = est_prompt
            if completion_tokens <= 0:
                combined = text + ("\n" + reasoning if reasoning else "")
                completion_tokens = max(chunk_tokens, estimate_tokens(combined)) if combined else 0

            return CompletionResult(
                text=text,
                reasoning=reasoning,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                ttft_ms=ttft_ms,
                total_ms=total_ms,
                used_streaming=True,
                error=None,
            )
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
            return CompletionResult(
                text="",
                reasoning="",
                prompt_tokens=est_prompt,
                completion_tokens=0,
                ttft_ms=0.0,
                total_ms=(time.perf_counter() - t_start) * 1000.0,
                used_streaming=True,
                error=f"HTTP {exc.code}: {detail}",
            )
        except Exception as exc:  # noqa: BLE001
            return CompletionResult(
                text="",
                reasoning="",
                prompt_tokens=est_prompt,
                completion_tokens=0,
                ttft_ms=0.0,
                total_ms=(time.perf_counter() - t_start) * 1000.0,
                used_streaming=True,
                error=f"{type(exc).__name__}: {exc}",
            )

    def _chat_non_stream(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        seed: int | None,
        est_prompt: int,
    ) -> CompletionResult:
        url = f"{self.base_url}/chat/completions"
        payload = self._build_payload(
            model, messages, max_tokens, temperature, seed, stream=False, include_usage=False
        )
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=self._headers(), method="POST")
        t_start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            t_end = time.perf_counter()
            return self._parse_json_response(raw, t_start, t_end, est_prompt, used_streaming=False)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
            return CompletionResult(
                text="",
                reasoning="",
                prompt_tokens=est_prompt,
                completion_tokens=0,
                ttft_ms=0.0,
                total_ms=(time.perf_counter() - t_start) * 1000.0,
                used_streaming=False,
                error=f"HTTP {exc.code}: {detail}",
            )
        except Exception as exc:  # noqa: BLE001
            return CompletionResult(
                text="",
                reasoning="",
                prompt_tokens=est_prompt,
                completion_tokens=0,
                ttft_ms=0.0,
                total_ms=(time.perf_counter() - t_start) * 1000.0,
                used_streaming=False,
                error=f"{type(exc).__name__}: {exc}",
            )

    @staticmethod
    def _parse_json_response(
        raw: str, t_start: float, t_end: float, est_prompt: int, used_streaming: bool
    ) -> CompletionResult:
        data = json.loads(raw)
        choices = data.get("choices") or []
        msg = choices[0].get("message", {}) if choices else {}
        text = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or est_prompt)
        completion_tokens = int(
            usage.get("completion_tokens") or estimate_tokens(text + reasoning)
        )
        total_ms = (t_end - t_start) * 1000.0
        return CompletionResult(
            text=text,
            reasoning=reasoning,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=total_ms,
            total_ms=total_ms,
            used_streaming=used_streaming,
            error=None,
        )


# ---------------------------------------------------------------------------
# Gate 1: Throughput Sweep (1x, 2x, 3x concurrent streams)
# ---------------------------------------------------------------------------


BENCH_TOPICS = [
    "an iterative binary search tree iterator with O(h) memory in Python",
    "a ring buffer lock-free SPSC queue implementation outline in C++20",
    "a radix sort for 32-bit unsigned integers with prefix-sum histograms",
    "a deterministic LRU cache using a hash map and doubly-linked list",
    "an incremental CRC32 lookup table generator and verifier",
    "a streaming sliding-window median calculator using two heaps",
]


def run_throughput_sweep(
    client: OpenAIClient,
    model: str,
    concurrencies: list[int],
    max_tokens: int,
) -> list[ConcurrencyResult]:
    results: list[ConcurrencyResult] = []
    for c in concurrencies:
        barrier = threading.Barrier(c)

        def _worker(slot: int) -> CompletionResult:
            topic = BENCH_TOPICS[(c + slot) % len(BENCH_TOPICS)]
            messages = [
                {
                    "role": "system",
                    "content": "You are a concise systems engineer. Respond directly with clean code and brief explanation.",
                },
                {
                    "role": "user",
                    "content": f"[Throughput Stream {slot + 1}/{c}] Write {topic}. Aim for roughly {max_tokens} tokens.",
                },
            ]
            barrier.wait()
            return client.chat_completion(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.0,
                seed=100 + slot,
                stream=True,
            )

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
            futs = [pool.submit(_worker, i) for i in range(c)]
            stream_res = [f.result() for f in futs]
        wall_s = max(1e-6, time.perf_counter() - t0)

        ok = [r for r in stream_res if r.error is None and r.completion_tokens > 0]
        errs = [r.error for r in stream_res if r.error is not None]
        total_tokens = sum(r.completion_tokens for r in ok)
        agg_tok_s = total_tokens / wall_s if ok else 0.0
        per_stream_rates = [
            r.completion_tokens / max(1e-6, r.total_ms / 1000.0) for r in ok
        ]
        per_stream_tok_s = statistics.mean(per_stream_rates) if per_stream_rates else 0.0
        ttfts = [r.ttft_ms for r in ok]
        mean_ttft = statistics.mean(ttfts) if ttfts else 0.0
        max_ttft = max(ttfts) if ttfts else 0.0
        used_streaming = all(r.used_streaming for r in ok) if ok else False
        passed = (len(ok) == c) and (total_tokens > 0)

        results.append(
            ConcurrencyResult(
                concurrency=c,
                ok_streams=len(ok),
                total_streams=c,
                total_tokens=total_tokens,
                wall_s=wall_s,
                aggregate_tok_s=agg_tok_s,
                per_stream_tok_s=per_stream_tok_s,
                mean_ttft_ms=mean_ttft,
                max_ttft_ms=max_ttft,
                used_streaming=used_streaming,
                passed=passed,
                errors=errs,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Gate 2: Determinism / Bit-Exact Smoke Check
# ---------------------------------------------------------------------------


def run_determinism_check(
    client: OpenAIClient,
    model: str,
    max_tokens: int,
) -> DeterminismResult:
    det_max_tokens = min(max_tokens, 128)
    messages = [
        {
            "role": "system",
            "content": "Respond deterministically and concisely.",
        },
        {
            "role": "user",
            "content": (
                "Determinism check: list the first 8 prime numbers separated by commas, "
                "then explain in two sentences why causal attention preserves prefix invariance."
            ),
        },
    ]

    r1 = client.chat_completion(
        model=model,
        messages=messages,
        max_tokens=det_max_tokens,
        temperature=0.0,
        seed=42,
        stream=True,
    )
    r2 = client.chat_completion(
        model=model,
        messages=messages,
        max_tokens=det_max_tokens,
        temperature=0.0,
        seed=42,
        stream=True,
    )
    latency_ms = r1.total_ms + r2.total_ms

    if r1.error or r2.error:
        return DeterminismResult(
            passed=False,
            status="ERROR",
            len_run1=len(r1.text),
            len_run2=len(r2.text),
            sha256_run1="",
            sha256_run2="",
            first_diff_index=None,
            latency_ms=latency_ms,
            detail=f"run1_err={r1.error}, run2_err={r2.error}",
        )

    s1 = f"{r1.reasoning}\n{r1.text}" if r1.reasoning else r1.text
    s2 = f"{r2.reasoning}\n{r2.text}" if r2.reasoning else r2.text
    h1 = hashlib.sha256(s1.encode("utf-8")).hexdigest()[:12]
    h2 = hashlib.sha256(s2.encode("utf-8")).hexdigest()[:12]

    if not s1:
        return DeterminismResult(
            passed=False,
            status="ERROR",
            len_run1=0,
            len_run2=len(s2),
            sha256_run1=h1,
            sha256_run2=h2,
            first_diff_index=0,
            latency_ms=latency_ms,
            detail="Empty completion returned",
        )

    if s1 == s2:
        return DeterminismResult(
            passed=True,
            status="PASS",
            len_run1=len(s1),
            len_run2=len(s2),
            sha256_run1=h1,
            sha256_run2=h2,
            first_diff_index=None,
            latency_ms=latency_ms,
            detail=f"Exact match ({len(s1)} chars, sha256={h1})",
        )

    diff_idx = 0
    for i, (a, b) in enumerate(zip(s1, s2)):
        if a != b:
            diff_idx = i
            break
    else:
        diff_idx = min(len(s1), len(s2))

    return DeterminismResult(
        passed=False,
        status="DIFF",
        len_run1=len(s1),
        len_run2=len(s2),
        sha256_run1=h1,
        sha256_run2=h2,
        first_diff_index=diff_idx,
        latency_ms=latency_ms,
        detail=f"Diverged at char {diff_idx} (sha256 {h1} vs {h2})",
    )


# ---------------------------------------------------------------------------
# Gate 3: Quality Smoke Suite (5 Deterministic Code + Math + JSON Checks)
# ---------------------------------------------------------------------------


def _extract_answer_int(text: str) -> int | None:
    m = re.search(r"<answer>\s*([+-]?\d[\d,]*)\s*</answer>", text, flags=re.IGNORECASE)
    if m:
        return int(m.group(1).replace(",", ""))
    nums = re.findall(r"(?<![A-Za-z0-9_])[+-]?\d+(?![A-Za-z0-9_])", text)
    if nums:
        return int(nums[-1])
    return None


def _extract_code_block(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def _safe_eval_rle_function(code: str) -> tuple[bool, str]:
    """AST-validate and unit-test a generated `run_length_encode` function."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    forbidden_nodes = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)
    forbidden_names = {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
    }
    for node in ast.walk(tree):
        if isinstance(node, forbidden_nodes):
            return False, f"Disallowed AST node: {type(node).__name__}"
        if isinstance(node, ast.Name) and (
            node.id in forbidden_names or node.id.startswith("__")
        ):
            return False, f"Disallowed identifier: {node.id}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"Disallowed dunder attribute: {node.attr}"

    safe_builtins = {
        "len": len,
        "range": range,
        "enumerate": enumerate,
        "str": str,
        "int": int,
        "list": list,
        "tuple": tuple,
        "dict": dict,
        "set": set,
        "zip": zip,
        "min": min,
        "max": max,
        "sum": sum,
        "bool": bool,
        "isinstance": isinstance,
        "ValueError": ValueError,
        "TypeError": TypeError,
    }
    ns: dict[str, Any] = {"__builtins__": safe_builtins}
    try:
        exec(compile(tree, "<model_code>", "exec"), ns, ns)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return False, f"Exec error: {exc}"

    fn = ns.get("run_length_encode")
    if not callable(fn):
        return False, "Missing callable `run_length_encode`"

    cases = [
        ("", ""),
        ("a", "a1"),
        ("aaabbc", "a3b2c1"),
        ("abcd", "a1b1c1d1"),
        ("zzzzz", "z5"),
    ]
    for inp, expected in cases:
        try:
            got = fn(inp)
        except Exception as exc:  # noqa: BLE001
            return False, f"Runtime error on {inp!r}: {exc}"
        if got != expected:
            return False, f"Mismatch on {inp!r}: got {got!r}, expected {expected!r}"
    return True, f"AST clean, {len(cases)}/{len(cases)} unit tests passed"


def _extract_json_object(text: str) -> tuple[dict[str, Any] | None, str]:
    stripped = text.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    candidate = m.group(1).strip() if m else stripped
    # If there is leading/trailing prose, try outermost {...}
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = candidate[start : end + 1]
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc}"
    if not isinstance(obj, dict):
        return None, f"Expected JSON object, got {type(obj).__name__}"
    return obj, "Valid JSON object"


def run_quality_suite(client: OpenAIClient, model: str) -> list[QualityCheckResult]:
    checks: list[QualityCheckResult] = []

    # Q1: Exact Integer Arithmetic
    q1_res = client.chat_completion(
        model=model,
        messages=[
            {
                "role": "user",
                "content": (
                    "Compute the exact integer value of (37 * 19) - (144 / 12) + 85. "
                    "Reply with ONLY the final integer inside <answer>...</answer> tags."
                ),
            }
        ],
        max_tokens=1024,
        temperature=0.0,
        seed=42,
        stream=True,
    )
    if q1_res.error:
        checks.append(QualityCheckResult("Q1_math_arith", "Math", False, q1_res.total_ms, q1_res.error))
    else:
        got = _extract_answer_int(q1_res.text or q1_res.reasoning)
        ok = got == 776
        checks.append(
            QualityCheckResult(
                "Q1_math_arith",
                "Math",
                ok,
                q1_res.total_ms,
                f"got={got}, expected=776",
            )
        )

    # Q2: Exact Sum of Squares
    q2_res = client.chat_completion(
        model=model,
        messages=[
            {
                "role": "user",
                "content": (
                    "What is the exact sum of the squares of the first 10 positive integers "
                    "(1^2 + 2^2 + ... + 10^2)? "
                    "Reply with ONLY the final integer inside <answer>...</answer> tags."
                ),
            }
        ],
        max_tokens=1024,
        temperature=0.0,
        seed=42,
        stream=True,
    )
    if q2_res.error:
        checks.append(QualityCheckResult("Q2_math_series", "Math", False, q2_res.total_ms, q2_res.error))
    else:
        got = _extract_answer_int(q2_res.text or q2_res.reasoning)
        ok = got == 385
        checks.append(
            QualityCheckResult(
                "Q2_math_series",
                "Math",
                ok,
                q2_res.total_ms,
                f"got={got}, expected=385",
            )
        )

    # Q3: Verifiable Python Function (AST + Unit Tests)
    q3_res = client.chat_completion(
        model=model,
        messages=[
            {
                "role": "user",
                "content": (
                    "Write a pure Python function `def run_length_encode(s: str) -> str:` "
                    "that encodes consecutive identical characters as `<char><count>` "
                    "(e.g. 'aaabbc' -> 'a3b2c1', '' -> ''). "
                    "Put only the function in a ```python code block with no imports."
                ),
            }
        ],
        max_tokens=1024,
        temperature=0.0,
        seed=42,
        stream=True,
    )
    if q3_res.error:
        checks.append(QualityCheckResult("Q3_code_rle", "Code", False, q3_res.total_ms, q3_res.error))
    else:
        code = _extract_code_block(q3_res.text or q3_res.reasoning)
        ok, detail = _safe_eval_rle_function(code)
        checks.append(QualityCheckResult("Q3_code_rle", "Code", ok, q3_res.total_ms, detail))

    # Q4: Deterministic Code Execution Trace
    q4_res = client.chat_completion(
        model=model,
        messages=[
            {
                "role": "user",
                "content": (
                    "What exact integer does the following Python code print?\n"
                    "```python\n"
                    "x = 1\n"
                    "for i in range(1, 6):\n"
                    "    if i % 2 == 0:\n"
                    "        x += i * 3\n"
                    "    else:\n"
                    "        x += i\n"
                    "print(x)\n"
                    "```\n"
                    "Reply with ONLY the final integer inside <answer>...</answer> tags."
                ),
            }
        ],
        max_tokens=1024,
        temperature=0.0,
        seed=42,
        stream=True,
    )
    if q4_res.error:
        checks.append(QualityCheckResult("Q4_code_trace", "Code", False, q4_res.total_ms, q4_res.error))
    else:
        got = _extract_answer_int(q4_res.text or q4_res.reasoning)
        ok = got == 28
        checks.append(
            QualityCheckResult(
                "Q4_code_trace",
                "Code",
                ok,
                q4_res.total_ms,
                f"got={got}, expected=28",
            )
        )

    # Q5: Strict JSON-Schema Check
    q5_res = client.chat_completion(
        model=model,
        messages=[
            {
                "role": "user",
                "content": (
                    "Return ONLY a valid JSON object (no prose) matching these exact keys and values:\n"
                    '{"architecture": "moe", "layers": 48, "experts": 384, "top_k": 8, '
                    '"tags": ["local", "verified"]}'
                ),
            }
        ],
        max_tokens=1024,
        temperature=0.0,
        seed=42,
        stream=True,
    )
    if q5_res.error:
        checks.append(QualityCheckResult("Q5_json_schema", "JSON", False, q5_res.total_ms, q5_res.error))
    else:
        obj, parse_msg = _extract_json_object(q5_res.text or q5_res.reasoning)
        if obj is None:
            checks.append(QualityCheckResult("Q5_json_schema", "JSON", False, q5_res.total_ms, parse_msg))
        else:
            valid = (
                obj.get("architecture") == "moe"
                and type(obj.get("layers")) is int
                and obj.get("layers") == 48
                and type(obj.get("experts")) is int
                and obj.get("experts") == 384
                and type(obj.get("top_k")) is int
                and obj.get("top_k") == 8
                and isinstance(obj.get("tags"), list)
                and all(isinstance(t, str) for t in obj["tags"])
                and "local" in obj["tags"]
                and "verified" in obj["tags"]
            )
            detail = "Schema & values exact match" if valid else f"Schema mismatch: {obj}"
            checks.append(QualityCheckResult("Q5_json_schema", "JSON", valid, q5_res.total_ms, detail))

    return checks


# ---------------------------------------------------------------------------
# Gate 4: Verbatim Needle-in-a-Haystack Check (50% Depth)
# ---------------------------------------------------------------------------


_FILLER_TEMPLATES = [
    "Telemetry record #{idx:05d}: rack-sensor voltage stabilized at 12.{d1}V with fan duty {d2}% across nominal thermal envelope.",
    "Archive entry #{idx:05d}: checksum segment 0x{hex4} verified against rolling ledger block {idx:05d} without parity faults.",
    "Scheduler log #{idx:05d}: worker slot {d1} completed compaction pass in {d2} ms and released transient scratch buffers.",
    "Storage audit #{idx:05d}: sequential block scan offset {off} KiB confirmed clean metadata headers and aligned pages.",
]


def build_needle_prompt(target_tokens: int) -> tuple[str, str]:
    """Generate deterministic filler context with a unique passkey at 50% depth."""
    digest = hashlib.sha256(f"local-ai-lab-needle-{target_tokens}".encode("utf-8")).hexdigest()[:6].upper()
    passkey = f"LAB-KEY-{digest}-{target_tokens}"

    # ~4 chars per token calibration; leave small margin for instruction wrapper
    target_chars = max(512, (target_tokens - 64) * 4)
    half_chars = target_chars // 2

    needle_line = (
        f"CRITICAL VERIFICATION RECORD: The exact secret passkey is {passkey}. "
        "Remember and quote this verbatim passkey when asked."
    )

    lines_before: list[str] = []
    char_count = 0
    idx = 1
    while char_count < half_chars:
        tpl = _FILLER_TEMPLATES[idx % len(_FILLER_TEMPLATES)]
        line = tpl.format(
            idx=idx,
            d1=(idx * 7) % 10,
            d2=30 + ((idx * 13) % 55),
            hex4=f"{(idx * 2654435761) & 0xFFFF:04X}",
            off=idx * 64,
        )
        lines_before.append(line)
        char_count += len(line) + 1
        idx += 1

    lines_after: list[str] = []
    char_count_after = 0
    while char_count_after < half_chars:
        tpl = _FILLER_TEMPLATES[idx % len(_FILLER_TEMPLATES)]
        line = tpl.format(
            idx=idx,
            d1=(idx * 7) % 10,
            d2=30 + ((idx * 13) % 55),
            hex4=f"{(idx * 2654435761) & 0xFFFF:04X}",
            off=idx * 64,
        )
        lines_after.append(line)
        char_count_after += len(line) + 1
        idx += 1

    haystack = "\n".join(lines_before + [needle_line] + lines_after)
    prompt = (
        "You are inspecting a long telemetry log. Locate the exact secret passkey hidden "
        "inside the log below.\n\n"
        f"{haystack}\n\n"
        "Question: What is the exact secret passkey hidden in the log above? "
        "Reply with ONLY the verbatim passkey string."
    )
    return prompt, passkey


def run_needle_suite(
    client: OpenAIClient,
    model: str,
    depths: list[int],
) -> list[NeedleResult]:
    results: list[NeedleResult] = []
    for depth in depths:
        prompt, passkey = build_needle_prompt(depth)
        res = client.chat_completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.0,
            seed=42,
            stream=True,
        )
        if res.error:
            results.append(
                NeedleResult(
                    target_depth=depth,
                    prompt_tokens=res.prompt_tokens,
                    passkey=passkey,
                    passed=False,
                    ttft_ms=res.ttft_ms,
                    total_ms=res.total_ms,
                    est_prefill_tok_s=0.0,
                    detail=res.error,
                )
            )
            continue

        recalled = passkey in res.text
        prefill_s = max(1e-4, res.ttft_ms / 1000.0)
        est_prefill = res.prompt_tokens / prefill_s
        detail = (
            f"Exact recall at 50% depth ({passkey})"
            if recalled
            else f"Missed passkey {passkey} (got: {res.text.strip()[:60]!r})"
        )
        results.append(
            NeedleResult(
                target_depth=depth,
                prompt_tokens=res.prompt_tokens,
                passkey=passkey,
                passed=recalled,
                ttft_ms=res.ttft_ms,
                total_ms=res.total_ms,
                est_prefill_tok_s=est_prefill,
                detail=detail,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Built-In Ephemeral Mock OpenAI Server (--self-test)
# ---------------------------------------------------------------------------


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    """Deterministic OpenAI-compatible mock server for `--self-test`."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Silence per-request stderr spam during self-test
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/").endswith("/models"):
            payload = {
                "object": "list",
                "data": [{"id": "mock-inkling-2-small", "object": "model"}],
            }
            self._send_json(200, payload)
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send_json(404, {"error": "not found"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length)
        req = json.loads(raw_body.decode("utf-8"))
        messages = req.get("messages") or []
        user_msg = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        max_tokens = int(req.get("max_tokens", 128))
        stream = bool(req.get("stream", False))
        model = str(req.get("model", "mock-inkling-2-small"))

        prompt_tokens = estimate_tokens(
            "\n".join(m.get("content", "") for m in messages)
        )
        reply_text = self._generate_reply(user_msg, max_tokens)

        # Simulate brief prefill latency proportional to prompt length
        time.sleep(min(0.035, 0.002 + prompt_tokens * 1.2e-6))

        if not stream:
            comp_tokens = estimate_tokens(reply_text)
            payload = {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "total_tokens": prompt_tokens + comp_tokens,
                },
            }
            self._send_json(200, payload)
            return

        # Stream deterministic word/piece tokens via SSE
        pieces = re.findall(r"\S+\s*|\n+", reply_text) or [reply_text]
        comp_tokens = len(pieces)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        for piece in pieces:
            chunk = {
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [
                    {"index": 0, "delta": {"content": piece}, "finish_reason": None}
                ],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.flush()
            time.sleep(0.0005)

        final_chunk = {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": comp_tokens,
                "total_tokens": prompt_tokens + comp_tokens,
            },
        }
        self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(encoded)

    @staticmethod
    def _generate_reply(user_msg: str, max_tokens: int) -> str:
        # Needle check
        needle_match = re.search(r"LAB-KEY-[A-F0-9]{6}-\d+", user_msg)
        if needle_match and "exact secret passkey" in user_msg.lower():
            return needle_match.group(0)

        # Quality Q1
        if "(37 * 19) - (144 / 12) + 85" in user_msg:
            return "<answer>776</answer>"

        # Quality Q2
        if "first 10 positive integers" in user_msg and "1^2 + 2^2" in user_msg:
            return "<answer>385</answer>"

        # Quality Q3
        if "def run_length_encode" in user_msg:
            return (
                "```python\n"
                "def run_length_encode(s: str) -> str:\n"
                "    if not s:\n"
                "        return ''\n"
                "    out = []\n"
                "    prev = s[0]\n"
                "    count = 1\n"
                "    for ch in s[1:]:\n"
                "        if ch == prev:\n"
                "            count += 1\n"
                "        else:\n"
                "            out.append(f'{prev}{count}')\n"
                "            prev = ch\n"
                "            count = 1\n"
                "    out.append(f'{prev}{count}')\n"
                "    return ''.join(out)\n"
                "```"
            )

        # Quality Q4
        if "for i in range(1, 6):" in user_msg and "x += i * 3" in user_msg:
            return "<answer>28</answer>"

        # Quality Q5
        if '"architecture": "moe"' in user_msg and '"experts": 384' in user_msg:
            return json.dumps(
                {
                    "architecture": "moe",
                    "layers": 48,
                    "experts": 384,
                    "top_k": 8,
                    "tags": ["local", "verified"],
                }
            )

        # Determinism check
        if "Determinism check:" in user_msg:
            return (
                "2, 3, 5, 7, 11, 13, 17, 19. "
                "Causal attention masks every key position strictly after the current query position. "
                "Therefore dropping later tokens cannot alter any earlier token hidden state or logit."
            )

        # Throughput sweep synthetic response sized to max_tokens
        n_words = max(16, min(max_tokens, 256))
        vocab = [
            "def", "step", "buffer", "index", "cache", "prefix", "mask", "state",
            "value", "token", "stream", "batch", "layer", "router", "expert", "return",
        ]
        words = [f"{vocab[i % len(vocab)]}_{i % 13}" for i in range(n_words)]
        return " ".join(words)


class EphemeralMockServer:
    """Context manager running `_MockOpenAIHandler` on `127.0.0.1:0`."""

    def __init__(self) -> None:
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> "EphemeralMockServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Markdown Scorecard Renderer
# ---------------------------------------------------------------------------


def render_markdown_scorecard(report: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = report["meta"]
    summary = report["summary"]
    verdict = "PASS" if summary["all_passed"] else "FAIL"

    lines.append("## Local AI Lab — Endpoint Verification Scorecard")
    lines.append("")
    lines.append(f"- **Endpoint:** `{meta['base_url']}`")
    lines.append(f"- **Model:** `{meta['model']}`")
    lines.append(f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`")
    lines.append(
        f"- **Overall Verdict:** **{verdict}** "
        f"(Throughput: `{summary['throughput_passed']}`, "
        f"Determinism: `{summary['determinism_status']}`, "
        f"Quality: `{summary['quality_score']}`, "
        f"Needle: `{summary['needle_score']}`)"
    )
    lines.append("")

    # 1. Throughput table
    lines.append("### 1. Throughput Sweep (SSE Streaming)")
    lines.append("")
    lines.append("| Concurrency | Streams OK | Aggregate tok/s | Per-Stream tok/s | Mean TTFT (ms) | Wall (s) | Status |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for row in report["throughput"]:
        status = "PASS" if row["passed"] else "FAIL"
        lines.append(
            f"| {row['concurrency']}x | {row['ok_streams']}/{row['total_streams']} "
            f"| {row['aggregate_tok_s']:.1f} | {row['per_stream_tok_s']:.1f} "
            f"| {row['mean_ttft_ms']:.1f} | {row['wall_s']:.2f} | {status} |"
        )
    lines.append("")

    # 2. Determinism & Quality table
    lines.append("### 2. Determinism & Quality Smoke Suite")
    lines.append("")
    lines.append("| Gate / Check | Category | Result | Latency (ms) | Detail |")
    lines.append("| :--- | :---: | :---: | :---: | :--- |")
    det = report["determinism"]
    lines.append(
        f"| `DET_bit_exact` | Determinism | **{det['status']}** | {det['latency_ms']:.1f} | {det['detail']} |"
    )
    for chk in report["quality"]:
        res_str = "**PASS**" if chk["passed"] else "**FAIL**"
        lines.append(
            f"| `{chk['check_id']}` | {chk['category']} | {res_str} | {chk['latency_ms']:.1f} | {chk['detail']} |"
        )
    lines.append("")

    # 3. Needle table
    lines.append("### 3. Verbatim Needle-in-a-Haystack (50% Depth)")
    lines.append("")
    if not report["needle"]:
        lines.append("_Skipped via `--skip-needle`._")
    else:
        lines.append("| Target Depth | Prompt Tokens | TTFT (ms) | Est. Prefill tok/s | Result | Detail |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :--- |")
        for nd in report["needle"]:
            res_str = "**PASS**" if nd["passed"] else "**FAIL**"
            lines.append(
                f"| {nd['target_depth']} | {nd['prompt_tokens']} | {nd['ttft_ms']:.1f} "
                f"| {nd['est_prefill_tok_s']:.0f} | {res_str} | {nd['detail']} |"
            )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Suite Orchestrator & CLI
# ---------------------------------------------------------------------------


def run_suite(
    base_url: str,
    model: str | None,
    api_key: str | None,
    concurrencies: list[int],
    max_tokens: int,
    needle_depths: list[int],
    skip_needle: bool,
    timeout: float,
) -> dict[str, Any]:
    client = OpenAIClient(base_url=base_url, api_key=api_key, timeout=timeout)

    resolved_model = model
    if not resolved_model:
        try:
            models = client.list_models()
            resolved_model = models[0] if models else "default"
        except Exception:  # noqa: BLE001
            resolved_model = "default"

    throughput = run_throughput_sweep(client, resolved_model, concurrencies, max_tokens)
    determinism = run_determinism_check(client, resolved_model, max_tokens)
    quality = run_quality_suite(client, resolved_model)
    needle = [] if skip_needle else run_needle_suite(client, resolved_model, needle_depths)

    tp_ok = all(r.passed for r in throughput)
    q_passed = sum(1 for c in quality if c.passed)
    n_passed = sum(1 for n in needle if n.passed)
    all_passed = (
        tp_ok
        and determinism.passed
        and (q_passed == len(quality))
        and (n_passed == len(needle))
    )

    return {
        "meta": {
            "base_url": base_url,
            "model": resolved_model,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "max_tokens": max_tokens,
            "concurrencies": concurrencies,
            "needle_depths": [] if skip_needle else needle_depths,
        },
        "summary": {
            "all_passed": all_passed,
            "throughput_passed": "PASS" if tp_ok else "FAIL",
            "determinism_status": determinism.status,
            "quality_score": f"{q_passed}/{len(quality)}",
            "needle_score": "SKIPPED" if skip_needle else f"{n_passed}/{len(needle)}",
        },
        "throughput": [dataclasses.asdict(r) for r in throughput],
        "determinism": dataclasses.asdict(determinism),
        "quality": [dataclasses.asdict(r) for r in quality],
        "needle": [dataclasses.asdict(r) for r in needle],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify speed, determinism, quality, and needle recall on any OpenAI-compatible LLM server."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-compatible base URL (default: http://127.0.0.1:8000/v1)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model ID to query (auto-detected from GET /v1/models if omitted)",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY"),
        help="Optional Bearer API key (defaults to OPENAI_API_KEY env var)",
    )
    parser.add_argument(
        "--concurrency",
        default="1,2,3",
        help="Comma-separated concurrency levels for throughput sweep (default: 1,2,3)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max completion tokens per throughput stream (default: 256)",
    )
    parser.add_argument(
        "--needle-depths",
        default="4096,16384",
        help="Comma-separated target prompt token depths for 50%%-depth needle test (default: 4096,16384)",
    )
    parser.add_argument(
        "--skip-needle",
        action="store_true",
        help="Skip the Needle-in-a-Haystack context recall check",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="HTTP request timeout in seconds (default: 180)",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write full JSON verification report",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Launch an ephemeral local mock OpenAI server on 127.0.0.1:0 and run the full suite end-to-end",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    concurrencies = parse_int_csv(args.concurrency, "--concurrency")
    needle_depths = parse_int_csv(args.needle_depths, "--needle-depths")

    if args.self_test:
        with EphemeralMockServer() as mock_srv:
            report = run_suite(
                base_url=mock_srv.base_url,
                model=args.model,
                api_key=args.api_key,
                concurrencies=concurrencies,
                max_tokens=args.max_tokens,
                needle_depths=needle_depths,
                skip_needle=args.skip_needle,
                timeout=args.timeout,
            )
    else:
        report = run_suite(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            concurrencies=concurrencies,
            max_tokens=args.max_tokens,
            needle_depths=needle_depths,
            skip_needle=args.skip_needle,
            timeout=args.timeout,
        )

    print(render_markdown_scorecard(report))

    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"Wrote JSON report to `{args.json_out}`")

    return 0 if report["summary"]["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
