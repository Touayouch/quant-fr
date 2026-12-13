"""Petit client de l'API compatible OpenAI, avec mesure du temps de première réponse et du débit."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import httpx


@dataclass
class Result:
    ok: bool
    text: str = ""
    ttft: float | None = None  # secondes jusqu'au premier token
    latency: float = 0.0  # secondes jusqu'à la fin de la réponse
    output_tokens: int = 0
    error: str = ""


def headers(api_key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


async def stream_chat(
    client: httpx.AsyncClient, model: str, messages: list[dict], max_tokens: int = 256, **extra
) -> Result:
    """Une requête en streaming ; le nombre de tokens vient du champ usage renvoyé à la fin."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        **extra,
    }
    t0 = time.perf_counter()
    res = Result(ok=False)
    parts: list[str] = []
    try:
        async with client.stream("POST", "/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                res.error = f"HTTP {r.status_code} : {(await r.aread()).decode(errors='replace')[:300]}"
                return res
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = (delta.get("content") or "") + (
                        delta.get("reasoning_content") or delta.get("reasoning") or ""
                    )
                    if piece:
                        if res.ttft is None:
                            res.ttft = time.perf_counter() - t0
                        parts.append(delta.get("content") or "")
                if chunk.get("usage"):
                    res.output_tokens = chunk["usage"].get("completion_tokens", 0)
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        res.error = f"{type(e).__name__} : {e}"
        return res
    res.latency = time.perf_counter() - t0
    res.text = "".join(parts)
    res.ok = True
    return res


def percentile(values: list[float], q: float) -> float | None:
    """Percentile par interpolation linéaire (q entre 0 et 100)."""
    if not values:
        return None
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)
