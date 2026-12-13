"""Vérifie qu'un serveur QUANT-FR fonctionne, après installation ou mise à jour.

    python scripts/check_api.py --url http://localhost:8000 --api-key "$CLE"

Code de sortie 0 si tous les contrôles passent, 1 sinon.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

import httpx

from quant_fr.client import headers, stream_chat

FRENCH_WORDS = {"le", "la", "les", "de", "des", "et", "est", "un", "une", "pour", "en", "du", "que", "qui"}
FIND_CUSTOMER = {
    "type": "function",
    "function": {
        "name": "chercher_client",
        "description": "Recherche une fiche client par nom d'entreprise.",
        "parameters": {"type": "object", "properties": {"nom": {"type": "string"}}, "required": ["nom"]},
    },
}


def looks_french(text: str) -> bool:
    words = [w.strip(".,;:!?«»()\"'").lower() for w in text.split()]
    return len(words) >= 5 and sum(w in FRENCH_WORDS for w in words) / len(words) >= 0.08


async def ask(client: httpx.AsyncClient, model: str, prompt: str, max_tokens: int = 200, **options) -> dict:
    """Message du modèle ; une réponse HTTP en erreur lève httpx.HTTPStatusError."""
    messages = [{"role": "user", "content": prompt}]
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens, "messages": messages, **options}
    r = await client.post("/v1/chat/completions", json=body)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]


# Chaque contrôle rend (réussi, détail affiché).


async def check_french(client: httpx.AsyncClient, model: str) -> tuple[bool, str]:
    text = (await ask(client, model, "En deux phrases, à quoi sert un contrat de travail ?")).get("content") or ""
    return looks_french(text), text[:120].replace("\n", " ")


async def check_json(client: httpx.AsyncClient, model: str) -> tuple[bool, str]:
    prompt = "Extrais le nom et la ville en JSON (clés nom, ville) : « Mme Durand habite à Lyon. »"
    content = (await ask(client, model, prompt, response_format={"type": "json_object"}))["content"]
    return "lyon" in str(json.loads(content)).lower(), content[:120]


async def check_tool_call(client: httpx.AsyncClient, model: str) -> tuple[bool, str]:
    prompt = "Retrouve-moi la fiche client de Transports Merlin."
    message = await ask(client, model, prompt, tools=[FIND_CUSTOMER], tool_choice="auto")
    call = message["tool_calls"][0]["function"]
    ok = call["name"] == "chercher_client" and "merlin" in json.loads(call["arguments"])["nom"].lower()
    return ok, f"{call['name']} {call['arguments']}"


async def check_reasoning(client: httpx.AsyncClient, model: str) -> tuple[bool, str]:
    prompt = "Un article coûte 80 € après une remise de 20 %. Quel était son prix avant remise ?"
    message = await ask(client, model, prompt, max_tokens=1500, chat_template_kwargs={"enable_thinking": True})
    thought = message.get("reasoning") or message.get("reasoning_content") or ""
    answer = message.get("content") or ""
    return bool(thought) and "100" in answer, f"{len(thought)} caractères de réflexion, réponse : {answer[-80:]!r}"


async def check_streaming(client: httpx.AsyncClient, model: str) -> tuple[bool, str]:
    res = await stream_chat(client, model, [{"role": "user", "content": "Dis bonjour en une phrase."}], 32)
    if res.ok and res.ttft is not None:
        return True, f"1er token en {res.ttft:.2f} s"
    return False, res.error or "aucun token reçu"


async def checks(url: str, api_key: str | None, model: str | None) -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []

    async with httpx.AsyncClient(base_url=url, headers=headers(api_key), timeout=180) as client:
        try:
            r = await client.get("/health")
        except httpx.HTTPError as e:
            return [("santé (/health)", False, f"serveur injoignable : {e}")]
        results.append(("santé (/health)", r.status_code == 200, f"HTTP {r.status_code}"))

        r = await client.get("/v1/models")
        names = [m["id"] for m in r.json().get("data", [])] if r.status_code == 200 else []
        results.append(("liste des modèles", bool(names), ", ".join(names) or f"HTTP {r.status_code}"))
        model = model or (names[0] if names else "")

        api_checks = {
            "réponse en français": check_french,
            "sortie JSON": check_json,
            "appel d'outil": check_tool_call,
            "streaming": check_streaming,
        }
        if "qwen3" in model:
            api_checks["raisonnement"] = check_reasoning
        for name, check in api_checks.items():
            try:
                ok, detail = await check(client, model)
            except (httpx.HTTPError, LookupError, TypeError, ValueError) as e:
                ok, detail = False, f"{type(e).__name__} : {e}"
            results.append((name, ok, detail))

    async with httpx.AsyncClient(base_url=url, timeout=30) as anonymous:
        if api_key:
            r = await anonymous.get("/v1/models")
            results.append(("refus sans clé", r.status_code == 401, f"HTTP {r.status_code}"))
        r = await anonymous.get("/metrics")
        results.append(("métriques (/metrics)", r.status_code == 200 and "vllm:" in r.text, f"HTTP {r.status_code}"))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Vérifie un serveur QUANT-FR.")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--api-key")
    ap.add_argument("--model", help="par défaut, le premier modèle servi")
    args = ap.parse_args()
    results = asyncio.run(checks(args.url, args.api_key, args.model))
    for name, ok, detail in results:
        print(f"{'OK ' if ok else 'ÉCHEC'} {name} — {detail}")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == "__main__":
    main()
