"""Vérifie qu'un serveur QUANT-FR fonctionne, après installation ou mise à jour.

    python scripts/check_api.py --url http://localhost:8000 --api-key "$CLE"

Contrôles : santé, liste des modèles, réponse en français, sortie JSON, appel d'outil, raisonnement (Qwen3), streaming, refus sans clé, métriques.
Code de sortie 0 si tout passe, 1 sinon.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quant_fr.client import headers, stream_chat  # noqa: E402

TOOL = {"type": "function", "function": {
    "name": "chercher_client", "description": "Recherche une fiche client par nom d'entreprise.",
    "parameters": {"type": "object", "properties": {"nom": {"type": "string"}}, "required": ["nom"]}}}
FRENCH_WORDS = {"le", "la", "les", "de", "des", "et", "est", "un", "une", "pour", "en", "du", "que", "qui"}


def looks_french(text: str) -> bool:
    words = [w.strip(".,;:!?«»()\"'").lower() for w in text.split()]
    return len(words) >= 5 and sum(w in FRENCH_WORDS for w in words) / len(words) >= 0.08


async def checks(url: str, api_key: str | None, model: str | None) -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []
    async with httpx.AsyncClient(base_url=url, headers=headers(api_key), timeout=180) as c:
        try:
            r = await c.get("/health")
            out.append(("santé (/health)", r.status_code == 200, f"HTTP {r.status_code}"))
        except httpx.HTTPError as e:
            return [("santé (/health)", False, f"serveur injoignable : {e}")]

        r = await c.get("/v1/models")
        names = [m["id"] for m in r.json().get("data", [])] if r.status_code == 200 else []
        out.append(("liste des modèles", bool(names), ", ".join(names) or f"HTTP {r.status_code}"))
        model = model or (names[0] if names else "")

        r = await c.post("/v1/chat/completions", json={
            "model": model, "temperature": 0, "max_tokens": 200,
            "messages": [{"role": "user", "content": "En deux phrases, à quoi sert un contrat de travail ?"}]})
        text = (r.json()["choices"][0]["message"].get("content") or "") if r.status_code == 200 else ""
        out.append(("réponse en français", looks_french(text), text[:120].replace("\n", " ") or f"HTTP {r.status_code}"))

        r = await c.post("/v1/chat/completions", json={
            "model": model, "temperature": 0, "max_tokens": 200, "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "Extrais le nom et la ville en JSON (clés nom, ville) : "
                                                      "« Mme Durand habite à Lyon. »"}]})
        try:
            data = json.loads(r.json()["choices"][0]["message"]["content"])
            ok = isinstance(data, dict) and "lyon" in json.dumps(data, ensure_ascii=False).lower()
            out.append(("sortie JSON", ok, json.dumps(data, ensure_ascii=False)[:120]))
        except (KeyError, IndexError, TypeError, ValueError):
            out.append(("sortie JSON", False, f"HTTP {r.status_code} : réponse non JSON"))

        r = await c.post("/v1/chat/completions", json={
            "model": model, "temperature": 0, "max_tokens": 200, "tools": [TOOL], "tool_choice": "auto",
            "messages": [{"role": "user", "content": "Retrouve-moi la fiche client de Transports Merlin."}]})
        try:
            call = r.json()["choices"][0]["message"]["tool_calls"][0]["function"]
            ok = call["name"] == "chercher_client" and "merlin" in json.loads(call["arguments"])["nom"].lower()
            out.append(("appel d'outil", ok, f"{call['name']} {call['arguments']}"))
        except (KeyError, IndexError, TypeError, ValueError):
            out.append(("appel d'outil", False, f"HTTP {r.status_code} : {r.text[:200]}"))

        if "qwen3" in model:
            r = await c.post("/v1/chat/completions", json={
                "model": model, "temperature": 0, "max_tokens": 1500, "chat_template_kwargs": {"enable_thinking": True},
                "messages": [{"role": "user", "content": "Un article coûte 80 € après une remise de 20 %. "
                                                          "Quel était son prix avant remise ?"}]})
            msg = r.json()["choices"][0]["message"] if r.status_code == 200 else {}
            thought, text = msg.get("reasoning") or msg.get("reasoning_content") or "", msg.get("content") or ""
            out.append(("raisonnement", bool(thought) and "100" in text,
                        f"{len(thought)} caractères de réflexion, réponse : {text[-80:]!r}" if msg else f"HTTP {r.status_code}"))

        res = await stream_chat(c, model, [{"role": "user", "content": "Dis bonjour en une phrase."}], 32)
        out.append(("streaming", res.ok and res.ttft is not None,
                    f"1er token en {res.ttft:.2f} s" if res.ok and res.ttft else res.error or "aucun token reçu"))

    if api_key:
        async with httpx.AsyncClient(base_url=url, timeout=30) as anon:
            r = await anon.get("/v1/models")
            out.append(("refus sans clé", r.status_code == 401, f"HTTP {r.status_code}"))
    async with httpx.AsyncClient(base_url=url, timeout=30) as anon:
        r = await anon.get("/metrics")
        out.append(("métriques (/metrics)", r.status_code == 200 and "vllm:" in r.text, f"HTTP {r.status_code}"))
    return out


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
