"""Test de charge d'un serveur QUANT-FR (ou de toute API compatible OpenAI).

    python scripts/load_test.py --url http://localhost:8000 --api-key "$CLE" --model quant-fr-qwen3-8b \
        --concurrency 1 4 16 32 --requests 64 --out resultats.json

Pour chaque niveau de concurrence (nombre d'utilisateurs qui attendent une réponse en même temps), le script
envoie des requêtes en continu et mesure : requêtes par seconde, tokens générés par seconde, temps avant le
premier token (TTFT) et durée totale d'une réponse (médiane et 95e percentile).
Les questions viennent de --prompts (un JSON par ligne, champ "prompt") ou d'une petite liste intégrée.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

from quant_fr.client import Result, headers, percentile, stream_chat

PROMPTS = [
    "Rédige un e-mail poli pour reporter une réunion client à la semaine prochaine.",
    "Explique simplement la différence entre un CDD et un CDI.",
    "Résume en cinq points les avantages du télétravail pour une PME.",
    "Quels sont les éléments obligatoires d'une facture en France ?",
    "Propose un plan pour une présentation de 10 minutes sur la cybersécurité au bureau.",
    "Traduis en anglais : « Nous vous remercions de votre confiance et restons à votre disposition. »",
    "Écris une fonction Python qui vérifie si un numéro SIRET est valide.",
    "Comment répondre à un client mécontent d'un retard de livraison ?",
    "Donne trois idées pour réduire la consommation d'énergie d'un entrepôt.",
    "Explique ce qu'est le RGPD à un nouvel employé, en un paragraphe.",
    "Rédige une offre d'emploi courte pour un poste de développeur back-end.",
    "Quelles questions poser lors d'un entretien annuel d'évaluation ?",
    "Transforme cette phrase en langage plus formel : « On a fini le projet en avance. »",
    "Liste les étapes pour créer une SAS en France.",
    "Explique le principe d'un tableau croisé dynamique dans un tableur.",
    "Écris un message Slack pour annoncer une panne du serveur et le délai de rétablissement.",
]


def load_prompts(path: str | None) -> list[str]:
    if not path:
        return PROMPTS
    rows = [json.loads(line)["prompt"] for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"aucune question dans {path}")
    return rows


async def run_level(
    client: httpx.AsyncClient, model: str, prompts: list[str], concurrency: int, n: int, max_tokens: int
) -> dict:
    queue: asyncio.Queue[str] = asyncio.Queue()
    for i in range(n):
        queue.put_nowait(prompts[i % len(prompts)])
    results: list[Result] = []

    async def user() -> None:
        while not queue.empty():
            prompt = queue.get_nowait()
            results.append(await stream_chat(client, model, [{"role": "user", "content": prompt}], max_tokens))

    t0 = time.perf_counter()
    await asyncio.gather(*(user() for _ in range(concurrency)))
    wall = time.perf_counter() - t0
    ok = [r for r in results if r.ok]
    ttft = [r.ttft for r in ok if r.ttft is not None]
    lat = [r.latency for r in ok]
    # vitesse vue par chaque utilisateur une fois la réponse commencée
    speed = [
        (r.output_tokens - 1) / (r.latency - r.ttft)
        for r in ok
        if r.ttft is not None and r.output_tokens > 1 and r.latency > r.ttft
    ]
    return {
        "concurrency": concurrency,
        "requests": len(results),
        "errors": len(results) - len(ok),
        "first_error": next((r.error for r in results if not r.ok), ""),
        "seconds": round(wall, 2),
        "requests_per_s": round(len(ok) / wall, 3),
        "output_tokens_per_s": round(sum(r.output_tokens for r in ok) / wall, 1),
        "ttft_p50": percentile(ttft, 50),
        "ttft_p95": percentile(ttft, 95),
        "latency_p50": percentile(lat, 50),
        "latency_p95": percentile(lat, 95),
        "user_tok_s_p50": percentile(speed, 50),
        "user_tok_s_p10": percentile(speed, 10),
    }


def table(levels: list[dict]) -> str:
    def s(x: float | None) -> str:
        return "—" if x is None else f"{x:.2f}"

    lines = [
        "| Utilisateurs simultanés | Requêtes/s | Tokens générés/s | 1er token médian (s) | 1er token p95 (s) "
        "| Réponse médiane (s) | Réponse p95 (s) | Tokens/s par utilisateur (médiane) | Erreurs |",
        "|" + "---|" * 9,
    ]
    for r in levels:
        lines.append(
            f"| {r['concurrency']} | {r['requests_per_s']:.2f} | {r['output_tokens_per_s']:.0f} | {s(r['ttft_p50'])} "
            f"| {s(r['ttft_p95'])} | {s(r['latency_p50'])} | {s(r['latency_p95'])} | {s(r.get('user_tok_s_p50'))} "
            f"| {r['errors']}/{r['requests']} |"
        )
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> list[dict]:
    prompts = load_prompts(args.prompts)
    limits = httpx.Limits(max_connections=max(args.concurrency) + 4)
    async with httpx.AsyncClient(
        base_url=args.url, headers=headers(args.api_key), timeout=args.timeout, limits=limits
    ) as client:
        warm = await stream_chat(client, args.model, [{"role": "user", "content": prompts[0]}], 16)
        if not warm.ok:
            raise SystemExit(f"le serveur ne répond pas correctement : {warm.error}")
        levels = []
        for c in args.concurrency:
            level = await run_level(client, args.model, prompts, c, max(args.requests, 2 * c), args.max_tokens)
            print(
                f"=> {c} utilisateur(s) : {level['output_tokens_per_s']} tokens/s, erreurs {level['errors']}",
                flush=True,
            )
            levels.append(level)
        return levels


def main() -> None:
    ap = argparse.ArgumentParser(description="Test de charge d'une API compatible OpenAI.")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--api-key")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 32])
    ap.add_argument("--requests", type=int, default=64, help="requêtes par niveau (au moins 2 par utilisateur)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--prompts")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--out", help="fichier JSON des résultats")
    args = ap.parse_args()
    if min(args.concurrency) < 1:
        raise SystemExit("--concurrency doit être >= 1")
    levels = asyncio.run(main_async(args))
    print(table(levels))
    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {"model": args.model, "max_tokens": args.max_tokens, "levels": levels}, indent=2, ensure_ascii=False
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
