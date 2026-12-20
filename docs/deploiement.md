# Déployer un serveur QUANT-FR

Ce guide installe un modèle QUANT-FR derrière une **API compatible OpenAI** : tout outil qui parle à l'API d'OpenAI (SDK Python ou JavaScript, LangChain, LlamaIndex, n8n…) peut l'utiliser en changeant seulement l'adresse et la clé.

## 1. Choisir le modèle

| Profil | Modèle d'origine | Taille sur disque | Pour qui |
|---|---|---|---|
| `qwen3-4b` | Qwen3-4B | 2,7 Go | Petit GPU, tâches simples, beaucoup d'utilisateurs ; moins sûr pour les appels d'outils |
| `qwen3-8b` | Qwen3-8B | 6,1 Go | Usage général, appels d'outils, meilleur compromis |
| `ministral-8b` | Ministral-3-8B-Instruct-2512 | 6,8 Go | Modèle français (Mistral AI), texte seulement |

Les trois sont quantifiés en 4 bits (GPTQ W4A16) avec la recette QUANT-FR : 512 dialogues français et anglais. Les mesures de qualité sont dans [journal.md](journal.md).

## 2. Matériel et logiciels

- **GPU NVIDIA** de génération Turing ou plus récente (T4, RTX 20xx et suivantes, L4, A10, A100, H100…), avec **8 Go de mémoire pour `qwen3-4b`** et **16 Go pour les modèles 8B**. Avec 8 Go, `qwen3-8b` ne démarre pas avec le contexte par défaut : vLLM estime qu'il faudrait descendre vers 6 000 tokens (`QUANT_FR_MAX_MODEL_LEN`), ce que nous n'avons pas testé.
- **Pilote NVIDIA** récent, **Docker** et le **NVIDIA Container Toolkit** (pour que Docker voie le GPU).
- 20 Go de disque libre : l'image vLLM, plus les modèles.

Vérification : `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi` doit afficher le GPU.

## 3. Installer

```bash
git clone https://github.com/Touayouch/quant-fr.git quant-fr && cd quant-fr/deploy
cp .env.example .env
# Dans .env : choisir QUANT_FR_PROFILE, mettre une longue clé dans QUANT_FR_API_KEY
# (par exemple : openssl rand -hex 32) et un mot de passe Grafana.
pip install -U huggingface_hub   # fournit la commande hf
hf download Hassan-touayouch/QUANT-FR --revision qwen3-8b --local-dir models/qwen3_8b_gptq_mix_n512
docker compose up -d --build
docker compose logs -f quant-fr   # attendre « Application startup complete » (1 à 5 minutes)
```

Pour les autres modèles : la branche `qwen3-4b` dans `models/qwen3_4b_gptq_mix_n512`, et la branche `ministral-3-8b` dans `models/ministral_8b_gptq_mix_n512`.

Le dossier du modèle doit contenir `config.json` et les fichiers `.safetensors`. Si son nom diffère, indiquez son chemin dans le conteneur avec `QUANT_FR_MODEL_PATH`.

## 4. Vérifier

```bash
pip install -e ".[client]"   # depuis la racine du dépôt
python scripts/check_api.py --url http://localhost:8000 --api-key "$QUANT_FR_API_KEY"
```

Le script contrôle la santé du serveur, la liste des modèles, une réponse en français, la sortie JSON, un appel d'outil, le raisonnement de Qwen3, le streaming, le refus d'une requête sans clé, et les métriques. Chaque ligne doit afficher `OK`.

## 5. Utiliser

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="<votre clé>")
r = client.chat.completions.create(
    model="quant-fr-qwen3-8b",
    messages=[{"role": "user", "content": "Résume ce contrat en trois points : ..."}],
)
print(r.choices[0].message.content)
```

- **Nom du modèle :** `quant-fr-<profil>`, par exemple `quant-fr-qwen3-8b`.
- **Sortie JSON :** `response_format={"type": "json_object"}`, ou un schéma JSON précis avec `{"type": "json_schema", ...}`.
- **Appels d'outils :** champ `tools` de l'API, comme chez OpenAI, pour les trois modèles.
- **Raisonnement de Qwen3 :** il est désactivé par défaut (réponses plus rapides). Pour l'activer sur tout le serveur, mettez `QUANT_FR_THINKING=1`. Pour une seule requête, passez `extra_body={"chat_template_kwargs": {"enable_thinking": True}}`.

## 6. Superviser

- **Grafana :** http://localhost:3000 (utilisateur `admin`, mot de passe de `.env`), tableau « QUANT-FR — serveur ». Il affiche les requêtes en cours et en attente, les tokens par seconde, le temps avant le premier token, la durée des réponses et l'occupation du cache.
- **Prometheus :** http://localhost:9090. Les métriques brutes de vLLM sont sur http://localhost:8000/metrics.
- **Signal d'alerte principal :** des requêtes **en attente** pendant plusieurs minutes. Le GPU est alors saturé : réduisez `QUANT_FR_MAX_MODEL_LEN`, passez à un modèle plus petit, ou ajoutez un GPU.

## 7. Mesurer la capacité de votre machine

```bash
python scripts/load_test.py --url http://localhost:8000 --api-key "$QUANT_FR_API_KEY" \
    --model quant-fr-qwen3-8b --concurrency 1 4 16 32 --requests 64 --out charge.json
```

Le tableau final donne, pour chaque nombre d'utilisateurs simultanés, les tokens générés par seconde et les temps de réponse (médiane et 95e percentile). Pour tester avec vos propres questions, passez un fichier JSONL avec un champ `prompt` par ligne (`--prompts`).

**Repères mesurés sur un T4 (16 Go)**, pour des questions courtes. « Servis » : premier mot en 2 s au plus (p95) et au moins 10 tokens/s pour 90 % des utilisateurs.

| Profil | Utilisateurs simultanés servis | Tokens/s au total, 64 utilisateurs |
|---|---|---|
| `qwen3-4b` | 64 (maximum testé) | 819 |
| `qwen3-8b` | 64 (maximum testé, à la limite) | 606 |
| `ministral-8b` | 16 | 299 |

**Le T4 ne convient pas aux longs documents.** Avec environ 2 000 tokens à lire par question, le premier mot arrive en 4 à 5 s (p95) pour un seul utilisateur, et en 23 à 31 s pour 8. Pour interroger des documents, prévoyez un GPU plus récent et mesurez-le avec `--prompts` : nous ne l'avons pas encore testé.

## 8. Réglages

| Variable | Défaut | Rôle |
|---|---|---|
| `QUANT_FR_PROFILE` | — | `qwen3-4b`, `qwen3-8b` ou `ministral-8b` |
| `QUANT_FR_API_KEY` | — | Clé exigée des clients (obligatoire) |
| `QUANT_FR_MAX_MODEL_LEN` | 8192 | Longueur maximum, question et réponse comprises, en tokens. Plus bas, plus d'utilisateurs simultanés |
| `QUANT_FR_GPU_MEMORY` | 0.90 | Part de la mémoire GPU réservée par vLLM |
| `QUANT_FR_TP` | 1 | Nombre de GPU utilisés pour un même modèle |
| `QUANT_FR_THINKING` | 0 | Raisonnement de Qwen3 avant la réponse |
| `QUANT_FR_EXTRA_ARGS` | — | Options vLLM supplémentaires, telles quelles |

Pour lancer sans Docker (vLLM déjà installé) : `pip install -e .` puis `QUANT_FR_PROFILE=qwen3-8b QUANT_FR_API_KEY=... python -m quant_fr.serve`. `--dry-run` affiche la commande sans la lancer.

## 9. Sécurité

- **La clé d'API est obligatoire.** Elle est transmise à vLLM par variable d'environnement, jamais dans la ligne de commande.
- **Grafana et Prometheus n'écoutent que sur la machine elle-même** (127.0.0.1). L'API écoute sur le port 8000 : en production, placez-la derrière un proxy HTTPS (Caddy, Nginx, Traefik) et limitez son accès au réseau interne.
- **Les questions et réponses restent sur votre machine.** Aucune donnée n'est envoyée à un service extérieur. vLLM ne journalise pas le contenu des requêtes par défaut (option `--enable-log-requests` désactivée) : ne l'ajoutez pas dans `QUANT_FR_EXTRA_ARGS` si les données sont sensibles.

## 10. Limites connues

- **Une perte de qualité existe, même si elle est faible :** environ 5 à 7 % des tokens diffèrent de ceux du modèle d'origine, et les mesures sont dans le journal. Testez sur vos propres cas avant la mise en production.
- **Ministral est servi en texte seulement :** la partie image n'est pas activée.
- **Sur les GPU Turing (T4),** les calculs se font en float16 et la lecture de longs documents est lente (voir §7). Les GPU plus récents utilisent les mêmes réglages, mais nous n'y avons pas mesuré la vitesse.
