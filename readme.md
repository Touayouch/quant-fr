# QUANT-FR : des LLM en 4 bits calibrés pour le français

Trois modèles ouverts compressés en 4 bits avec des dialogues français et anglais, et un serveur prêt à installer chez vous, avec une API compatible OpenAI.

*English summary: 4-bit GPTQ versions of Qwen3-4B, Qwen3-8B and Ministral-3-8B, calibrated on French + English chat data, with a self-hosted vLLM server and all the measurements behind them.*

## Choisir un modèle

| Modèle | Taille (16 bits) | GPU | Utilisateurs en chat sur un T4 | Pour quoi |
|---|---|---|---|---|
| [Qwen3-8B](model_cards/qwen3_8b/README.md) | 6,1 Go (16,4) | 16 Go | 64 | Usage général, appels d'outils |
| [Qwen3-4B](model_cards/qwen3_4b/README.md) | 2,7 Go (8,0) | 8 Go | 64 | Petit GPU, tâches simples |
| [Ministral-3-8B](model_cards/ministral_8b/README.md) | 6,8 Go (17,8) | 16 Go | 16 | Modèle de Mistral AI, texte seulement |

Téléchargement sur Hugging Face : [QUANT-FR-Qwen3-8B](https://huggingface.co/Hassan-touayouch/QUANT-FR-Qwen3-8B), [QUANT-FR-Qwen3-4B](https://huggingface.co/Hassan-touayouch/QUANT-FR-Qwen3-4B), [QUANT-FR-Ministral-3-8B](https://huggingface.co/Hassan-touayouch/QUANT-FR-Ministral-3-8B).

« Utilisateurs » : nombre d'utilisateurs simultanés, pour des questions courtes, avec un premier mot en 2 s au plus (p95) et au moins 10 tokens/s pour 90 % d'entre eux. 64 est le plus haut niveau testé.

## Démarrer

```bash
cd deploy && cp .env.example .env   # choisir le modèle et une clé d'API
hf download Hassan-touayouch/QUANT-FR-Qwen3-8B --local-dir models/qwen3_8b_gptq_mix_n512
docker compose up -d --build
```

Le [guide de déploiement](docs/deploiement.md) décrit l'installation complète, la supervision (Prometheus, Grafana), la sécurité et les réglages. `scripts/check_api.py` vérifie une installation et `scripts/load_test.py` mesure la capacité de votre machine.

## Ce que nous avons mesuré

Chaque modèle est comparé à sa version 16 bits d'origine, sur les mêmes questions. L'accord compte les tokens choisis à l'identique quand on impose la réponse du 16 bits.

| Tokens différents du 16 bits, en français | QUANT-FR | GPTQ public | AWQ public |
|---|---|---|---|
| Qwen3-8B | **5,0 %** | 6,0 % | 5,5 % |
| Qwen3-4B | **5,5 %** | 7,1 % | 7,4 % |
| Ministral-3-8B | 6,8 % | — | — |

- **La langue de calibration compte, avec GPTQ.** Sur Qwen3-4B, calibrer en français et en anglais plutôt qu'en anglais seul divise par 2,3 la perte en français, sans coût mesurable en anglais. Avec AWQ, l'effet est presque nul.
- **Les versions 4 bits publiques de Qwen3 n'abîment pas plus le français que l'anglais.** C'était notre hypothèse de départ, et elle n'est pas confirmée. Seul Ministral, calibré en anglais seul, perd davantage en français.
- **512 dialogues suffisent.** Passer à 2 048 n'apporte rien de mesurable (un seul tirage).
- **Le décodage spéculatif se cumule avec le 4 bits.** Avec un drafter EAGLE-FR, Qwen3-4B QUANT-FR gagne encore environ 60 % de débit pour une question à la fois, et 12 % pour 32. Mesure hors ligne : le drafter n'est pas intégré au serveur.
- **Sur des cas d'entreprise :** Qwen3-8B QUANT-FR extrait 83 % des factures sans aucune erreur, contre 87 % en 16 bits et 67 % pour l'AWQ public. Les questions sur document sont réussies à 100 % par toutes les versions.

## Limites

- **Qwen3-4B est moins sûr pour les appels d'outils** que sa version 16 bits : 87,5 % contre 97,5 % (40 cas).
- **Un T4 est trop lent pour les longs documents :** 4 à 5 s (p95) avant le premier mot pour environ 2 000 tokens, même avec un seul utilisateur. En 16 bits, c'est pareil.
- **Tout a été mesuré sur GPU T4 avec vLLM 0.34.0.** Aucun GPU plus récent n'a été testé.
- **Les tests métier sont petits** (40 à 72 cas par tâche) et générés automatiquement. Essayez sur vos propres cas avant la mise en production.

## Dans ce dépôt

| | |
|---|---|
| [docs/deploiement.md](docs/deploiement.md) | Installer, vérifier, superviser et régler le serveur |
| [docs/journal.md](docs/journal.md) | Toutes les expériences, résultats et incidents |
| [docs/plan.md](docs/plan.md) | Le plan de recherche d'origine |
| `model_cards/` | Une fiche par modèle : mesures, fabrication, limites |
| `results/` | Les mesures brutes et les tableaux |
| `src/quant_fr/` | Le serveur, les données de calibration et d'évaluation, les tests métier |
| `scripts/` | Les commandes : quantifier, évaluer, vérifier un serveur, mesurer sa capacité |
| `kaggle/` | Les calculs tels que nous les avons lancés, une expérience par fichier |

## Développer

```bash
pip install -e ".[dev]"
pytest && ruff check . && ruff format --check .
```

La quantification demande aussi `pip install -e ".[quant]"`, dans un environnement séparé de vLLM : les deux n'utilisent pas la même version de torch.

## Licence

Code et modèles sous [Apache 2.0](LICENSE), comme les modèles d'origine. Les données de calibration sont à licence commerciale.
