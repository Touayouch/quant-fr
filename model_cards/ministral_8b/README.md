---
license: apache-2.0
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
base_model_relation: quantized
language: [fr, en]
pipeline_tag: text-generation
tags: [gptq, w4a16, 4-bit, vllm, french, llm-compressor, mistral]
---

# QUANT-FR Ministral-3-8B (GPTQ W4A16, texte seul)

Version 4 bits de [Ministral-3-8B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16),
calibrée pour le français. Seule la partie texte est quantifiée (4 bits, groupes de 128) ; la partie image est gardée
telle quelle mais n'est pas utilisée par le serveur QUANT-FR. Elle tient sur un seul GPU de 16 Go.

*English summary: 4-bit GPTQ (W4A16) version of the text part of Ministral-3-8B, calibrated on French + English
chat data. With English-only calibration, French degrades more than English on this model; the mixed calibration
reduces both the loss and the gap.*

## Pourquoi une calibration française compte ici

C'est le seul modèle de l'étude où **le français souffre plus que l'anglais** quand la calibration est en anglais
seul : 1,1 pt d'accord en moins [0,2 ; 1,9]. Avec la calibration QUANT-FR (512 dialogues français et anglais) :

| Écart avec le 16 bits | **QUANT-FR** | Calibré en anglais (128 dialogues) |
|---|---|---|
| Tokens FR différents du 16 bits (réponse imposée, MT-Bench) | **6,8 %** | 7,7 % |
| Perte (nll) FR sur des articles de presse | **+0,026** | +0,038 |
| Belebele FR, MMLU FR, traduction EN → FR | pas d'écart mesurable | pas d'écart mesurable |

Il n'existe pas de version 4 bits publique de ce modèle à laquelle se comparer. Le détail est dans
[`results/final/summary_ministral_8b.md`](https://github.com/Touayouch/quant-fr/blob/main/results/final/summary_ministral_8b.md).

## Utilisation

Avec le [serveur QUANT-FR](https://github.com/Touayouch/quant-fr) (Docker, API compatible OpenAI, voir le
[guide de déploiement](https://github.com/Touayouch/quant-fr/blob/main/docs/deploiement.md)), depuis le dossier `deploy/` :

```bash
hf download Hassan-touayouch/QUANT-FR --revision ministral-3-8b --local-dir models/ministral_8b_gptq_mix_n512
QUANT_FR_PROFILE=ministral-8b QUANT_FR_API_KEY=... docker compose up -d
```

Ou directement avec vLLM (≥ 0.34) :

```bash
vllm serve Hassan-touayouch/QUANT-FR --revision ministral-3-8b --dtype float16 --max-model-len 8192 \
  --tokenizer-mode hf --limit-mm-per-prompt '{"image": 0}' \
  --enable-auto-tool-choice --tool-call-parser mistral
```

## Tests métier et capacité

Cas générés en français, notés automatiquement, comparés au modèle 16 bits (écart apparié, IC à 95 %) :

| Tâche | 16 bits | **QUANT-FR** |
|---|---|---|
| Extraction JSON exacte (60 cas) | 96,7 % | 95,0 % (−1,7 pt [−5,0 ; 0,0]) |
| Appel d'outil exact (40 cas) | 82,5 % | 77,5 % (−5,0 pt [−12,5 ; 0,0]) |
| Questions sur document (60 cas), information dans un long texte (72 cas) | 100 % | 100 % |

Sur les outils, les échecs des deux versions sont des refus de planifier une réunion à une date jugée trop lointaine.

Sur un T4, en chat : 16 utilisateurs simultanés servis, 299 tokens/s au total au maximum.

## Fabrication

| | |
|---|---|
| Méthode | GPTQ W4A16, symétrique, groupes de 128 (llm-compressor 0.12.0) |
| Calibration | 512 dialogues (256 FR, 256 EN), réponses de Qwen3-4B, sans le message système par défaut de Ministral |
| Non quantifié | `lm_head`, encodeur d'images, projecteur multimodal |
| Durée | 102 min sur un GPU T4 |
| Taille | 6,8 Go |

Le modèle de chat de Ministral ajoute un long message système par défaut (environ 2 400 caractères). Laissé dans les
textes de calibration, il remplit à lui seul les 512 tokens et la calibration ne voit plus aucun dialogue. Il est
donc retiré avant la calibration.

## Limites

- Une seule calibration mesurée (un tirage) : les écarts FR/EN sont à confirmer avec d'autres tirages.
- Les dialogues de calibration viennent de Qwen3-4B, pas de Ministral.
- La partie image n'a pas été testée après quantification.
- Sur T4, la lecture de longs documents est lente : environ 5 s avant le premier mot (p95) pour 2 000 tokens, avec un seul
  utilisateur.
- Mesuré sur T4 (fp16) avec vLLM 0.34.0. Les autres moteurs et GPU n'ont pas été testés.

## Licence

Apache 2.0, comme le modèle d'origine. Les données de calibration sont à licence commerciale.
