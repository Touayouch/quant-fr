---
license: apache-2.0
base_model: Qwen/Qwen3-4B
base_model_relation: quantized
language: [fr, en]
pipeline_tag: text-generation
tags: [gptq, w4a16, 4-bit, vllm, french, llm-compressor]
---

# QUANT-FR Qwen3-4B (GPTQ W4A16)

Version 4 bits de [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), calibrée pour le français.
Poids en 4 bits (groupes de 128), activations en 16 bits. Elle tient dans la mémoire d'un GPU de 8 Go
(vérifié sur un T4 limité à 7,2 Go, contexte de 8 192 tokens).

*English summary: 4-bit GPTQ (W4A16) version of Qwen3-4B, calibrated on French + English chat data. It changes
fewer tokens than the public 4-bit versions, in French and in English (see the table below).*

## Ce qui change par rapport aux versions 4 bits publiques

Les versions 4 bits publiques sont calibrées sur des textes anglais. Celle-ci est calibrée sur **512 dialogues
français et anglais** (questions de chat réelles, réponses régénérées par Qwen3-4B, sans message système).

| Mesure, en français (écart avec le 16 bits) | **QUANT-FR** | GPTQ public | AWQ public |
|---|---|---|---|
| Tokens différents du 16 bits (réponse imposée, MT-Bench) | **5,5 %** | 7,1 % | 7,4 % |
| Perte (nll) sur des articles de presse | +0,035 | | |
| Belebele (compréhension) | −0,7 pt (non significatif) | | |

Face au GPTQ public, sur les mêmes questions : accord FR **+1,6 pt** [+1,2 ; +2,0], nll FR −0,005 [−0,010 ; −0,001].
Face à l'AWQ public : accord FR **+1,9 pt** [+1,5 ; +2,4], nll FR −0,074 [−0,080 ; −0,068].
Les écarts sont appariés, avec un intervalle de confiance à 95 % par bootstrap. Le détail est dans
[`results/final/summary_qwen3_4b.md`](https://github.com/Touayouch/quant-fr/blob/main/results/final/summary_qwen3_4b.md).

Sur ce modèle, l'étude a aussi comparé la calibration en anglais seul et en français + anglais (3 tirages) : le
mélange baisse la perte en français (nll −0,046, accord +1,25 pt) sans rien coûter en anglais ([`results/qe2/`](https://github.com/Touayouch/quant-fr/tree/main/results/qe2/)).

## Utilisation

Avec le [serveur QUANT-FR](https://github.com/Touayouch/quant-fr) (Docker, API compatible OpenAI, voir le
[guide de déploiement](https://github.com/Touayouch/quant-fr/blob/main/docs/deploiement.md)), depuis le dossier `deploy/` :

```bash
hf download Hassan-touayouch/QUANT-FR --revision qwen3-4b --local-dir models/qwen3_4b_gptq_mix_n512
QUANT_FR_PROFILE=qwen3-4b QUANT_FR_API_KEY=... docker compose up -d
```

Ou directement avec vLLM (≥ 0.34) :

```bash
vllm serve Hassan-touayouch/QUANT-FR --revision qwen3-4b --dtype float16 --max-model-len 8192 \
  --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking": false}' \
  --enable-auto-tool-choice --tool-call-parser hermes
```

## Tests métier et capacité

Cas générés en français, notés automatiquement, comparés au modèle 16 bits (écart apparié, IC à 95 %) :

| Tâche | 16 bits | AWQ public | **QUANT-FR** |
|---|---|---|---|
| Extraction JSON exacte (60 cas) | 68,3 % | 70,0 % | 65,0 % (−3,3 pt [−8,3 ; 0,0]) |
| Appel d'outil exact (40 cas) | 97,5 % | 92,5 % | 87,5 % (**−10,0 pt** [−20,0 ; −2,5]) |
| Questions sur document (60 cas), information dans un long texte (72 cas) | 100 % | 100 % | 100 % |

Sur un T4, en chat : 64 utilisateurs simultanés servis (maximum testé), 819 tokens/s au total contre 608 en 16 bits ;
avec un seul utilisateur, 66 tokens/s.

Avec le drafter EAGLE-FR (décodage spéculatif, mesure hors ligne), le débit en français monte encore d'environ 60 % pour
une seule question à la fois, et de 12 % pour 32 ([`results/qe5/`](https://github.com/Touayouch/quant-fr/tree/main/results/qe5/)). Ce drafter n'est pas fourni avec le modèle.

## Fabrication

| | |
|---|---|
| Méthode | GPTQ W4A16, symétrique, groupes de 128 (llm-compressor 0.12.0) |
| Calibration | 512 dialogues (256 FR, 256 EN), 512 tokens au plus, 232 000 tokens au total |
| Non quantifié | `lm_head` |
| Durée | 54 min sur un GPU T4 |
| Taille | 2,7 Go (contre 8,0 Go en 16 bits) |

## Limites

- Comme toute version 4 bits, le modèle s'écarte un peu du 16 bits (environ 5,5 % des tokens en réponse imposée).
- Sur T4, la lecture de longs documents est lente : environ 4 s avant le premier mot (p95) pour 2 000 tokens, avec un seul
  utilisateur.
- **Appels d'outils moins sûrs qu'en 16 bits** (voir plus haut) : pour cet usage, préférez QUANT-FR Qwen3-8B.
- Mesuré sur T4 (fp16) avec vLLM 0.34.0. Les autres moteurs et GPU n'ont pas été testés.
- Mesures en français et en anglais seulement.
- Le mode « thinking » de Qwen3 fonctionne (vérifié sur une question), mais sa qualité n'a pas été évaluée : le serveur QUANT-FR le désactive par défaut.

## Licence

Apache 2.0, comme le modèle d'origine. Les données de calibration sont à licence commerciale.
