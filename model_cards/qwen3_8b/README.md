---
license: apache-2.0
base_model: Qwen/Qwen3-8B
base_model_relation: quantized
language: [fr, en]
pipeline_tag: text-generation
tags: [gptq, w4a16, 4-bit, vllm, french, llm-compressor]
---

# QUANT-FR Qwen3-8B (GPTQ W4A16)

Version 4 bits de [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), calibrée pour le français.
Poids en 4 bits (groupes de 128), activations en 16 bits. Servie par vLLM, elle tient sur un seul GPU de 16 Go.
Un GPU de 8 Go ne suffit pas avec un contexte de 8 192 tokens.

*English summary: 4-bit GPTQ (W4A16) version of Qwen3-8B, calibrated on French + English chat data. It keeps
French closer to the 16-bit model than the public 4-bit versions do (see the tables below).*

## Ce qui change par rapport aux versions 4 bits publiques

Les versions 4 bits publiques sont calibrées sur des textes anglais. Celle-ci est calibrée sur **512 dialogues
français et anglais** (questions de chat réelles, réponses régénérées par Qwen3-4B, sans message système). Les
dialogues sont plus proches de l'usage réel que des textes encyclopédiques : sur Qwen3-4B, ils donnent un meilleur
accord avec le 16 bits que Wikipédia.

| Mesure, en français (écart avec le 16 bits) | **QUANT-FR** | GPTQ public | AWQ public |
|---|---|---|---|
| Tokens différents du 16 bits (réponse imposée, MT-Bench) | **4,96 %** | 6,00 % | 5,48 % |
| Perte (nll) sur des articles de presse | **+0,034** | +0,038 | +0,048 |
| Belebele (compréhension) | **−0,2 pt** | −2,0 pt | +1,3 pt |
| Traduction EN → FR (chrF) | **−0,16** | −0,46 | −0,35 |

Face au GPTQ public, sur les mêmes questions : Belebele FR **+1,8 pt** [+0,3 ; +3,2] et accord **+1,0 pt** [+0,7 ; +1,4].
Les écarts sont appariés, avec un intervalle de confiance à 95 % par bootstrap. Le détail est dans
[`results/final/summary_qwen3_8b.md`](https://github.com/Touayouch/quant-fr/blob/main/results/final/summary_qwen3_8b.md).

## Utilisation

Avec le [serveur QUANT-FR](https://github.com/Touayouch/quant-fr) (Docker, API compatible OpenAI, voir le
[guide de déploiement](https://github.com/Touayouch/quant-fr/blob/main/docs/deploiement.md)), depuis le dossier `deploy/` :

```bash
hf download Hassan-touayouch/QUANT-FR --revision qwen3-8b --local-dir models/qwen3_8b_gptq_mix_n512
QUANT_FR_PROFILE=qwen3-8b QUANT_FR_API_KEY=... docker compose up -d
```

Ou directement avec vLLM (≥ 0.34) :

```bash
vllm serve Hassan-touayouch/QUANT-FR --revision qwen3-8b --dtype float16 --max-model-len 8192 \
  --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking": false}' \
  --enable-auto-tool-choice --tool-call-parser hermes
```

## Tests métier et capacité

Cas générés en français, notés automatiquement, comparés au modèle 16 bits (écart apparié, IC à 95 %) :

| Tâche | 16 bits | AWQ public | **QUANT-FR** |
|---|---|---|---|
| Extraction JSON exacte (60 cas) | 86,7 % | 66,7 % (−20,0 pt [−30,0 ; −10,0]) | **83,3 %** (−3,3 pt [−8,3 ; 0,0]) |
| Appel d'outil exact (40 cas) | 100 % | 97,5 % | **100 %** |
| Questions sur document (60 cas), information dans un long texte (72 cas) | 100 % | 100 % | 100 % |

Sur un T4, en chat : 64 utilisateurs simultanés servis (maximum testé, à la limite des 10 tokens/s par utilisateur),
606 tokens/s au total.

## Fabrication

| | |
|---|---|
| Méthode | GPTQ W4A16, symétrique, groupes de 128 (llm-compressor 0.12.0) |
| Calibration | 512 dialogues (256 FR, 256 EN), 512 tokens au plus, 232 000 tokens au total |
| Non quantifié | `lm_head` |
| Durée | 88 min sur un GPU T4 |
| Taille | 6,1 Go (contre 16,4 Go en 16 bits) |

## Limites

- Comme toute version 4 bits, le modèle s'écarte un peu du 16 bits (environ 5 % des tokens en réponse imposée).
- Sur T4, la lecture de longs documents est lente : environ 5 s avant le premier mot (p95) pour 2 000 tokens, avec un seul
  utilisateur.
- Mesuré sur T4 (fp16) avec vLLM 0.34.0. Les autres moteurs et GPU n'ont pas été testés.
- Mesures en français et en anglais seulement.
- Le mode « thinking » de Qwen3 fonctionne (vérifié sur une question), mais sa qualité n'a pas été évaluée : le serveur QUANT-FR le désactive par défaut.

## Licence

Apache 2.0, comme le modèle d'origine. Les données de calibration sont à licence commerciale.
