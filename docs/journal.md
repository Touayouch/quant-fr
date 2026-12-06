# Journal

## Q0 — faisabilité sur Kaggle T4 (préparé le 2026-12-06)

**But :** savoir quels formats 4 bits vLLM 0.34.0 charge sur T4 (sm75), et si un 8B se quantifie sur Kaggle.

| Test | Modèle |
|---|---|
| Référence 16 bits | `Qwen/Qwen3-4B` (fp16) |
| AWQ public | `Qwen/Qwen3-4B-AWQ` |
| GPTQ public | `JunHowie/Qwen3-4B-GPTQ-Int4` |
| GPTQ et AWQ maison (symétrique), AWQ asymétrique | Qwen3-4B, 16 dialogues de calibration |
| GPTQ 8B maison | `Qwen/Qwen3-8B` |

**Choix :**
- `llmcompressor` 0.12.0 : c'est la version dont le format (`compressed-tensors` 0.17.1) est le plus proche de celui de vLLM 0.34.0 (0.17.0). Les deux outils ont chacun leur environnement.
- Les textes de calibration sont extraits des réponses régénérées d'EAGLE-FR : 2 048 dialogues par langue, tirage fixe (`scripts/prepare_calib.py`), envoyés dans un dataset Kaggle privé. Les réponses tronquées sont écartées.
- 16 dialogues seulement : on teste la chaîne. Les taux d'accord de Q0 pour les modèles maison ne sont pas des résultats.

**À vérifier plus tard :** Ministral-3-8B (modèle multimodal, recette à adapter), et le corpus C-EN standard.
