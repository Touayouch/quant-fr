# QUANT-FR — Des LLM quantifiés qui ne perdent pas le français

Projet open source qui suit EAGLE-FR. Statut : **phase recherche terminée (Q0 à Q-E4, trois modèles finaux) ; produit et Q-E5 à venir**. Suivi dans [docs/journal.md](docs/journal.md).

## Utiliser les modèles

Un serveur prêt à installer (Docker, API compatible OpenAI, supervision Prometheus et Grafana) est décrit dans [docs/deploiement.md](docs/deploiement.md). Pour vérifier une installation, utilisez `scripts/check_api.py`, et pour mesurer la capacité d'une machine, `scripts/load_test.py`.

## 1. Le problème

Quantifier un LLM en 4 bits (AWQ, GPTQ) divise par 3 à 4 la mémoire nécessaire et le coût de service. C'est ce que font la plupart des entreprises qui hébergent leur propre modèle.

Mais la **calibration** de la quantification se fait presque toujours sur des textes anglais (C4, WikiText, Pile). La perte de qualité est donc plus forte dans les autres langues :

- en INT3, sur Qwen2.5-3B, la perplexité est multipliée par 4,4 en arabe et par 3,0 en japonais, contre 1,35 en anglais ;
- une calibration multilingue ou dans la langue cible réduit cette perte ([Calibrating Beyond English, EACL 2026](https://aclanthology.org/2026.eacl-long.223/)).

**Ce qui manque pour le français :**

1. une mesure systématique de ce que les versions 4 bits **publiques** de modèles populaires perdent en français, sur des tâches réelles et pas seulement en perplexité ;
2. des modèles 4 bits **calibrés pour le français**, publiés et prêts pour vLLM ;
3. la combinaison avec le décodage spéculatif. Un drafter EAGLE-FR fonctionne-t-il encore avec une cible quantifiée ? Quel gain de coût total obtient-on ?

## 2. Questions de recherche

| # | Question |
|---|---|
| Q1 | Combien les versions 4 bits publiques (AWQ, GPTQ, calibrées en anglais) perdent-elles en français, par rapport à l'anglais ? |
| Q2 | Une calibration française, ou FR+EN, réduit-elle cette perte ? De combien, et à quel coût en anglais ? |
| Q3 | Combien de textes de calibration faut-il, et de quel type : dialogues régénérés par le modèle ou textes du web ? |
| Q4 | La méthode compte-t-elle (AWQ, GPTQ, et éventuellement INT8 / FP8 en comparaison) ? |
| Q5 | Un drafter EAGLE-FR garde-t-il son τ avec une cible 4 bits ? Quel est le gain total en tokens/s et en coût ? |

## 3. Modèles

| Rôle | Modèle | Pourquoi |
|---|---|---|
| Terrain des ablations | `Qwen/Qwen3-4B` | Le même qu'EAGLE-FR : on réutilise les drafters et les données |
| Cible entreprise | `mistralai/Ministral-3-8B-Instruct-2512` | Modèle français, cible entreprise d'EAGLE-FR |
| Cible entreprise | `Qwen/Qwen3-8B` | Très utilisé en production |

**À vérifier en phase 0 :** les noyaux AWQ et GPTQ de vLLM sur T4 (sm75), car les noyaux Marlin demandent sm80 ou plus. Il faut aussi vérifier la quantification d'un 8B sur 2 × T4.

## 4. Données

**Calibration** (on réutilise les données d'EAGLE-FR, déjà à licence commerciale) :

- C-EN : textes anglais standard (référence, comme les versions publiques) ;
- C-FR : réponses françaises régénérées par la cible ;
- C-MIX : FR + EN ;
- taille : 128, 512 et 2 048 exemples.

**Évaluation** (jamais utilisée pour la calibration) :

- perplexité FR et EN sur un texte tenu à l'écart ;
- **MT-Bench FR et EN** : écart avec le modèle 16 bits, évalué par un juge LLM ou par la similarité avec la réponse 16 bits ;
- **COLE** (benchmark français de compréhension, 23 tâches), ou un sous-ensemble ;
- traduction EN → FR (WMT14) et résumé (OrangeSum), comme dans E5 d'EAGLE-FR ;
- **taux de réponses identiques** au modèle 16 bits en greedy. C'est une mesure simple, sans juge.

## 5. Expériences

| # | Expérience | Question | GPU |
|---|---|---|---|
| Q0 | Faisabilité : AWQ et GPTQ sur T4 avec vLLM, quantification d'un 8B | — | ~3 h |
| Q-E1 | Mesure des versions 4 bits publiques (Qwen3-4B/8B, Ministral), FR et EN | Q1 | ~8 h |
| Q-E2 | Calibration C-EN, C-FR et C-MIX, × AWQ / GPTQ, sur Qwen3-4B | Q2, Q4 | ~10 h |
| Q-E3 | Taille et type des données de calibration | Q3 | ~6 h |
| Q-E4 | Meilleure recette sur Ministral-3-8B et Qwen3-8B | Q2 | ~10 h |
| Q-E5 | Cible 4 bits + drafter EAGLE-FR : τ, tokens/s et coût en batch 1 à 64 | Q5 | ~5 h |
| | **Total** | | **~42 h** |

## 6. Livrables

- Des modèles 4 bits calibrés pour le français sur Hugging Face, avec une commande vLLM prête à copier.
- Un tableau « coût / qualité en français » : 16 bits, 4 bits public, 4 bits QUANT-FR, chacun avec ou sans drafter EAGLE-FR.
- Le code de calibration et d'évaluation, réutilisable pour une autre langue.
- Un article court (TALN ou un atelier ACL), ou une section commune avec EAGLE-FR.

## 7. Risques

| Risque | Parade |
|---|---|
| L'écart FR/EN est faible en 4 bits (le français est proche de l'anglais) | Résultat utile quand même. On pousse alors l'étude en 3 bits et sur les tâches longues (résumé), où l'écart grandit. |
| Le support AWQ / GPTQ de vLLM sur T4 est limité | Vérifié en Q0. Sinon, on passe par les noyaux de base ou par llama.cpp (GGUF). |
| Juger la qualité sans GPT-4 | Taux de réponses identiques + COLE + tâches avec référence (traduction, résumé) |
| Licences | Modèles Apache 2.0, données de calibration déjà vérifiées dans EAGLE-FR |

## 8. Travaux à citer

- Calibrating Beyond English (EACL 2026)
- Language-Conditional Dequantization (arXiv 2608.11786)
- étude bavarois / allemand / anglais (arXiv 2610.18343)
- projet muayara (calibration GPTQ en arabe)
- AWQ et GPTQ (articles d'origine)
- COLE
