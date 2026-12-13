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

## Q0 — résultats (2026-12-07, `quant-fr-q0`, 48 min de session, 0,8 h de quota)

| Test | Résultat | Débit FR / EN (batch 80, 1 T4) |
|---|---|---|
| Qwen3-4B fp16 | OK | 525 / 566 tok/s |
| AWQ public | **OK** | 581 / 672 tok/s |
| GPTQ public | **OK** | 584 / 686 tok/s |
| GPTQ maison (format compressed-tensors, symétrique) | **OK**, 12 min, 2,65 Go | 577 / 665 tok/s |
| AWQ maison, symétrique et asymétrique | **Échec** pendant la quantification | — |
| GPTQ maison, Qwen3-8B | **OK** sur un seul T4, 16 min, 6,07 Go, pic GPU de 3,3 Go | 445 / 495 tok/s |

- **Échec d'AWQ :** la recherche d'échelles ne trouve que des erreurs infinies à partir de la couche 30 (symétrique) ou 31 (asymétrique). Cause probable : débordement fp16. La quantification passe en bf16, à confirmer pendant Q-E1.
- **Vitesse :** en batch 80 sur T4, le 4 bits ne va que 10 à 21 % plus vite que le fp16. Le gain principal est la mémoire : un 8B tient sur un seul T4.
- **Le taux de réponses identiques ne suffit pas :** il est de 3 à 8 % pour tous les modèles 4 bits (256 tokens), car une seule différence fait diverger toute la suite. Il est remplacé par l'accord token par token, avec la réponse 16 bits imposée.

## Q-E1 — versions 4 bits publiques (préparé le 2026-12-07, `quant-fr-qe1`)

Qwen3-4B et Qwen3-8B : fp16, AWQ officiel, GPTQ (JunHowie), révisions figées. Les items sont les mêmes en FR et en EN, les écarts sont appariés, avec des IC à 95 %.

| Mesure | Données |
|---|---|
| Perte par token (nll) | WMT14 newstest, 300 blocs de 10 phrases |
| Accord avec le 16 bits | MT-Bench, 80 réponses par langue |
| Compréhension | Belebele, 900 questions |
| Connaissances | Global-MMLU-Lite, 400 questions |
| Traduction EN → FR (chrF) | WMT14, 300 extraits |

- Aucune version AWQ ou GPTQ publique de Ministral-3-8B n'est apparue dans la recherche Hugging Face : il n'est pas dans Q-E1.
- COLE et le résumé viendront avec les modèles finaux.

**Résultats (66 min, aucune erreur ; tableau complet dans `results/qe1/summary.md`)**

- **Pas de perte plus forte en français.** Sur 16 écarts FR − EN, aucun ne montre une perte significativement plus forte en français. Quatre vont significativement dans l'autre sens : accord GPTQ (4B et 8B) et nll en 8B (AWQ et GPTQ). Pour la nll, l'écart disparaît en proportion de la perte de départ (environ +2 % dans les deux langues).
- **Perte réelle du 4 bits en français :** 5 à 7 % des tokens changent, la traduction perd 0,35 à 0,50 point de chrF, la nll augmente de 0,04 à 0,11.
- **Belebele FR :** −1,6 point (4B) et −2,0 points (8B) avec GPTQ, rien de mesurable avec AWQ.
- **Global-MMLU-Lite FR :** aucun écart mesurable, mais l'IC est large (environ ± 3 points).
- **Limite :** ces résultats valent pour Qwen3 en 4 bits et pour ces tâches. Pas de correction pour tests multiples.
- **AWQ maison en bf16 : réussi** en symétrique et en asymétrique (13 min avec 16 dialogues). La cause fp16 est donc très probable. La recherche d'échelles coûte environ 20 s par couche et devrait croître avec le nombre de dialogues : 128 dialogues demanderaient 1 h 30 environ.

**Conséquence :** l'hypothèse « le 4 bits public abîme plus le français que l'anglais » n'est pas confirmée. Q-E2 dit si une calibration française réduit quand même la perte absolue. Sinon, parade prévue : 3 bits et tâches longues.

## Q-E2 — langue de calibration, partie GPTQ (préparé le 2026-12-07, `quant-fr-qe2-gptq`)

- Qwen3-4B, GPTQ W4A16, bf16, 128 dialogues de 512 tokens au plus : EN, FR ou moitié-moitié.
- Trois tirages par langue, pour ne pas confondre l'effet de la langue avec le hasard du tirage.
- Mêmes mesures que Q-E1. La comparaison principale est FR et mixte contre EN, item par item. Les IC portent sur les items ; la dispersion entre tirages se lit dans le tableau par tirage.
- La partie AWQ attend l'essai en bf16 de Q-E1 (fonctionnement et durée).

**Résultats GPTQ (2 h 47, 9 modèles sur 9 ; tableau complet dans `results/qe2/summary_gptq.md`)**

Écart avec le 16 bits, moyenne de 3 tirages :

| Calibration | nll FR | nll EN | accord FR | accord EN | chrF |
|---|---|---|---|---|---|
| EN | +0,082 | +0,042 | −7,5 pts | −6,8 pts | −0,68 |
| FR | +0,037 | +0,068 | −6,1 pts | −7,3 pts | −0,41 |
| **FR + EN** | **+0,037** | **+0,040** | **−6,3 pts** | **−6,6 pts** | **−0,45** |

- **La langue de calibration compte.** Par rapport à l'anglais seul, le mélange divise par 2,3 la hausse de nll en français et réduit de 17 % les tokens changés (IC à 95 % sans zéro), sans coût mesurable en anglais. Le sens est le même pour les trois tirages.
- **Le français seul** aide autant le français, mais coûte en anglais. Recette retenue : **FR + EN**.
- **Tâches :** les écarts entre calibrations sur Belebele, Global-MMLU-Lite et chrF restent dans le bruit, ou tout juste en dehors (MMLU FR, calibration FR : +2,5 pts [+0,2 ; +4,7]).
- **Contre la version GPTQ publique (en français) :** accord +0,8 pt, Belebele +1,8 pt [+0,4 ; +3,2], nll, MMLU et chrF équivalents. La recette de cette version n'est pas connue en détail : l'écart ne vient pas forcément de la langue. Les réponses EN de référence diffèrent un peu entre Q-E1 et Q-E2 (66 identiques sur 80) : l'accord EN n'est pas comparé.
- Références 16 bits figées dans `results/qe2/ref.json` pour toute la suite.

## Q-E2 AWQ et Q-E3 (lancés le 2026-12-08, `quant-fr-qe2-awq` et `quant-fr-qe3`)

- **AWQ :** W4A16 asymétrique, EN, FR et mixte, 128 dialogues, 2 tirages.
- **Q-E3 :** GPTQ FR + EN avec 32 et 512 dialogues (3 tirages) et 2 048 (1 tirage) ; 128 débuts d'articles Wikipédia (3 tirages). Le point à 128 dialogues vient de Q-E2.

**Résultats AWQ (4 h 56, 6 modèles sur 6 ; tableau complet dans `results/qe2/summary_awq.md`)**

- **AWQ dépend peu de la langue de calibration.** Par rapport à l'anglais seul, le mélange ne change la nll FR que de −0,004 et l'accord FR que de +0,3 pt (contre −0,046 et +1,3 pt avec GPTQ).
- **GPTQ FR + EN reste devant AWQ FR + EN** sur l'accord (6,3 % de tokens FR changés contre 7,3 %) et sur Belebele FR (pas de perte mesurable contre −2,7 pts). La nll FR est équivalente, la nll EN est meilleure avec AWQ (+0,026 contre +0,040).
- **Limites :** AWQ est asymétrique et GPTQ symétrique ; 2 tirages contre 3.
- **Durée :** environ 88 min par modèle, contre 22 min avec GPTQ.
- **Choix pour la suite : GPTQ, calibration FR + EN.**

## Q-E4 — Qwen3-8B (lancé le 2026-12-08, `quant-fr-qe4-qwen8b`)

- GPTQ, 128 dialogues, EN ou FR + EN, 2 tirages : l'effet mesuré sur le 4B existe-t-il aussi en 8B ?
- Les modèles finaux seront refaits avec la taille retenue dans Q-E3.

**Résultats Qwen3-8B (2 h 41, 4 modèles sur 4 ; `results/qe4/summary_qwen8b.md`)**

- **L'effet se retrouve en 8B.** Par rapport à l'anglais seul, FR + EN baisse la nll FR de 0,027 et réduit les tokens FR changés de 0,9 pt (IC sans zéro), sans coût en anglais (nll EN −0,008).
- **Contre la version GPTQ publique :** accord +0,6 pt en FR et +1,1 pt en EN, Belebele EN +3,1 pts, Belebele FR +1,4 pt [−0,1 ; +2,9]. nll FR, MMLU et chrF équivalents.
- Durée : 35 min par modèle (128 dialogues), pic GPU 3,3 Go, 6,07 Go sur disque.

## Q-E3 — taille et type des textes de calibration (2026-12-09, `quant-fr-qe3`)

**Résultats (4 h 29, 10 modèles sur 10 ; `results/qe3/summary.md`)** — GPTQ FR + EN sur Qwen3-4B, écart avec 128 dialogues (Q-E2) :

| Calibration | Tirages | Durée | nll FR | accord FR | accord EN |
|---|---|---|---|---|---|
| 32 dialogues | 3 | 13 min | +0,024 | −0,9 pt | −1,2 pt |
| **512 dialogues** | 3 | 51 min | −0,003 | **+0,5 pt** | +0,4 pt |
| 2 048 dialogues | 1 | 169 min | +0,000 | +0,6 pt | +0,4 pt |
| 128 articles Wikipédia | 3 | 21 min | −0,005 | **−1,2 pt** | **−2,0 pts** |

- **Taille :** 32 dialogues ne suffisent pas. Au-delà de 128, le gain est faible, et nul entre 512 et 2 048 (un seul tirage à 2 048).
- **Type :** Wikipédia donne une nll un peu meilleure sur la presse, mais garde moins bien les réponses du modèle (accord). Pour un modèle de chat, les dialogues régénérés par le modèle sont meilleurs.
- **Recette retenue : GPTQ W4A16, 512 dialogues FR + EN.**

## Modèles finaux Qwen3 et Q-E4 Ministral (lancés le 2026-12-09, `quant-fr-final-qwen`, `quant-fr-qe4-ministral`)

- Qwen3-4B et Qwen3-8B avec la recette retenue, modèles gardés dans la sortie Kaggle (privée).
- Ministral-3-8B (version BF16, multimodale) : seule la partie texte est quantifiée. Essai de la chaîne (16 bits sur 2 GPU), puis EN contre FR + EN avec 128 dialogues. Les dialogues de calibration viennent de Qwen3-4B, pas de Ministral.

**Modèles finaux Qwen3 (2 h 43 ; `results/final/`)** — GPTQ W4A16, 512 dialogues FR + EN, gardés dans la sortie privée du kernel :

| Qwen3-8B, écart avec le 16 bits | nll FR | nll EN | tokens FR changés | tokens EN changés | Belebele FR | chrF |
|---|---|---|---|---|---|---|
| GPTQ public | +0,038 | +0,050 | 6,0 % | 6,9 % | −2,0 pts | −0,46 |
| AWQ public | +0,048 | +0,062 | 5,5 % | 5,8 % | +1,3 pt | −0,35 |
| **QUANT-FR** | **+0,034** | **+0,044** | **5,0 %** | **5,3 %** | −0,2 pt | **−0,16** |

- Contre GPTQ public : accord +1,0 pt FR et +1,6 pt EN, nll FR −0,004 (IC sans zéro). Contre AWQ public : accord +0,5 pt FR et EN, nll FR −0,014.
- Qwen3-4B : nll FR +0,035, 5,5 % de tokens FR changés (7,1 % pour GPTQ public, 7,4 % pour AWQ public, Q-E1).
- Durées : 88 min (8B) et 54 min (4B). Tailles : 6,07 Go et 2,65 Go.

**Ministral v1 : calibration ratée.** Le modèle de chat de Ministral ajoute un message système par défaut d'environ 2 400 caractères. Tronqués à 512 tokens, les 128 textes de calibration ne contenaient que ce message : les modèles EN et FR + EN sont identiques (mêmes scores à la 4e décimale). Ils perdent plus que les Qwen3 (10,5 % de tokens FR changés). Le 16 bits de la v1 reste valable (Belebele FR 0,903, MMLU FR 0,683, chrF 63,4) : il sert de référence.

**Correction :** le début commun à tous les textes de calibration est retiré s'il dépasse 64 tokens (`drop_shared_prefix`). Rien ne change pour Qwen3. Relance : `quant-fr-qe4-ministral` v2.

**Ministral v2 (1 h 39 ; `results/qe4/summary_ministral.md`)** — 1 tirage par calibration, 128 dialogues :

- La correction marche : les deux calibrations donnent des modèles différents, et la perte baisse nettement (6,9 % de tokens FR changés contre 10,5 % en v1).
- **FR + EN contre EN :** nll FR −0,006, accord FR +0,8 pt. Même sens que pour Qwen3.
- **Calibré en anglais, Ministral perd plus en français qu'en anglais** (accord : −1,1 pt de plus, IC sans zéro). C'est le premier modèle de l'étude où le français souffre plus. Le mélange réduit cet écart à −0,5 pt [−1,1 ; +0,1].
- Belebele, MMLU et chrF : pas d'écart mesurable avec le 16 bits.
- Limite : un seul tirage par calibration.

## Modèle final Ministral (lancé le 2026-12-09, `quant-fr-final-ministral`)

GPTQ W4A16, 512 dialogues FR + EN, modèle gardé dans la sortie privée du kernel.

**Résultats (2 h 09 ; `results/final/summary_ministral_8b.md`)** — 102 min de quantification, 6,83 Go :

- nll FR +0,026 (contre +0,038 pour EN-128), 6,8 % de tokens FR changés (7,7 %), Belebele, MMLU et chrF sans écart mesurable avec le 16 bits.
- La perte reste un peu plus forte en français qu'en anglais pour l'accord (−0,7 pt [−1,3 ; −0,1]).
- Pas de version 4 bits publique de Ministral à comparer.

## Bilan de la phase recherche (2026-12-10)

Recette QUANT-FR : GPTQ W4A16, 512 dialogues régénérés FR + EN, message système par défaut retiré. Trois modèles finaux (Qwen3-4B, Qwen3-8B, Ministral-3-8B), gardés en privé dans les sorties Kaggle. Reste : produit, tests métier, Q-E5 (EAGLE-FR), test de charge.

## Produit v0.2 (2026-12-10)

- `quant_fr.serve` : lance vLLM avec les réglages de chaque modèle (fp16, raisonnement de Qwen3 coupé par défaut, Ministral en texte seul, clé d'API par variable d'environnement).
- `Dockerfile` et `deploy/` : image basée sur `vllm/vllm-openai:v0.34.0`, docker compose avec Prometheus et Grafana (tableau de bord fourni). L'image est construite et vérifiée par GitHub Actions (`.github/workflows/docker.yml`) : commande du serveur pour les trois modèles, refus sans clé d'API, options reconnues par vLLM 0.34. Elle n'est pas publiée.
- `scripts/check_api.py` (vérification d'une installation) et `scripts/load_test.py` (capacité d'une machine). Tests sans GPU avec un faux serveur, plus une intégration continue GitHub.
- Vérification réelle sur Kaggle, sans Docker : `quant-fr-product-check` (Qwen3-8B et Ministral-8B, modèles finaux montés depuis les sorties des kernels).

**Incidents (2026-12-10) :**

- `quant-fr-product-check` v1 n'a jamais fini : le `wait` final attendait aussi les deux serveurs vLLM, qui ne s'arrêtent pas. Le kernel a tourné environ 11 h, jusqu'à épuiser le quota GPU de la semaine (39 h comptées sur 30). Arrêté en poussant une petite version sans GPU ; ses résultats sont perdus. **Correction :** le script n'attend que les deux vérifications, chacune limitée à 75 min, puis arrête les serveurs. Relance le 12/12.
- Construire l'image en local a rempli le disque de la machine de développement (image de base vLLM d'environ 35 Go). Données Docker effacées. **Règle :** l'image se construit sur GitHub Actions, pas en local.

## Préparé pour la semaine du 12/12 (sans GPU)

- **Q-E5** (`scripts/speed.py`, `scripts/kaggle_qe5.sh`) : Qwen3-4B en 16 bits et QUANT-FR 4 bits, chacun avec et sans le drafter EAGLE-FR E4b (dataset privé `quant-fr-drafter-e4b`). MT-Bench 1er tour, 40 questions par langue, batch 1, 8 et 32, k = 3, mêmes réglages que le §3.7 d'EAGLE-FR. Mesures : tokens/s, τ, et sortie identique avec et sans drafter.
- **Tests métier** (`src/quant_fr/business.py`, `scripts/business_eval.py`, `scripts/kaggle_business.sh`) : cas générés avec une graine fixe, réponses connues, aucune fuite possible dans l'entraînement. Extraction JSON (60 courriels et factures), questions sur un règlement interne (60, dont 12 sans réponse dans le document), appel d'outil (40, 4 outils), information dans un long texte (72, de 2 000 à 6 500 tokens). Pour chaque modèle : 16 bits, 4 bits public (AWQ) et QUANT-FR, écarts appariés avec IC à 95 %.
- **Test de charge complet** (`scripts/kaggle_loadtest.sh`, `scripts/capacity.py`) : un T4 par modèle, 1 à 64 utilisateurs, usages chat et RAG (documents d'environ 2 000 tokens). Capacité = utilisateurs servis avec un 1er token en moins de 2 s (p95) et au moins 10 tokens/s pour 90 % d'entre eux. Qwen3-4B en 16 bits sert de comparaison.
- **Fiches des modèles** (`model_cards/`) : résultats, fabrication, utilisation, limites.

## Vérification du serveur sur GPU (2026-12-12, `quant-fr-product-check` v3)

19 min, 0,33 h de quota. vLLM 0.34.0, un T4 par modèle, contexte de 8 192 tokens. Résultats dans `results/product/`.

- `check_api.py` : 7 vérifications sur 7 pour Qwen3-8B et pour Ministral-8B (santé, modèles, français, JSON, streaming, refus sans clé, métriques). Le contenu des requêtes n'apparaît pas dans les journaux du serveur.
- Questions courtes, 256 tokens au plus, aucune erreur :

| Modèle | Utilisateurs | Tokens/s | 1er token p95 | Tokens/s par utilisateur (médiane) |
|---|---|---|---|---|
| Qwen3-8B | 1 | 38 | 0,07 s | 37,1 |
| Qwen3-8B | 8 | 226 | 0,26 s | 30,5 |
| Qwen3-8B | 32 | 470 | 0,85 s | 16,7 |
| Ministral-8B | 1 | 34 | 0,11 s | 33,8 |
| Ministral-8B | 8 | 152 | 0,55 s | 20,6 |
| Ministral-8B | 32 | 244 | 2,07 s | 8,4 |

- Ministral-8B sature plus tôt : à 32 utilisateurs, il passe sous les critères de service (1er token en 2 s au plus, 10 tokens/s). Le test de charge complet donnera la limite exacte.
- Démarrage : environ 10 min entre l'installation et le serveur prêt, sur Kaggle.

## Test de charge (2026-12-12, `quant-fr-loadtest` v1)

1 h 40, vLLM 0.34.0, un T4 par modèle, contexte de 8 192 tokens, 1 à 64 utilisateurs simultanés, 0 erreur. Résultats dans `results/load/`.

**Chat** (questions courtes, environ 210 à 230 tokens générés par réponse) :

| Modèle | Utilisateurs servis | Tokens/s à 1 utilisateur | Tokens/s à 64 | 1er token p95 à 64 |
|---|---|---|---|---|
| Qwen3-4B 16 bits | 64 | 28 | 608 | 0,98 s |
| Qwen3-4B QUANT-FR | 64 | 66 | 819 | 0,98 s |
| Qwen3-8B QUANT-FR | 64 | 39 | 606 | 1,61 s |
| Ministral-8B QUANT-FR | 16 | 36 | 299 | 3,95 s |

- 64 est le plus haut niveau testé. Qwen3-8B y est à la limite : 10,2 tokens/s pour 90 % des utilisateurs, pour un seuil de 10.
- Gain du 4 bits sur Qwen3-4B : débit × 2,4 avec un utilisateur, × 1,35 avec 64. Le nombre d'utilisateurs servis n'est pas départagé (64 dans les deux cas).

**Longs documents** (environ 2 000 à 2 500 tokens lus, réponse d'environ 7 tokens) : **aucun modèle ne tient les critères sur T4, même avec un seul utilisateur.**

| Modèle | Requêtes/s | 1er token p95, 1 utilisateur | 1er token p95, 8 utilisateurs |
|---|---|---|---|
| Qwen3-4B 16 bits | 0,29 | 3,8 s | 22,8 s |
| Qwen3-4B QUANT-FR | 0,29 | 4,0 s | 23,5 s |
| Qwen3-8B QUANT-FR | 0,23 | 5,0 s | 30,0 s |
| Ministral-8B QUANT-FR | 0,23 | 5,0 s | 30,9 s |

- Le goulot est la lecture du document, pas la génération : environ 1 requête toutes les 3 à 4 s, quel que soit le nombre d'utilisateurs. Le 4 bits n'y change rien (4B : même débit qu'en 16 bits).
- Cause probable, non vérifiée : sur T4, vLLM choisit l'attention `TRITON_ATTN` (journaux du serveur), faute de FlashAttention, qui demande un GPU Ampere ou plus récent. Pas de mesure sur un tel GPU.
- Les tokens/s de cet usage ne veulent rien dire : les réponses sont trop courtes. Seuls les requêtes/s et le temps avant le premier token comptent.

## Tests métier (2026-12-12, `quant-fr-business` v1)

2 h 04, 232 cas par modèle, réponses dans `results/business/`. Écarts appariés avec le modèle 16 bits, IC à 95 %.

| Modèle | Tâche | 16 bits | 4 bits public (AWQ) | QUANT-FR |
|---|---|---|---|---|
| Qwen3-4B | Extraction exacte | 68,3 % | 70,0 % (+1,7 [−10,0 ; +13,3]) | 65,0 % (−3,3 [−8,3 ; 0,0]) |
| Qwen3-4B | Appel d'outil exact | 97,5 % | 92,5 % (−5,0 [−12,5 ; 0,0]) | 87,5 % (**−10,0 [−20,0 ; −2,5]**) |
| Qwen3-8B | Extraction exacte | 86,7 % | 66,7 % (**−20,0 [−30,0 ; −10,0]**) | 83,3 % (−3,3 [−8,3 ; 0,0]) |
| Qwen3-8B | Appel d'outil exact | 100 % | 97,5 % (−2,5 [−7,5 ; 0,0]) | 100 % |
| Ministral-8B | Extraction exacte | 96,7 % | — | 95,0 % (−1,7 [−5,0 ; 0,0]) |
| Ministral-8B | Appel d'outil exact | 82,5 % | — | 77,5 % (−5,0 [−12,5 ; 0,0]) |

Questions sur document et information dans un long texte : 100 % partout. Ces deux tâches sont trop faciles pour départager les versions.

- **Qwen3-4B perd sur les appels d'outils.** Ses 5 échecs sur 40 portent tous sur la même formulation (« J'ai besoin des coordonnées du client … ») : il demande confirmation ou refuse au lieu d'appeler l'outil. Le 16 bits échoue une fois sur cette formulation, l'AWQ public trois fois. Pour des outils, préférer Qwen3-8B.
- **Extraction :** toutes les erreurs portent sur le champ « client » (ville ajoutée au nom, ou prénom du destinataire). Montants, dates, numéros et villes sont tous justes. La notation est stricte : « Bâtir Ouest — Reims » compte comme une erreur.
- **Ministral :** ses échecs sur les outils sont des refus de planifier une réunion à une date jugée trop lointaine (2027), dans les deux versions.
- **Notation corrigée après coup :** vLLM retire le marqueur `[TOOL_CALLS]` de Ministral, et ses appels étaient tous comptés faux (0 % pour les deux versions). Les réponses enregistrées ont été renotées (`scripts/business_rescore.py`) ; les scores des Qwen n'ont pas changé.
- **Manque trouvé dans le serveur :** les appels d'outils n'étaient pas activés dans `quant_fr.serve`. Ajoutés pour les trois modèles, avec un contrôle dans `check_api.py`. À vérifier sur GPU (`scripts/kaggle_v1_check.sh`).

## Dernière vérification du serveur (2026-12-12, `quant-fr-v1-check` v1)

29 min. Résultats dans `results/v1/`.

- **Appels d'outils et raisonnement par l'API : vérifiés.** `check_api.py` passe en entier : 9 contrôles pour Qwen3-4B et Qwen3-8B, 8 pour Ministral-8B (pas de mode raisonnement).
- **GPU de 8 Go, simulé** en limitant vLLM à 7,2 Go sur un T4 (contexte de 8 192 tokens) : Qwen3-4B fonctionne (63 tokens/s à 1 utilisateur, 488 à 16). **Qwen3-8B ne démarre pas** : il reste 0,84 Go pour le cache au lieu de 1,12 Go. vLLM estime le contexte possible à 6 080 tokens, non testé. Le guide disait à tort que 8 Go suffisaient pour les 8B : corrigé.
- Tailles des modèles 16 bits vérifiées sur Hugging Face : 8,0 Go (Qwen3-4B) et 16,4 Go (Qwen3-8B).

## Q-E5 — 4 bits et drafter EAGLE-FR (2026-12-12 et 13, `quant-fr-qe5` v1 et v2)

Qwen3-4B, MT-Bench 1er tour, 40 questions par langue, 256 tokens au plus, greedy, k = 3, vLLM 0.34.0 sur T4. Chaque configuration est mesurée deux fois dans la v2, une par GPU, dans l'ordre inverse. Résultats dans `results/qe5/`.

Tokens/s en français (GPU 0 / GPU 1) :

| Configuration | Batch 1 | Batch 8 | Batch 32 | τ |
|---|---|---|---|---|
| 16 bits | non retenu (voir plus bas) | 145 / 149 | 271 / 279 | |
| 16 bits + drafter | 47 / 48 | 204 / 212 | 379 / 422 | 2,32 |
| QUANT-FR | 61 / 60 | 313 / 313 | 480 / 487 | |
| **QUANT-FR + drafter** | **96 / 97** | **369 / 365** | **540 / 540** | 2,29 |

- **Q5 : oui, le drafter garde son efficacité avec une cible 4 bits** (τ 2,29 contre 2,32 en FR, 2,43 contre 2,45 en EN), sans être réentraîné.
- **Gain du drafter sur QUANT-FR en français :** environ +60 % en batch 1, +17 % en batch 8, +12 % en batch 32. En anglais : +67 %, +22 %, +14 %.
- **4 bits et drafter ensemble contre le 16 bits seul, en français :** × 2,5 en batch 8, × 1,9 à 2,0 en batch 32.
- **Batch 1 en 16 bits : non retenu.** Le débit va de 7 à 17 tokens/s selon la mesure (13 dans la v1, 28 dans le test de charge). Les relevés montrent des T4 bridés par leur limite de puissance (`clocks_throttle_reasons` = 0x4, environ 66 W) : la fréquence tombe à 300–390 MHz sur 1 590, contre environ 960 MHz pour le 4 bits. Les gains calculés contre cette valeur seraient gonflés. Le « × 2,4 avec un utilisateur » du test de charge est à prendre avec la même réserve.
- **Sorties avec et sans drafter :** identiques mot pour mot à 94 % en 4 bits et 78 % en 16 bits. En 4 bits, deux sessions **sans** drafter diffèrent elles aussi (v1 contre v2 : 55 réponses identiques sur 80) : l'écart est donc compatible avec des arrondis de calcul en fp16, sans que ce soit prouvé.
- Le drafter n'est pas intégré au serveur QUANT-FR : mesure hors ligne seulement.
