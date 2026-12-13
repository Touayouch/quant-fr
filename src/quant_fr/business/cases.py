"""Cas de test métier en français, générés avec une graine fixe : la bonne réponse est toujours connue.

- extraction : un courriel ou une facture -> JSON (5 champs) ;
- docqa : questions sur un règlement interne, dont certaines sans réponse dans le document ;
- tools : choisir le bon outil et ses arguments ;
- long_context : retrouver une information placée dans un long texte.
"""

from __future__ import annotations

import random

MONTHS = [
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
]
FIRST = [
    "Claire",
    "Julien",
    "Sophie",
    "Karim",
    "Nathalie",
    "Thomas",
    "Amina",
    "Pierre",
    "Camille",
    "Mehdi",
    "Isabelle",
    "Hugo",
    "Léa",
    "Olivier",
    "Fatima",
    "Antoine",
]
LAST = [
    "Durand",
    "Lefèvre",
    "Moreau",
    "Benali",
    "Girard",
    "Roux",
    "Fontaine",
    "Chevalier",
    "Mercier",
    "Diallo",
    "Lambert",
    "Bonnet",
    "Faure",
    "Rousseau",
    "Blanc",
    "Garnier",
]
COMPANIES = [
    "Atelier Lumière",
    "Bâtir Ouest",
    "Clinique des Tilleuls",
    "Transports Merlin",
    "Boulangerie Vauban",
    "Cabinet Arnaud et Fils",
    "Imprimerie du Port",
    "Verger Saint-Jean",
    "Garage des Alpes",
    "Studio Nacre",
]
CITIES = [
    "Lyon",
    "Nantes",
    "Lille",
    "Toulouse",
    "Rennes",
    "Grenoble",
    "Dijon",
    "Brest",
    "Metz",
    "Angers",
    "Limoges",
    "Reims",
    "Tours",
    "Pau",
]

ABSENT = "Information absente du document."


def fr_amount(x: float) -> str:
    whole, cents = f"{x:,.2f}".split(".")
    return whole.replace(",", " ") + "," + cents + " €"


def fr_date(y: int, m: int, d: int) -> str:
    return f"{'1er' if d == 1 else d} {MONTHS[m - 1]} {y}"


EXTRACTION_TEMPLATES = [
    "Bonjour {contact},\n\nVeuillez trouver ci-joint la facture n° {num} pour les travaux réalisés chez {client}, "
    "à {ville}. Le montant total s'élève à {ttc} TTC ({ht} HT). Merci de procéder au règlement avant le {due}.\n\n"
    "Cordialement,\n{sender}",
    "FACTURE {num}\nÉmise le {issued}\nClient : {client} — {ville}\nTotal HT : {ht}\nTVA 20 % : {tva}\n"
    "Total TTC : {ttc}\nÉchéance de paiement : {due}",
    "Objet : relance facture {num}\n\nMadame, Monsieur,\n\nSauf erreur de notre part, la facture {num} adressée à "
    "{client} (établissement de {ville}), d'un montant de {ttc} TTC, reste impayée. Nous vous remercions de bien "
    "vouloir la régler au plus tard le {due}. Pour rappel, elle avait été émise le {issued}.\n\n{sender}",
    "Salut {contact}, petit point compta : {client} à {ville} nous doit toujours {ttc} (TTC) sur la {num}. "
    "Date limite : {due}. Tu peux relancer ? Merci, {sender}",
]


def extraction(n: int = 60, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for i in range(n):
        ht = round(rng.uniform(120, 48000), 2)
        ttc = round(ht * 1.2, 2)
        y, m, d = 2026, rng.randint(1, 12), rng.randint(1, 28)
        im, idd = (m - 1 or 12), rng.randint(1, 28)
        gold = {
            "client": rng.choice(COMPANIES),
            "ville": rng.choice(CITIES),
            "numero_facture": f"F-{y}-{rng.randint(100, 9999):04d}",
            "montant_ttc": ttc,
            "date_echeance": f"{y}-{m:02d}-{d:02d}",
        }
        text = EXTRACTION_TEMPLATES[i % len(EXTRACTION_TEMPLATES)].format(
            contact=rng.choice(FIRST),
            sender=f"{rng.choice(FIRST)} {rng.choice(LAST)}",
            num=gold["numero_facture"],
            client=gold["client"],
            ville=gold["ville"],
            ttc=fr_amount(ttc),
            ht=fr_amount(ht),
            tva=fr_amount(round(ttc - ht, 2)),
            due=fr_date(y, m, d),
            issued=fr_date(y if m > 1 else y - 1, im, idd),
        )
        prompt = (
            "Extrais les informations de ce document au format JSON, avec les clés client, ville, "
            "numero_facture, montant_ttc (nombre) et date_echeance (AAAA-MM-JJ). Réponds uniquement par le JSON."
            f"\n\n{text}"
        )
        items.append({"id": f"extraction-{i}", "prompt": prompt, "gold": gold})
    return items


DOC_FACTS = [  # clé, phrase du document, question, valeurs possibles
    (
        "conges",
        "Chaque salarié à temps plein bénéficie de {v} jours ouvrés de congés payés par an.",
        "Combien de jours de congés payés a un salarié à temps plein ?",
        [25, 27, 28, 30],
    ),
    (
        "teletravail",
        "Le télétravail est autorisé jusqu'à {v} jours par semaine, après accord du responsable.",
        "Combien de jours de télétravail par semaine sont autorisés au maximum ?",
        [2, 3],
    ),
    (
        "essai",
        "La période d'essai des cadres est fixée à {v} mois, renouvelable une fois.",
        "Quelle est la durée de la période d'essai des cadres, en mois ?",
        [2, 3, 4],
    ),
    (
        "preavis",
        "En cas de démission, le préavis est de {v} semaines pour les employés.",
        "Quelle est la durée du préavis de démission pour les employés, en semaines ?",
        [2, 4, 6, 8],
    ),
    (
        "repas",
        "Les frais de repas sont remboursés dans la limite de {v} euros par repas.",
        "Quel est le plafond de remboursement d'un repas, en euros ?",
        [17, 19, 21, 23, 25],
    ),
    (
        "mutuelle",
        "L'employeur prend en charge {v} % de la cotisation de la mutuelle.",
        "Quelle part de la cotisation de mutuelle l'employeur prend-il en charge, en pourcentage ?",
        [50, 60, 70, 80],
    ),
    (
        "arrivee",
        "Les bureaux ouvrent à {v} heures ; la plage fixe commence une heure plus tard.",
        "À quelle heure ouvrent les bureaux ?",
        [7, 8],
    ),
    (
        "km",
        "Les déplacements en véhicule personnel sont indemnisés à {v} centimes par kilomètre.",
        "Combien de centimes par kilomètre sont versés pour un déplacement en véhicule personnel ?",
        [38, 41, 45, 52],
    ),
    (
        "prime",
        "La prime d'ancienneté est versée à partir de {v} ans de présence dans l'entreprise.",
        "À partir de combien d'années de présence la prime d'ancienneté est-elle versée ?",
        [3, 4, 5],
    ),
    (
        "formation",
        "Chaque salarié peut suivre {v} heures de formation par an sur le temps de travail.",
        "Combien d'heures de formation par an un salarié peut-il suivre sur son temps de travail ?",
        [14, 21, 35],
    ),
]
MISSING_QUESTIONS = [
    "Quel est le montant du budget annuel consacré aux séminaires d'équipe ?",
    "Combien de places de parking l'entreprise met-elle à disposition ?",
    "Quel est le nom du délégué à la protection des données ?",
    "Les animaux de compagnie sont-ils acceptés dans les bureaux ?",
    "Quel est le montant de la prime de Noël ?",
    "Combien de jours de congé sont accordés pour un déménagement ?",
]


def docqa(n_docs: int = 12, per_doc: int = 5, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for d in range(n_docs):
        facts = rng.sample(DOC_FACTS, 8)
        values = {k: rng.choice(vals) for k, _, _, vals in facts}
        company = rng.choice(COMPANIES)
        body = "\n".join(f"Article {j + 1}. " + s.format(v=values[k]) for j, (k, s, _, _) in enumerate(facts))
        doc = f"RÈGLEMENT INTERNE — {company}\n\n{body}"
        asked = rng.sample(facts, per_doc - 1)
        qs = [(q, str(values[k])) for k, _, q, _ in asked] + [(rng.choice(MISSING_QUESTIONS), None)]
        for j, (q, gold) in enumerate(qs):
            prompt = (
                f"Réponds à la question en t'appuyant uniquement sur le document ci-dessous. Si l'information "
                f"n'y figure pas, réponds exactement : « {ABSENT} »\n\nDocument :\n{doc}\n\nQuestion : {q}"
            )
            items.append({"id": f"docqa-{d}-{j}", "prompt": prompt, "gold": gold})
    return items


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "creer_ticket",
            "description": "Crée un ticket de support informatique.",
            "parameters": {
                "type": "object",
                "properties": {
                    "titre": {"type": "string"},
                    "priorite": {"type": "string", "enum": ["basse", "normale", "haute"]},
                },
                "required": ["titre", "priorite"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "chercher_client",
            "description": "Recherche une fiche client par nom d'entreprise.",
            "parameters": {"type": "object", "properties": {"nom": {"type": "string"}}, "required": ["nom"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "planifier_reunion",
            "description": "Planifie une réunion dans l'agenda partagé.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "description": "AAAA-MM-JJ"},
                    "heure": {"type": "string", "description": "HH:MM"},
                    "participant": {"type": "string"},
                },
                "required": ["date", "heure", "participant"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convertir_devise",
            "description": "Convertit un montant d'une devise vers une autre.",
            "parameters": {
                "type": "object",
                "properties": {
                    "montant": {"type": "number"},
                    "de": {"type": "string", "description": "code ISO, ex. EUR"},
                    "vers": {"type": "string", "description": "code ISO, ex. USD"},
                },
                "required": ["montant", "de", "vers"],
            },
        },
    },
]


def tools(n: int = 40, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for i in range(n):
        kind = i % 4
        if kind == 0:
            prio, word = rng.choice([("haute", "urgent : "), ("basse", "pas pressé, mais "), ("normale", "")])
            thing = rng.choice(
                [
                    "l'imprimante du 2e étage ne répond plus",
                    "mon VPN se coupe toutes les 10 minutes",
                    "je n'ai plus accès à la messagerie",
                    "l'écran de la salle Orion reste noir",
                ]
            )
            prompt = f"{word.capitalize() if word else ''}{thing}. Ouvre un ticket, priorité {prio}."
            gold = {"name": "creer_ticket", "args": {"priorite": prio}}
        elif kind == 1:
            company = rng.choice(COMPANIES)
            prompt = rng.choice(
                [
                    "Retrouve-moi la fiche client de {c}.",
                    "Tu peux chercher {c} dans le CRM ?",
                    "J'ai besoin des coordonnées du client {c}.",
                ]
            ).format(c=company)
            gold = {"name": "chercher_client", "args": {"nom": company}}
        elif kind == 2:
            m, d, h = rng.randint(1, 12), rng.randint(1, 28), rng.choice([9, 10, 11, 14, 15, 16])
            who = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            prompt = f"Cale une réunion avec {who} le {fr_date(2027, m, d)} à {h} h."
            gold = {
                "name": "planifier_reunion",
                "args": {"date": f"2027-{m:02d}-{d:02d}", "heure": f"{h:02d}:00", "participant": who},
            }
        else:
            amount = rng.choice([150, 1200, 75.5, 9800, 420])
            src, dst = rng.choice([("EUR", "USD"), ("USD", "EUR"), ("EUR", "GBP"), ("CHF", "EUR")])
            names = {"EUR": "euros", "USD": "dollars américains", "GBP": "livres sterling", "CHF": "francs suisses"}
            prompt = f"Combien font {str(amount).replace('.', ',')} {names[src]} en {names[dst]} ?"
            gold = {"name": "convertir_devise", "args": {"montant": amount, "de": src, "vers": dst}}
        items.append({"id": f"tools-{i}", "prompt": prompt, "gold": gold})
    return items


def long_context(
    filler: list[str],
    lengths=(2000, 4000, 7000),
    depths=(0.1, 0.5, 0.9),
    per_cell: int = 8,
    seed: int = 0,
    chars_per_token: float = 4.0,
) -> list[dict]:
    """filler : textes français sans rapport (articles de presse), mis bout à bout jusqu'à la longueur voulue."""
    rng = random.Random(seed)
    items = []
    for length in lengths:
        for depth in depths:
            for i in range(per_cell):
                texts = filler[:]
                rng.shuffle(texts)
                budget, parts = int(length * chars_per_token), []
                for t in texts:
                    if sum(map(len, parts)) >= budget:
                        break
                    parts.append(t)
                city, code = rng.choice(CITIES), f"{rng.randint(100000, 999999)}"
                needle = f"Note interne : le code d'accès au local d'archives de l'agence de {city} est {code}."
                pos = int(len(parts) * depth)
                parts.insert(pos, needle)
                prompt = (
                    "Voici une revue de presse interne.\n\n"
                    + "\n\n".join(parts)
                    + f"\n\nQuestion : quel est le code d'accès au local d'archives de l'agence de {city} ? "
                    "Réponds seulement par le code."
                )
                items.append(
                    {
                        "id": f"long-{length}-{depth}-{i}",
                        "prompt": prompt,
                        "gold": code,
                        "length": length,
                        "depth": depth,
                    }
                )
    return items
