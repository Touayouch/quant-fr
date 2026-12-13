import json

from quant_fr import business as b
from quant_fr.business import SCORERS


def test_generation_is_deterministic_and_sized():
    assert b.extraction() == b.extraction()
    assert len(b.extraction()) == 60 and len(b.docqa()) == 60 and len(b.tools()) == 40
    assert sum(it["gold"] is None for it in b.docqa()) == 12
    assert len({it["id"] for it in b.docqa()}) == 60


def test_extraction_text_contains_gold_values():
    for it in b.extraction(n=8):
        g = it["gold"]
        assert g["numero_facture"] in it["prompt"] and g["client"] in it["prompt"] and g["ville"] in it["prompt"]
        assert b.fr_amount(g["montant_ttc"]) in it["prompt"]


def test_score_extraction():
    it = b.extraction(n=1)[0]
    g = dict(it["gold"])
    perfect = "```json\n" + json.dumps(g, ensure_ascii=False) + "\n```"
    assert SCORERS["extraction"](perfect, it["gold"])["exact"] == 1.0
    g["montant_ttc"] = b.fr_amount(g["montant_ttc"])  # « 1 234,50 € » est accepté
    assert SCORERS["extraction"](json.dumps(g, ensure_ascii=False), it["gold"])["exact"] == 1.0
    g["ville"] = "Paris"
    s = SCORERS["extraction"](json.dumps(g, ensure_ascii=False), it["gold"])
    assert s["exact"] == 0.0 and s["fields"] == 0.8
    assert SCORERS["extraction"]("pas de JSON", it["gold"])["valid_json"] == 0.0


def test_docqa_answers_are_in_document():
    for it in b.docqa(n_docs=3):
        if it["gold"] is not None:
            assert it["gold"] in it["prompt"]
    assert SCORERS["docqa"]("Le préavis est de 4 semaines.", "4")["correct"] == 1.0
    assert SCORERS["docqa"]("Le préavis est de 14 semaines.", "4")["correct"] == 0.0
    assert SCORERS["docqa"]("« Information absente du document. »", None)["correct"] == 1.0
    assert SCORERS["docqa"]("Information absente du document.", "4")["correct"] == 0.0


def test_parse_tool_call_formats():
    hermes = '<tool_call>\n{"name": "chercher_client", "arguments": {"nom": "Studio Nacre"}}\n</tool_call>'
    mistral_new = '[TOOL_CALLS]chercher_client[ARGS]{"nom": "Studio Nacre"}'
    mistral_old = '[TOOL_CALLS][{"name": "chercher_client", "arguments": {"nom": "Studio Nacre"}}]'
    for text in (hermes, mistral_new, mistral_old):
        assert b.parse_tool_call(text) == {"name": "chercher_client", "arguments": {"nom": "Studio Nacre"}}
    assert b.parse_tool_call("Je ne peux pas.") is None


def test_score_tools():
    gold = {"name": "planifier_reunion", "args": {"date": "2027-03-05", "heure": "14:00", "participant": "Léa Roux"}}
    arguments = {"date": "2027-03-05", "heure": "14h", "participant": "Lea Roux"}
    out = f"<tool_call>{json.dumps({'name': 'planifier_reunion', 'arguments': arguments})}</tool_call>"
    assert SCORERS["tools"](out, gold)["args"] == 1.0
    wrong = out.replace("14h", "15h")
    assert SCORERS["tools"](wrong, gold) == {"called": 1.0, "name": 1.0, "args": 0.0}


def test_long_context_needle():
    filler = [f"Article {i}. " + "Texte sans rapport. " * 40 for i in range(200)]
    items = b.long_context(filler, lengths=(2000,), depths=(0.5,), per_cell=3)
    assert len(items) == 3
    for it in items:
        assert it["gold"] in it["prompt"] and 6000 < len(it["prompt"]) < 12000
    assert SCORERS["long"]("Le code est 123 456.", "123456")["correct"] == 1.0


def test_tool_call_mistral_without_special_tokens():
    text = 'Un instant.convertir_devise{"montant": 75.5, "de": "USD", "vers": "EUR"}'
    gold = {"name": "convertir_devise", "args": {"montant": 75.5, "de": "USD", "vers": "EUR"}}
    assert SCORERS["tools"](text, gold)["args"] == 1.0
    assert SCORERS["tools"](text.replace("75.5", "75"), gold)["args"] == 0.0
    assert b.parse_tool_call("La fonction chercher_client n'est pas disponible.") is None
