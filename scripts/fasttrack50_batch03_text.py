#!/usr/bin/env python3
"""FastTrack 5.0 — external-source pinned fastText LID with new short/long/ambiguous fixtures."""
import hashlib
import json
import tempfile
from pathlib import Path
from scripts.fasttext_lid_smoke import download_model

SHA = "8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83"
FIXTURES = {
 "it": ["Stasera cucino la pasta", "Ho fatto una passeggiata in montagna",
        "Questo file non si apre sul telefono", "Buonanotte e a domani",
        "Per favore controlla la prenotazione", "Vorrei una tazza di caffè"],
 "en": ["The train is arriving tonight", "Please upload the documents",
        "This app works without internet", "My favorite book is on the shelf",
        "We are going hiking tomorrow", "The battery needs charging"],
 "es": ["La aplicación funciona sin internet", "Por favor guarda el documento",
        "Mañana vamos a la montaña", "Me gustaría tomar un café",
        "El tren llegará por la tarde", "Esta receta es muy sencilla"],
 "fr": ["Je prépare le dîner ce soir", "Cette application marche sans réseau",
        "Le train arrive à la gare", "Je voudrais une tasse de café",
        "Merci pour votre réponse rapide", "Nous allons visiter le musée"],
 "de": ["Ich brauche eine neue Batterie", "Wir gehen morgen wandern",
        "Die Anwendung funktioniert offline", "Bitte speichere das Dokument",
        "Der Zug kommt am Abend", "Ich trinke gerne Kaffee"],
 "pt": ["Vou preparar o jantar hoje", "Este aplicativo funciona sem internet",
        "O trem chega amanhã", "Quero tomar um café agora",
        "Obrigado pela sua resposta", "Por favor salve o documento"],
}
AMBIGUOUS = ["Roma", "Paris", "No", "OK", "menu", "internet", "pizza", "taxi",
             "Ciao hello", "Grazie thanks", "Bonjour hello", "Hola grazie"]


def summarize(rows):
    by_language = {lang: {"correct": sum(x["correct"] for x in rows if x["expected"] == lang),
                           "total": sum(x["expected"] == lang for x in rows)} for lang in FIXTURES}
    return {"correct": sum(x["correct"] for x in rows),
            "total": len(rows), "per_language": by_language}


def run():
    import fasttext
    payload, sha = download_model(SHA)
    if sha != SHA or hashlib.sha256(payload).hexdigest() != SHA:
        raise ValueError("pinned LID original pack changed")
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "lid.ftz"
        path.write_bytes(payload)
        model = fasttext.load_model(str(path))
        observed = []
        for lang, texts in FIXTURES.items():
            for sample in texts:
                labels, scores = model.predict(sample, k=1)
                got = labels[0].removeprefix("__label__")
                observed.append({"expected": lang, "predicted": got, "correct": got == lang,
                                 "confidence": round(float(scores[0]), 6), "length": len(sample)})
        ambiguous = []
        for sample in AMBIGUOUS:
            labels, scores = model.predict(sample, k=1)
            ambiguous.append({"text": sample, "predicted": labels[0].removeprefix("__label__"),
                              "confidence": round(float(scores[0]), 6),
                              "no_single_correct_label": True})
    return {"experiment": "FASTTRACK50_TEXT_LID_BATCH03", "model_id": "TAI-001",
            "model_sha256": sha, "model_bytes": len(payload),
            "labelled_fixtures": observed, "summary": summarize(observed),
            "unlabelled_ambiguous_probes": ambiguous,
            "evidence_level_unchanged": "E3",
            "android_tested": False, "commercial_release_approved": False,
            "limits": "36 author-curated phrases and 12 ambiguous tokens, not independent representative corpus"}


def main():
    report = run()
    path = Path("build/fasttrack50-batch03-text.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"experiment": report["experiment"], "summary": report["summary"],
                      "candidate_promotion": False}, sort_keys=True))


if __name__ == "__main__":
    main()
