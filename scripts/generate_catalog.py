#!/usr/bin/env python3
"""Generate the durable human-readable TinyAI model list from MODELS.json."""
import argparse
import json
from pathlib import Path
from scripts.validate_registry import ROOT

FILE = ROOT / "docs" / "CATALOG.md"


def escape(s):
    return str(s or "").replace("|", r"\|").replace("\r", " ").replace("\n", " ")


def render(db):
    models = db["models"]
    counts = {level: sum(m["evidence_level"] == level for m in models)
              for level in ("E0", "E1", "E2")}
    higher = sum(m["evidence_level"] in ("E3", "E4", "E5") for m in models)
    lines = [
        "# Catalogo personale TinyAI",
        "",
        "> Registro persistente dei modelli proposti. Una voce E0 è un'idea da verificare, non un modello scaricato o funzionante.",
        "",
        f"**Totale: {len(models)} voci.** E0: {counts['E0']} · E1: {counts['E1']} · E2: {counts['E2']} · E3+: {higher}.",
        "",
        "| ID | Modello o famiglia | Categoria | Evidenza | Stato | App candidate |",
        "|---|---|---|---|---|---|",
    ]
    for m in models:
        apps = ", ".join(m.get("app_candidates", []))
        lines.append(
            f"| {m['id']} | [{escape(m['name'])}]({m['source_url']}) "
            f"| {escape(m['category'])} | {escape(m['evidence_level'])} "
            f"| {escape(m.get('catalog_status', 'candidate'))} | {escape(apps)} |")
    lines.extend([
        "",
        "Le dimensioni e le licenze effettive sono registrate nel file [MODELS.json](../registry/MODELS.json). Le famiglie senza artefatto verificato non sono conteggiate come modelli pronti.",
        "",
        "Per aggiungere nuovi modelli: [proposta su GitHub](../.github/ISSUE_TEMPLATE/proponi-modello.yml) oppure [CLI di inserimento](CATALOG_POLICY.md). I modelli rifiutati, sospesi o sostituiti rimangono in catalogo.",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    db = json.loads((ROOT / "registry" / "MODELS.json").read_text())
    output = render(db)
    if args.check:
        if not FILE.exists() or FILE.read_text(encoding="utf-8") != output:
            raise SystemExit("CATALOG_DRIFT: run python3 -m scripts.generate_catalog before PR")
        print(f"CATALOG_INDEX_PASS {len(db['models'])}")
    else:
        FILE.write_text(output, encoding="utf-8")
        print(f"CATALOG_INDEX_UPDATED {len(db['models'])}")


if __name__ == "__main__":
    main()
