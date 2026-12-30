"""Chargement du corpus : textes, métadonnées et positions des articles."""
import csv, json
from pathlib import Path

def charger(dossier):
    d = Path(dossier)
    docs = {}
    for m in csv.DictReader(open(d / "metadonnees.csv", encoding="utf-8-sig")):
        m["texte"] = (d / "textes" / f"{m['doc_id']}.txt").read_text(encoding="utf-8")
        m["articles"] = []
        docs[m["doc_id"]] = m
    for ligne in open(d / "articles.jsonl", encoding="utf-8"):
        a = json.loads(ligne)
        docs[a["doc_id"]]["articles"].append({k: a[k] for k in ("article", "debut", "fin", "statut")})
    return docs
