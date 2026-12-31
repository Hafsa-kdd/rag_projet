"""Vérifie que chaque question est bien reliée au corpus : python -m tests.test_questions"""
from collections import Counter
from src import corpus, questions

docs = corpus.charger("data/corpus")
qs = questions.charger("data/evaluation/questions.xlsx", docs)
print("Questions par type :", dict(Counter(q["type"] for q in qs)))
print("Réglage / test     :", " / ".join(str(sum(q["groupe"] == g for q in qs)) for g in questions.GROUPES))
print("Questions relues   :", sum(bool(q["verifie_par"].strip()) for q in qs), "sur", len(qs))
print("À corriger/supprimer :", [q["id"] for q in qs if q["avis"].strip().lower() not in ("", "ok")])
print("Toutes les phrases sources ont été retrouvées dans le corpus.")
