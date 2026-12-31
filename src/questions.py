"""Jeu d'évaluation : lit data/evaluation/questions.xlsx et retrouve la position de chaque phrase source.
La position (debut, fin) ne dépend pas du découpage : les mêmes questions servent à comparer tous les chunkings."""
import re
from openpyxl import load_workbook
from .generateur import ABSTENTION

TYPES = ("factuelle", "paraphrasee", "termes_exacts", "multi_sauts", "sans_reponse", "contradictoire", "distracteur")

def localiser(docs, doc_id, phrase):
    """Cherche la phrase dans le texte, sans tenir compte des sauts de ligne ni du type d'apostrophe."""
    if doc_id not in docs: raise ValueError(f"texte inconnu : {doc_id}")
    motif = r"\s+".join(re.sub(r"['’‘]", "['’‘]", re.escape(m)) for m in phrase.split())
    trouve = list(re.finditer(motif, docs[doc_id]["texte"]))
    if len(trouve) != 1: raise ValueError(f"phrase trouvée {len(trouve)} fois dans {doc_id} : {phrase[:60]}")
    debut, fin = trouve[0].span()
    article = next((a["article"] for a in docs[doc_id]["articles"] if a["debut"] <= debut < a["fin"]), "")
    return {"doc_id": doc_id, "article": article, "debut": debut, "fin": fin}

GROUPES = ("reglage", "test")

def charger(chemin, docs, groupe=None):
    """Renvoie les questions avec leurs sources. groupe : « reglage » pour choisir une méthode, « test » pour
    mesurer le résultat final (une seule fois, à la fin), None pour tout. multi_sauts : toutes les sources sont nécessaires ;
    autres types : chaque source suffit (la même règle est écrite à deux endroits)."""
    res, erreurs = [], []
    lignes = load_workbook(chemin, data_only=True)["questions"].iter_rows(values_only=True)
    colonnes = next(lignes)
    for ligne in lignes:
        q = {c: "" if v is None else str(v) for c, v in zip(colonnes, ligne) if c}
        if not any(q.values()): continue  # ligne vide
        try:
            if q["type"] not in TYPES: raise ValueError(f"type inconnu : {q['type']}")
            if not q["question"].strip() or not q["reponse"].strip(): raise ValueError("question ou réponse vide")
            if q.get("groupe") not in GROUPES: raise ValueError("groupe : « reglage » ou « test » attendu")
            q["sources"] = [localiser(docs, q[f"doc_{i}"], q[f"phrase_{i}"]) for i in (1, 2) if q[f"doc_{i}"]]
            attendu = {"sans_reponse": (0,), "multi_sauts": (2,)}.get(q["type"], (1, 2))
            if len(q["sources"]) not in attendu: raise ValueError(f"{len(q['sources'])} source(s) pour {q['type']}")
            q["toutes_necessaires"] = q["type"] == "multi_sauts"
            res.append(q)
        except ValueError as e: erreurs.append(f"{q['id']} : {e}")
    ids = [q["id"] for q in res]
    erreurs += [f"{i} : identifiant en double" for i in {i for i in ids if ids.count(i) > 1}]
    if erreurs: raise ValueError("questions.xlsx à corriger :\n" + "\n".join(erreurs))
    return [q for q in res if groupe in (None, q["groupe"])]
