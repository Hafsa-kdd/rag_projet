"""Vérifie les métriques sur des cas calculés à la main : python -m tests.test_metriques"""
from math import isclose, log2
from src.metriques import couvre, evaluer_question, moyenne_ic

def c(doc, debut, fin): return {"doc_id": doc, "debut": debut, "fin": fin}
A, B, rien = c("loi", 100, 200), c("arrete", 0, 50), c("autre", 0, 500)
simple = {"sources": [A], "toutes_necessaires": False}
deux = {"sources": [A, B], "toutes_necessaires": True}
ou = {"sources": [A, B], "toutes_necessaires": False}

# un chunk est bon s'il contient au moins la moitié de la phrase, dans le bon texte
assert couvre(c("loi", 0, 150), A) and not couvre(c("loi", 0, 149), A) and not couvre(c("arrete", 100, 200), A)
assert couvre(c("loi", 120, 140), A)  # petit chunk situé dans la phrase

# bon passage au rang 3
m, rang = evaluer_question([rien, rien, c("loi", 0, 300)], simple)
assert rang == 3 and isclose(m["MRR"], 1 / 3) and m["Recall@1"] == 0 and m["Recall@3"] == 1 and isclose(m["nDCG@5"], 1 / log2(4))

# deux chunks qui se chevauchent ne comptent qu'une fois ; aucun bon passage : tout vaut 0
m, _ = evaluer_question([c("loi", 0, 300), c("loi", 50, 350)], simple); assert m["Recall@5"] == m["nDCG@5"] == 1
m, rang = evaluer_question([rien], simple); assert rang is None and m["MRR"] == m["Recall@10"] == m["nDCG@5"] == 0

# multi-sauts : une source sur deux = 0,5 ; les deux aux rangs 1 et 2 = 1
m, _ = evaluer_question([c("loi", 0, 300), rien], deux); assert m["Recall@5"] == 0.5
m, _ = evaluer_question([c("loi", 0, 300), c("arrete", 0, 90)], deux); assert m["Recall@5"] == 1 and isclose(m["nDCG@5"], 1)
# sources équivalentes : une seule suffit
m, _ = evaluer_question([rien, c("arrete", 0, 90)], ou); assert m["Recall@5"] == 1 and m["MRR"] == 0.5

m, bas, haut = moyenne_ic([0, 1] * 50); assert m == 0.5 and 0.38 < bas < 0.45 and 0.55 < haut < 0.62
print("Toutes les métriques sont correctes.")
