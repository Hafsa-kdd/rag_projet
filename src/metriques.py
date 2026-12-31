"""Métriques de récupération. Elles comparent des positions dans le texte, jamais des numéros de chunk :
elles restent donc valables quel que soit le découpage."""
import math, random

def couvre(chunk, source, seuil=0.5):
    """Le chunk contient-il la source ? Il faut au moins la moitié de la phrase source
    (ou, pour un chunk plus petit que la phrase, au moins la moitié du chunk)."""
    if chunk["doc_id"] != source["doc_id"]: return False
    commun = min(chunk["fin"], source["fin"]) - max(chunk["debut"], source["debut"])
    return commun >= seuil * min(source["fin"] - source["debut"], chunk["fin"] - chunk["debut"])

def gains(passages, q):
    """Gain de chaque rang : 1 si le passage apporte une source nécessaire qu'on n'avait pas encore, sinon 0.
    Deux chunks qui se chevauchent et contiennent la même phrase ne comptent donc qu'une fois."""
    vues, res = set(), []
    for p in passages:
        nouvelles = {i for i, s in enumerate(q["sources"]) if couvre(p, s)} - vues
        if not q["toutes_necessaires"] and vues: nouvelles = set()  # une seule source suffit : déjà trouvée
        vues |= nouvelles
        res.append(len(nouvelles) if q["toutes_necessaires"] else min(1, len(nouvelles)))
    return res

def evaluer_question(passages, q, ks=(1, 3, 5, 10)):
    """Recall@k : part des sources nécessaires trouvées dans les k premiers passages.
    MRR : 1 / rang du premier bon passage (0 si aucun parmi les passages fournis, ici les 10 premiers).
    nDCG@k : comme Recall@k, mais un bon passage compte moins s'il est mal classé."""
    g, n = gains(passages, q), len(q["sources"]) if q["toutes_necessaires"] else 1
    premier = next((r for r, x in enumerate(g, 1) if x), None)
    m = {"MRR": 1 / premier if premier else 0.0}
    for k in ks:
        m[f"Recall@{k}"] = min(1.0, sum(g[:k]) / n)
        ideal = sum(1 / math.log2(r + 1) for r in range(1, min(n, k) + 1))
        m[f"nDCG@{k}"] = min(1.0, sum(x / math.log2(r + 1) for r, x in enumerate(g[:k], 1)) / ideal)
    return m, premier

def moyenne_ic(valeurs, tirages=2000, graine=0):
    """Moyenne et intervalle de confiance à 95 % par bootstrap : on retire au hasard, avec remise, autant de
    questions qu'il y en a, on recalcule la moyenne, et on recommence."""
    alea, n = random.Random(graine), len(valeurs)
    m = sorted(sum(alea.choices(valeurs, k=n)) / n for _ in range(tirages))
    return sum(valeurs) / n, m[int(0.025 * tirages)], m[int(0.975 * tirages) - 1]

def difference_ic(a, b, tirages=2000, graine=0):
    """Écart moyen b - a sur les MÊMES questions, avec son intervalle à 95 %.
    Si l'intervalle contient 0, on ne peut pas affirmer que les deux méthodes sont différentes."""
    return moyenne_ic([y - x for x, y in zip(a, b)], tirages, graine)
