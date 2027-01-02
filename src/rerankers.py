"""Reranking : un second modèle relit les meilleurs candidats et les remet dans le bon ordre.
La recherche compare des vecteurs calculés séparément ; le cross-encoder lit la question et le passage ENSEMBLE :
plus précis, mais trop lent pour tout le corpus. On ne lui donne donc que les « candidats » premiers passages."""
from functools import lru_cache
from .retrievers import a_indexer

@lru_cache(maxsize=None)
def charger_modele(modele):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(modele, max_length=512)

class AvecReranking:
    """Même interface que les méthodes de recherche : chercher(question, k)."""
    def __init__(self, retriever, modele, candidats=20, cross_encoder=None):
        if candidats < 1: raise ValueError("candidats doit être au moins égal à 1")
        self.retriever, self.candidats = retriever, candidats
        self.modele = cross_encoder or charger_modele(modele)

    def chercher(self, question, k=5):
        trouves = self.retriever.chercher(question, max(k, self.candidats))
        tete, suite = trouves[:self.candidats], trouves[self.candidats:]
        if not tete: return []
        notes = self.modele.predict([(question, a_indexer(p)) for p in tete], batch_size=32, show_progress_bar=False)
        ordre = sorted(range(len(tete)), key=lambda i: (-float(notes[i]), i))  # à égalité, l'ordre de la recherche
        res = [{**tete[i], "score": float(notes[i]), "rang_avant": tete[i]["rang"]} for i in ordre]
        # passages demandés au-delà des candidats : ils restent derrière, dans leur ordre d'origine
        res += [{**p, "rang_avant": p["rang"]} for p in suite]
        return [{**p, "rang": r + 1} for r, p in enumerate(res[:k])]
