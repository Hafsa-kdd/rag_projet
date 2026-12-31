"""Méthodes de récupération. Chacune reçoit les chunks et fournit chercher(question, k)."""
import re, unicodedata
from collections import Counter
import faiss, numpy as np

def a_indexer(c):
    """Texte utilisé pour la recherche : le chunk, précédé de son en-tête si le découpage en ajoute un."""
    return c.get("contexte", "") + c["texte"]

class Dense:
    """Embeddings + index FAISS exact (produit scalaire = cosinus car vecteurs normalisés)."""
    def __init__(self, chunks, modele, encodeur=None):
        if encodeur is None:
            from sentence_transformers import SentenceTransformer
            encodeur = SentenceTransformer(modele)
        self.enc, self.chunks = encodeur, chunks
        # les modèles E5 exigent les préfixes « query: » et « passage: »
        e5 = "e5" in modele.lower()
        self.pq, self.pp = ("query: ", "passage: ") if e5 else ("", "")
        X = self._encoder([self.pp + a_indexer(c) for c in chunks])
        self.index = faiss.IndexFlatIP(X.shape[1]); self.index.add(X)

    def _encoder(self, textes):
        return np.asarray(self.enc.encode(textes, normalize_embeddings=True, batch_size=32), dtype="float32")

    def chercher(self, question, k=5):
        s, i = self.index.search(self._encoder([self.pq + question]), k)
        return [{**self.chunks[j], "score": float(x), "rang": r + 1}
                for r, (x, j) in enumerate(zip(s[0], i[0])) if j >= 0]

MOTS_VIDES = set("""a au aux avec ce ces cet cette comme dans de des du elle elles en est et etre il ils la le les
leur leurs lors mais ne nous on ou par pas peut peuvent plus pour qu que quel quelle quelles quels qui sa sans se ses
si son sont sur un une vous y""".split())

def mots(texte):
    """Découpe un texte en mots comparables : sans accents ni majuscules, sans mots vides, pluriels simples retirés."""
    t = re.sub(r"\b(?:[A-Z]\.\s?){2,}[A-Z]?\b\.?", lambda m: re.sub(r"[.\s]", "", m[0]) + " ", texte)  # O.P.C.V.M. -> OPCVM
    t = unicodedata.normalize("NFD", t.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    res = []
    for m in re.findall(r"\d+(?:[-.,]\d+)+|\w+", t):  # « 1665-26 » reste un seul mot
        if m in MOTS_VIDES or (len(m) == 1 and not m.isdigit()): continue
        res.append(re.sub(r"[sx]$", "", m) if len(m) > 3 and m.isalpha() else m)
    return res

class BM25:
    """Recherche lexicale : score élevé si le chunk contient les mots de la question, surtout les mots rares.
    k1 limite l'effet d'un mot répété ; b corrige l'avantage des chunks longs."""
    def __init__(self, chunks, k1=1.5, b=0.75, encodeur=None):  # encodeur : inutilisé, même interface que Dense
        self.chunks = chunks
        docs = [mots(a_indexer(c)) for c in chunks]
        longueur = np.array([len(d) for d in docs]); norme = k1 * (1 - b + b * longueur / longueur.mean())
        self.index = {}  # mot -> (numéros des chunks, poids du mot dans ces chunks)
        for j, d in enumerate(docs):
            for m, tf in Counter(d).items(): self.index.setdefault(m, []).append((j, tf))
        for m, l in self.index.items():
            j, tf = np.array(l).T
            idf = np.log(1 + (len(docs) - len(j) + 0.5) / (len(j) + 0.5))
            self.index[m] = (j, idf * tf * (k1 + 1) / (tf + norme[j]))

    def chercher(self, question, k=5):
        s = np.zeros(len(self.chunks))
        for m in mots(question):
            if m in self.index: j, p = self.index[m]; s[j] += p
        ordre = [j for j in np.argsort(-s, kind="stable")[:k] if s[j] > 0]
        return [{**self.chunks[j], "score": float(s[j]), "rang": r + 1} for r, j in enumerate(ordre)]

RETRIEVERS = {"dense": Dense, "bm25": BM25}
