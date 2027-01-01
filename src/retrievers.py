"""Méthodes de récupération. Chacune reçoit les chunks et fournit chercher(question, k)."""
import re, unicodedata
from functools import lru_cache
from collections import Counter
import faiss, numpy as np

def a_indexer(c):
    """Texte utilisé pour la recherche : le chunk, précédé de son en-tête si le découpage en ajoute un."""
    return c.get("contexte", "") + c["texte"]

@lru_cache(maxsize=None)
def charger_encodeur(modele):
    """Chargé une seule fois, même si plusieurs configurations utilisent le même modèle."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(modele)

def prefixes(modele):
    """Texte à ajouter devant la question et devant les passages : chaque modèle a ses propres règles."""
    m = modele.lower()
    if "qwen3-embedding" in m:
        return "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:", ""
    if "e5" in m: return "query: ", "passage: "
    return "", ""  # BGE-M3 n'en demande pas

_VECTEURS = {}  # (modèle, textes) -> vecteurs des chunks, pour ne pas les recalculer à chaque configuration

class Dense:
    """Embeddings + index FAISS exact (produit scalaire = cosinus car vecteurs normalisés)."""
    def __init__(self, chunks, modele, encodeur=None):
        self.enc, self.chunks = encodeur or charger_encodeur(modele), chunks
        self.pq, self.pp = prefixes(modele)
        textes = tuple(self.pp + a_indexer(c) for c in chunks); cle = (id(self.enc), textes)
        if cle not in _VECTEURS: _VECTEURS[cle] = self._encoder(list(textes))
        X = _VECTEURS[cle]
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

class Hybride:
    """Combine dense et BM25, qui cherchent chacun leurs « candidats » meilleurs chunks.
    rrf      : Reciprocal Rank Fusion, somme de 1 / (k_rrf + rang) ; n'utilise que les rangs
    ponderee : poids * score dense + (1 - poids) * score BM25, chaque score étant ramené entre 0 et 1"""
    def __init__(self, chunks, modele, fusion="rrf", k_rrf=60, poids=0.5, candidats=50, encodeur=None):
        if fusion not in ("rrf", "ponderee"): raise ValueError("fusion : « rrf » ou « ponderee »")
        self.chunks, self.fusion, self.k_rrf, self.poids, self.candidats = chunks, fusion, k_rrf, poids, candidats
        self.dense, self.bm25 = Dense(chunks, modele, encodeur), BM25(chunks)

    def chercher(self, question, k=5):
        total, n = {}, max(k, self.candidats)
        for methode, poids in ((self.dense, self.poids), (self.bm25, 1 - self.poids)):
            trouves = methode.chercher(question, n)
            if not trouves: continue
            bas, haut = trouves[-1]["score"], trouves[0]["score"]
            for p in trouves:
                if self.fusion == "rrf": x = 1 / (self.k_rrf + p["rang"])
                else: x = poids * ((p["score"] - bas) / (haut - bas) if haut > bas else 1.0)
                total[p["id"]] = total.get(p["id"], 0) + x
        ordre = sorted(total, key=lambda i: (-total[i], i))[:k]
        return [{**self.chunks[i], "score": total[i], "rang": r + 1} for r, i in enumerate(ordre)]

RETRIEVERS = {"dense": Dense, "bm25": BM25, "hybride": Hybride}
