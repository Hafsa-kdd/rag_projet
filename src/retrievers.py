"""Récupération dense : embeddings + index FAISS exact (produit scalaire = cosinus car vecteurs normalisés)."""
import faiss, numpy as np

class Dense:
    def __init__(self, chunks, modele, encodeur=None):
        if encodeur is None:
            from sentence_transformers import SentenceTransformer
            encodeur = SentenceTransformer(modele)
        self.enc, self.chunks = encodeur, chunks
        # les modèles E5 exigent les préfixes « query: » et « passage: »
        e5 = "e5" in modele.lower()
        self.pq, self.pp = ("query: ", "passage: ") if e5 else ("", "")
        X = self._encoder([self.pp + c["texte"] for c in chunks])
        self.index = faiss.IndexFlatIP(X.shape[1]); self.index.add(X)

    def _encoder(self, textes):
        return np.asarray(self.enc.encode(textes, normalize_embeddings=True, batch_size=32), dtype="float32")

    def chercher(self, question, k=5):
        s, i = self.index.search(self._encoder([self.pq + question]), k)
        return [{**self.chunks[j], "score": float(x), "rang": r + 1}
                for r, (x, j) in enumerate(zip(s[0], i[0])) if j >= 0]

RETRIEVERS = {"dense": Dense}
