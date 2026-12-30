"""Tests sans téléchargement de modèle : python -m tests.test_rag"""
import re, zlib, numpy as np
from src.pipeline import RAG, afficher
from src.generateur import citations, construire_prompt

def tok(t, **k): return {"offset_mapping": [m.span() for m in re.finditer(r"\w+|[^\w\s]", t)]}

class Enc:  # sac de mots haché : remplace le modèle d'embedding pendant le test
    def encode(self, textes, **k):
        X = np.zeros((len(textes), 4096), "float32")
        for i, t in enumerate(textes):
            for w in re.findall(r"\w{4,}", t.lower()): X[i, zlib.crc32(w.encode()) % 4096] += 1
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

r = RAG("configs/baseline.yaml", tok, Enc(), lambda s, p: ("Le plafond est de 10 % [Doc-1] [Doc-9].", len(p.split()), 9))
for d in r.docs.values():  # chaque texte est couvert en entier, positions exactes
    cs = [c for c in r.chunks if c["doc_id"] == d["doc_id"]]
    assert cs[0]["debut"] == 0 and cs[-1]["fin"] >= len(d["texte"].rstrip())
    assert all(b["debut"] < a["fin"] for a, b in zip(cs, cs[1:]))
    assert all(d["texte"][c["debut"]:c["fin"]] == c["texte"] for c in cs)
    assert {a["article"] for a in d["articles"]} == {x for c in cs for x in c["articles"]}
assert {(c["doc_id"], a) for c in r.chunks for a in c["articles_abroges"]} >= {("loi_41-05", "23"), ("loi_33-06", "53")}
ancien = next(c for c in r.chunks if c["doc_id"] == "arrete_2541-13_abroge")
assert "abrogé (remplacé par arrete_1665-26)" in construire_prompt("?", [ancien])
assert citations("a [Doc-1] b [Doc-7]", 5) == ([1], [7])
x = r.repondre("Quel est le plafond de liquidité détenue par un OPCVM ?")
assert len(x["passages"]) == 5 and x["citations"] == [1] and x["citations_invalides"] == [9]
afficher(x); print(len(r.chunks), "chunks. Tous les tests passent.")
