"""Tests sans téléchargement de modèle : python -m tests.test_rag"""
import re, zlib, yaml, numpy as np
from src import corpus
from src.chunkers import CHUNKERS
from src.pipeline import RAG, afficher
from src.retrievers import mots
from src.generateur import citations, construire_prompt

def tok(t, **k): return {"offset_mapping": [m.span() for m in re.finditer(r"\w+|[^\w\s]", t)]}

class Enc:  # sac de mots haché : remplace le modèle d'embedding pendant le test
    def encode(self, textes, **k):
        X = np.zeros((len(textes), 4096), "float32")
        for i, t in enumerate(textes):
            for w in re.findall(r"\w{4,}", t.lower()): X[i, zlib.crc32(w.encode()) % 4096] += 1
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

def decouper(variante): return CHUNKERS[variante.pop("type")](docs, tok, encodeur=Enc(), **variante)
docs = corpus.charger("data/corpus")
for v in yaml.safe_load(open("configs/decoupages.yaml", encoding="utf-8"))["variantes"]:  # tous les découpages
    taille, cs = v["chunker"]["taille"], decouper(dict(v["chunker"]))
    assert all(docs[c["doc_id"]]["texte"][c["debut"]:c["fin"]] == c["texte"] for c in cs)
    assert max(len(tok(c["texte"])["offset_mapping"]) for c in cs) <= taille
    for d in docs.values():  # aucun morceau de texte perdu
        ici, fin = [c for c in cs if c["doc_id"] == d["doc_id"]], 0
        for c in ici:
            assert not d["texte"][fin:c["debut"]].strip(); fin = c["fin"]
        assert not d["texte"][fin:].strip()
    if v["nom"] == "article_titre": assert "Loi n° 03-25 relative aux OPCVM, article 5" in {c["contexte"].strip() for c in cs}
    print(f"{v['nom']:<14} {len(cs)} chunks")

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
assert mots("Les liquidités de l’O.P.C.V.M. n° 1665-26") == ["liquidite", "opcvm", "1665-26"]
b = RAG("configs/bm25.yaml", tok, None, lambda s, p: ("", 0, 0))
assert [c["texte"] for c in b.chunks] == [c["texte"] for c in r.chunks]  # mêmes chunks : comparaison équitable
trouves = b.retriever.chercher("arrêté 1665-26 liquidité OPCVM", 5)
assert "arrete_1665-26" in [p["doc_id"] for p in trouves] and trouves[0]["score"] >= trouves[-1]["score"] > 0
assert b.retriever.chercher("zzzz", 5) == []
from src.retrievers import Hybride
h = Hybride(b.chunks, "test", encodeur=Enc(), candidats=10); q = "arrêté 1665-26 liquidité OPCVM"
rangs = [{p["id"]: p["rang"] for p in m.chercher(q, 10)} for m in (h.dense, h.bm25)]
attendu = {i: sum(1 / (60 + r[i]) for r in rangs if i in r) for i in {*rangs[0], *rangs[1]}}
res = h.chercher(q, 5)
assert len({p["id"] for p in res}) == 5 and [p["rang"] for p in res] == [1, 2, 3, 4, 5]
assert all(abs(p["score"] - attendu[p["id"]]) < 1e-12 for p in res) and abs(res[0]["score"] - max(attendu.values())) < 1e-12
for poids, seul in ((1.0, h.dense), (0.0, h.bm25)):  # aux extrêmes, on retrouve chaque méthode seule
    hp = Hybride(b.chunks, "test", fusion="ponderee", poids=poids, candidats=10, encodeur=Enc())
    assert hp.chercher(q, 1)[0]["id"] == seul.chercher(q, 1)[0]["id"]
from src.rerankers import AvecReranking
class Faux:  # note = nombre de mots de la question présents dans le passage
    def predict(self, paires, **k): self.n = len(paires); return [sum(m in mots(p) for m in mots(q)) for q, p in paires]
fx = Faux(); ar = AvecReranking(h, "test", candidats=8, cross_encoder=fx); av, ap = h.chercher(q, 12), ar.chercher(q, 12)
assert fx.n == 8 and {p["id"] for p in ap[:8]} == {p["id"] for p in av[:8]}  # seuls les candidats sont relus
assert [p["id"] for p in ap[8:]] == [p["id"] for p in av[8:]] and [p["rang"] for p in ap] == list(range(1, len(ap) + 1))
assert [p["score"] for p in ap[:8]] == sorted((p["score"] for p in ap[:8]), reverse=True)
assert all(av[p["rang_avant"] - 1]["id"] == p["id"] for p in ap)
assert len(ar.chercher(q, 5)) == 5 and AvecReranking(b.retriever, "test", cross_encoder=fx).chercher("zzzz", 5) == []
from src.rerankers import RerankingLLM
from src.requetes import AvecTransformation, nettoyer
def llm_fixe(texte): return lambda: lambda systeme, prompt, max_tokens=None: (texte, 0, 0)
assert nettoyer("Voici :\n1. « Quel délai ? »\n- 10 jours pour l'AMMC\n\nQuestion réécrite : Quel taux ?") == ["Quel délai ?", "10 jours pour l'AMMC", "Quel taux ?"]
ids = lambda ps: [p["id"] for p in ps]
t = AvecTransformation(h, llm_fixe("capital minimum SICAV"), "reformulation")
assert ids(t.chercher(q, 5)) == ids(h.chercher("capital minimum SICAV", 5)) and t.requetes == ["capital minimum SICAV"]
t = AvecTransformation(h, llm_fixe(f"1. {q}\n2. {q}"), "multi_requetes", candidats=10)
assert ids(t.chercher(q, 5)) == ids(h.chercher(q, 5)) and t.requetes == [q]  # variantes identiques : même résultat
t = AvecTransformation(h, llm_fixe("La liquidité\nest limitée."), "hyde"); assert len(t.chercher(q, 5)) == 5 and t.requetes == [q, "La liquidité est limitée."]
t = AvecTransformation(h, llm_fixe(""), "hyde"); assert ids(t.chercher(q, 5)) == ids(h.chercher(q, 5))  # LLM muet
av = ids(h.chercher(q, 10))
assert ids(RerankingLLM(h, llm_fixe("3, 1, 99, 3"), candidats=4).chercher(q, 6)) == [av[2], av[0], av[1], av[3], av[4], av[5]]
assert ids(RerankingLLM(h, llm_fixe("je ne sais pas"), candidats=4).chercher(q, 6)) == av[:6]
afficher(x); print(len(r.chunks), "chunks. Tous les tests passent.")
