"""Découpage. Chaque chunk garde sa position (debut, fin) dans le document source :
c'est ce qui permet de comparer plusieurs découpages avec les mêmes questions annotées.

fixe       : blocs de taille fixe, avec chevauchement
recursif   : suit la structure (articles, puis lignes, puis phrases) et remplit chaque chunk jusqu'à la taille maximale
article    : un chunk par article ; un article trop long est coupé aux lignes ou aux phrases
semantique : coupe là où le sens change entre deux phrases voisines
Option « contexte » : ajoute en tête du chunk le titre du texte et les numéros d'articles, pour la recherche seulement."""
import re
from bisect import bisect_left

def _chunk(doc, debut, fin):
    arts = [a["article"] for a in doc["articles"] if a["debut"] < fin and debut < a["fin"]]
    # articles abrogés à l'intérieur d'un texte encore en vigueur (13 cas dans le corpus)
    abroges = [a["article"] for a in doc["articles"]
               if a["debut"] < fin and debut < a["fin"] and a["statut"] == "abrogé"] if doc["statut"] != "abrogé" else []
    return {"doc_id": doc["doc_id"], "titre": doc["titre"], "statut": doc["statut"],
            "remplace_par": doc["remplace_par"], "articles": arts, "articles_abroges": abroges,
            "debut": debut, "fin": fin, "texte": doc["texte"][debut:fin]}

def _finir(chunks, contexte):
    for n, c in enumerate(chunks):
        c["id"] = n
        if contexte:
            c["contexte"] = c["titre"] + (f", article {', '.join(c['articles'][:6])}" if c["articles"] else "") + "\n"
    return chunks

def _positions(doc, tokenizer):
    return tokenizer(doc["texte"], return_offsets_mapping=True, add_special_tokens=False,
                     truncation=False, verbose=False)["offset_mapping"]

def _verifier(taille, chevauchement=0):
    if not 0 <= chevauchement < taille: raise ValueError("le chevauchement doit être inférieur à la taille")

def fixe(docs, tokenizer, taille=400, chevauchement=50, contexte=False, encodeur=None):
    """Taille fixe avec chevauchement (cours p. 220)."""
    _verifier(taille, chevauchement)
    chunks = []
    for doc in docs.values():
        pos, i = _positions(doc, tokenizer), 0
        while i < len(pos):
            bloc = pos[i:i + taille]
            chunks.append(_chunk(doc, bloc[0][0], bloc[-1][1]))
            if i + taille >= len(pos): break
            i += taille - chevauchement
    return _finir(chunks, contexte)

# du plus grand au plus petit : ligne, puis phrase, puis mot (en dernier recours)
SEPARATEURS = (r"\n+", r"(?<=[.;:])\s+", r"\s+")

class _Compteur:
    """Nombre de tokens entre deux positions, sans relancer le tokenizer."""
    def __init__(self, doc, tokenizer): self.debuts = [a for a, b in _positions(doc, tokenizer) if b > a]
    def __call__(self, debut, fin): return bisect_left(self.debuts, fin) - bisect_left(self.debuts, debut)

def _couper(texte, debut, fin, motif):
    """Morceaux contigus de texte[debut:fin] ; le séparateur reste à la fin du morceau précédent."""
    bornes = [debut] + [m.end() for m in re.finditer(motif, texte[:fin]) if debut < m.end() < fin] + [fin]
    return list(zip(bornes, bornes[1:]))

def _remplir(morceaux, taille, nb):
    """Regroupe des morceaux voisins tant que la taille maximale n'est pas dépassée."""
    res = []
    for d, f in morceaux:
        if res and nb(res[-1][0], f) <= taille: res[-1] = (res[-1][0], f)
        else: res.append((d, f))
    return res

def _reduire(texte, debut, fin, taille, nb, niveau=0):
    """Coupe un morceau trop long au plus grand séparateur possible."""
    if nb(debut, fin) <= taille or niveau == len(SEPARATEURS): return [(debut, fin)]
    petits = [x for d, f in _couper(texte, debut, fin, SEPARATEURS[niveau])
              for x in _reduire(texte, d, f, taille, nb, niveau + 1)]
    return _remplir(petits, taille, nb)

def _articles(doc):
    """Le texte entier, coupé au début de chaque article (préambule et annexes compris)."""
    bornes = sorted({0, len(doc["texte"])} | {a["debut"] for a in doc["articles"]} | {a["fin"] for a in doc["articles"]})
    return [(d, f) for d, f in zip(bornes, bornes[1:]) if doc["texte"][d:f].strip()]

def _structure(docs, tokenizer, taille, contexte, fusion):
    _verifier(taille); chunks = []
    for doc in docs.values():
        nb = _Compteur(doc, tokenizer)
        m = [x for d, f in _articles(doc) for x in _reduire(doc["texte"], d, f, taille, nb)]
        chunks += [_chunk(doc, d, f) for d, f in (_remplir(m, taille, nb) if fusion else m)]
    return _finir(chunks, contexte)

def recursif(docs, tokenizer, taille=400, contexte=False, encodeur=None):
    return _structure(docs, tokenizer, taille, contexte, fusion=True)

def article(docs, tokenizer, taille=400, contexte=False, encodeur=None):
    return _structure(docs, tokenizer, taille, contexte, fusion=False)

def semantique(docs, tokenizer, taille=400, centile=80, minimum=60, contexte=False, encodeur=None, modele=None):
    """Compare chaque phrase à la suivante. Dans chaque texte, on coupe aux changements de sens les plus forts
    (distance au-dessus du centile), sans faire de chunk plus petit que « minimum » ni plus grand que « taille »."""
    import numpy as np
    _verifier(taille)
    if encodeur is None:
        from sentence_transformers import SentenceTransformer
        encodeur = SentenceTransformer(modele)
    prefixe, chunks = "passage: " if "e5" in (modele or "").lower() else "", []
    for doc in docs.values():
        nb, t = _Compteur(doc, tokenizer), doc["texte"]
        ph = _remplir([x for d, f in _couper(t, 0, len(t), r"(?<=[.;:])\s+") for x in _reduire(t, d, f, taille, nb)], 25, nb)
        X = np.asarray(encodeur.encode([prefixe + t[d:f] for d, f in ph], normalize_embeddings=True, batch_size=32))
        distance = 1 - (X[:-1] * X[1:]).sum(1)
        seuil = np.percentile(distance, centile) if len(distance) else 0
        debut, precedent = ph[0]
        for (d, f), x in zip(ph[1:], distance):
            if nb(debut, f) > taille or (x >= seuil and nb(debut, precedent) >= minimum):
                chunks.append(_chunk(doc, debut, precedent)); debut = d
            precedent = f
        chunks.append(_chunk(doc, debut, precedent))
    return _finir(chunks, contexte)

CHUNKERS = {"fixe": fixe, "recursif": recursif, "article": article, "semantique": semantique}
