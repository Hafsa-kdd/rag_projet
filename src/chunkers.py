"""Découpage. Chaque chunk garde sa position (debut, fin) dans le document source :
c'est ce qui permettra de comparer plusieurs découpages avec les mêmes questions annotées."""

def _chunk(doc, debut, fin):
    arts = [a["article"] for a in doc["articles"] if a["debut"] < fin and debut < a["fin"]]
    # articles abrogés à l'intérieur d'un texte encore en vigueur (13 cas dans le corpus)
    abroges = [a["article"] for a in doc["articles"]
               if a["debut"] < fin and debut < a["fin"] and a["statut"] == "abrogé"] if doc["statut"] != "abrogé" else []
    return {"doc_id": doc["doc_id"], "titre": doc["titre"], "statut": doc["statut"],
            "remplace_par": doc["remplace_par"], "articles": arts, "articles_abroges": abroges,
            "debut": debut, "fin": fin, "texte": doc["texte"][debut:fin]}

def fixe(docs, tokenizer, taille=400, chevauchement=50):
    """Taille fixe avec chevauchement (cours p. 220)."""
    if not 0 <= chevauchement < taille:
        raise ValueError("le chevauchement doit être inférieur à la taille")
    chunks = []
    for doc in docs.values():
        pos = tokenizer(doc["texte"], return_offsets_mapping=True, add_special_tokens=False,
                        truncation=False, verbose=False)["offset_mapping"]
        i = 0
        while i < len(pos):
            bloc = pos[i:i + taille]
            chunks.append(_chunk(doc, bloc[0][0], bloc[-1][1]))
            if i + taille >= len(pos): break
            i += taille - chevauchement
    for n, c in enumerate(chunks): c["id"] = n
    return chunks

CHUNKERS = {"fixe": fixe}
