"""Transformation de la question par le LLM, avant la recherche.
reformulation  : la question est réécrite avec le vocabulaire des textes ; on cherche avec la version réécrite
multi_requetes : on cherche avec la question et plusieurs variantes, puis on fusionne les listes (RRF)
hyde           : le LLM imagine un passage qui répondrait ; on cherche avec la question et ce passage, puis on fusionne"""
import re

DOMAINE = """Domaine : réglementation marocaine des fonds d'investissement. Sigles : OPCVM (valeurs mobilières), SICAV, FCP, \
OPCI (immobilier), OPCC (capital-investissement), FPCT (titrisation), AMMC (autorité de contrôle).
Garde les sigles, les numéros de textes et les numéros d'articles de la question. N'invente pas de numéro."""
CONSIGNES = {
    "reformulation": DOMAINE + "\nRéécris la question avec le vocabulaire précis d'un texte de loi, sans changer son sens. Ne réponds pas à la question : écris seulement la question réécrite, sur une ligne, terminée par un point d'interrogation.",
    "multi_requetes": DOMAINE + "\nÉcris {n} autres formulations de la question, avec des mots différents et le même sens. Ne réponds pas à la question : écris seulement des questions, en français, une par ligne, sans commentaire.",
    "hyde": DOMAINE + "\nÉcris un court passage de loi (2 ou 3 phrases) qui répondrait à la question. Réponds par ce passage seulement."}

def nettoyer(texte):
    """Lignes non vides, sans puce, numéro, étiquette ni guillemets."""
    res = []
    for l in texte.splitlines():
        l = re.sub(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+", "", l).strip().strip("«»\"* ").strip()
        l = re.sub(r"^(?:question réécrite|question|reformulation|formulation)\s*\d*\s*:\s*", "", l, flags=re.I).strip("«»\" ")
        if l and not l.endswith(":"): res.append(l)
    return res

class AvecTransformation:
    """Même interface que les méthodes de recherche : chercher(question, k)."""
    def __init__(self, retriever, obtenir_llm, type, n=3, candidats=50, k_rrf=60, max_tokens=160):
        if type not in CONSIGNES: raise ValueError(f"transformation inconnue : {type}")
        self.retriever, self.obtenir_llm, self.type, self.n = retriever, obtenir_llm, type, n
        self.candidats, self.k_rrf, self.max_tokens, self.requetes = candidats, k_rrf, max_tokens, []

    def transformer(self, question):
        sortie = self.obtenir_llm()(CONSIGNES[self.type].format(n=self.n), f"QUESTION : {question}", max_tokens=self.max_tokens)[0]
        lignes = nettoyer(sortie)
        if not lignes: return [question]  # réponse inutilisable : on garde la question d'origine
        if self.type == "reformulation": return lignes[:1]
        if self.type == "multi_requetes": return list(dict.fromkeys([question] + lignes[:self.n]))
        return [question, " ".join(lignes)]

    def chercher(self, question, k=5):
        self.requetes = self.transformer(question)
        if len(self.requetes) == 1: return self.retriever.chercher(self.requetes[0], k)
        total, passages = {}, {}
        for r in self.requetes:
            for p in self.retriever.chercher(r, max(k, self.candidats)):
                total[p["id"]] = total.get(p["id"], 0) + 1 / (self.k_rrf + p["rang"]); passages[p["id"]] = p
        ordre = sorted(total, key=lambda i: (-total[i], i))[:k]
        return [{**passages[i], "score": total[i], "rang": r + 1} for r, i in enumerate(ordre)]
