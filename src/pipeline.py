"""Assemble les composants à partir d'un fichier YAML."""
import time, yaml
from . import corpus
from .chunkers import CHUNKERS
from .retrievers import RETRIEVERS
from .rerankers import AvecReranking, RerankingLLM
from .requetes import AvecTransformation
from .generateur import ABSTENTION, SYSTEME, charger_llm, citations, construire_prompt

class RAG:
    def __init__(self, config, tokenizer=None, encodeur=None, llm=None):
        self.cfg = config if isinstance(config, dict) else yaml.safe_load(open(config, encoding="utf-8"))
        ch, re_, ge = dict(self.cfg["chunker"]), dict(self.cfg["retriever"]), dict(self.cfg["generateur"])
        # le découpage compte en tokens du modèle d'embedding ; BM25 n'en a pas, il faut donc l'indiquer dans « chunker »
        nom_tokenizer = ch.pop("tokenizer", None) or re_["modele"]
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(nom_tokenizer)
        self.tokenizer = tokenizer
        self.docs = corpus.charger(self.cfg["corpus"])
        self.chunks = CHUNKERS[ch.pop("type")](self.docs, tokenizer, encodeur=encodeur, **ch)
        self.top_k = re_.pop("top_k")
        self.retriever = RETRIEVERS[re_.pop("type")](self.chunks, encodeur=encodeur, **re_)
        self._llm, self._ge, self.transformation = llm, ge, None
        # question -> transformation -> recherche -> reranking (toujours avec la question d'origine)
        if self.cfg.get("requete"):
            self.retriever = self.transformation = AvecTransformation(self.retriever, self.obtenir_llm, **self.cfg["requete"])
        if self.cfg.get("reranker"):
            rr = dict(self.cfg["reranker"])
            if rr.pop("type", "cross_encoder") == "llm": self.retriever = RerankingLLM(self.retriever, self.obtenir_llm, **rr)
            else: self.retriever = AvecReranking(self.retriever, **rr)

    def obtenir_llm(self):
        if self._llm is None: self._llm = charger_llm(**self._ge)
        return self._llm

    def repondre(self, question):
        self.obtenir_llm(); t0 = time.perf_counter(); passages = self.retriever.chercher(question, self.top_k)
        t1 = time.perf_counter()
        rep, entree, sortie = self._llm(SYSTEME, construire_prompt(question, passages))
        t2 = time.perf_counter(); ok, faux = citations(rep, len(passages))
        return {"question": question, "reponse": rep, "passages": passages, "citations": ok,
                "citations_invalides": faux, "abstention": ABSTENTION.lower()[:40] in rep.lower(),
                "latence_recuperation_s": round(t1 - t0, 3), "latence_generation_s": round(t2 - t1, 3),
                "tokens_entree": entree, "tokens_sortie": sortie}

def afficher(r):
    print("QUESTION :", r["question"], "\n\nRÉPONSE :", r["reponse"], "\n\nPASSAGES RÉCUPÉRÉS :")
    for n, p in enumerate(r["passages"], 1):
        print(f"  [Doc-{n}] {p['score']:.3f} | {p['statut']:<10} | {p['titre'][:70]} | art. {', '.join(p['articles'][:4])}")
    print(f"\nLatence : récupération {r['latence_recuperation_s']} s, génération {r['latence_generation_s']} s"
          f" | tokens : {r['tokens_entree']} + {r['tokens_sortie']}")
    if r["citations_invalides"]: print("Attention, citations inexistantes :", r["citations_invalides"])
