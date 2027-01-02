"""Construction du prompt (cours p. 236-238) et génération."""
import re
from functools import lru_cache

ABSTENTION = "Je ne dispose pas de cette information dans les documents fournis."
SYSTEME = f"""Tu es un assistant spécialisé dans la réglementation marocaine des organismes de placement collectif.
Règles :
- Réponds en français, uniquement à partir du CONTEXTE fourni.
- Si le contexte ne contient pas l'information, réponds exactement : « {ABSTENTION} »
- Cite chaque affirmation par l'identifiant de son passage, par exemple [Doc-1].
- Un texte de statut « abrogé » n'est plus applicable : appuie-toi sur les textes en vigueur, sauf si la question porte sur l'ancien texte.
- Sois bref et précis."""

def construire_prompt(question, passages):
    blocs = []
    for n, p in enumerate(passages, 1):
        arts = ", ".join(p["articles"][:6]) or "-"
        statut = p["statut"]
        if p["remplace_par"]: statut += f" (remplacé par {p['remplace_par']})"
        if p["articles_abroges"]: statut += f", sauf articles abrogés : {', '.join(p['articles_abroges'])}"
        blocs.append(f"[Doc-{n}] {p['titre']} | articles : {arts} | statut : {statut}\n{p['texte']}")
    # la question est placée après les documents (cours p. 209)
    return "CONTEXTE :\n\n" + "\n\n".join(blocs) + f"\n\nQUESTION : {question}"

def citations(reponse, n_passages):
    """Renvoie les citations valides et celles qui ne correspondent à aucun passage fourni."""
    c = sorted({int(x) for x in re.findall(r"Doc-(\d+)", reponse)})
    return [x for x in c if 1 <= x <= n_passages], [x for x in c if not 1 <= x <= n_passages]

@lru_cache(maxsize=None)
def charger_llm(modele, max_tokens=400):
    """Chargé une seule fois, même s'il sert à plusieurs étapes ou à plusieurs configurations."""
    return LLMLocal(modele, max_tokens)

class LLMLocal:
    def __init__(self, modele, max_tokens=400):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(modele)
        gpu = torch.cuda.is_available()
        prec = torch.float16 if gpu else torch.float32
        try: self.llm = AutoModelForCausalLM.from_pretrained(modele, dtype=prec)
        except TypeError: self.llm = AutoModelForCausalLM.from_pretrained(modele, torch_dtype=prec)  # anciennes versions
        self.llm.to("cuda" if gpu else "cpu"); self.max_tokens = max_tokens

    def __call__(self, systeme, prompt, max_tokens=None):
        msgs = [{"role": "system", "content": systeme}, {"role": "user", "content": prompt}]
        texte = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        x = self.tok(texte, return_tensors="pt", add_special_tokens=False).to(self.llm.device)
        y = self.llm.generate(**x, max_new_tokens=max_tokens or self.max_tokens, do_sample=False,
                              temperature=None, top_p=None, top_k=None)
        n = x["input_ids"].shape[1]
        return self.tok.decode(y[0][n:], skip_special_tokens=True).strip(), n, int(y.shape[1] - n)
