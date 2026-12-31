"""Compare des configurations sur le jeu d'évaluation (récupération seule, sans LLM) :
python -m src.evaluer configs/baseline.yaml configs/bm25.yaml"""
import json, os, subprocess, sys, time
from collections import defaultdict
from . import questions
from .metriques import evaluer_question, moyenne_ic
from .pipeline import RAG

COLONNES = ("Recall@1", "Recall@3", "Recall@5", "Recall@10", "MRR", "nDCG@5")

def evaluer(rag, qs, profondeur=10):
    """Une ligne par question. Les questions sans réponse n'ont pas de bon passage : elles sont exclues ici."""
    qs = [q for q in qs if q["sources"]]
    rag.retriever.chercher(qs[0]["question"], profondeur)  # mise en route, non mesurée
    lignes = []
    for q in qs:
        t = time.perf_counter(); passages = rag.retriever.chercher(q["question"], profondeur)
        latence = (time.perf_counter() - t) * 1000
        m, rang = evaluer_question(passages, q)
        lignes.append({"id": q["id"], "type": q["type"], "rang": rang, "latence_ms": latence, **m,
                       "passages": [{c: p[c] for c in ("rang", "score", "doc_id", "articles", "debut", "fin")} for p in passages]})
    return lignes

def resumer(lignes):
    r = {}
    for c in COLONNES: r[c] = dict(zip(("moyenne", "ic_bas", "ic_haut"), moyenne_ic([l[c] for l in lignes])))
    t = sorted(l["latence_ms"] for l in lignes)
    r["latence_ms"] = {"mediane": t[len(t) // 2], "p95": t[int(0.95 * (len(t) - 1))]}
    return r

def afficher(resultats):
    noms = list(resultats); n = len(resultats[noms[0]]["questions"])
    print(f"\nRÉCUPÉRATION, {n} questions : moyenne [intervalle de confiance à 95 %]")
    print(f"{'configuration':<18}" + "".join(f"{c:>19}" for c in ("Recall@5", "MRR", "nDCG@5")) + f"{'latence médiane':>18}")
    for nom in noms:
        r = resultats[nom]["resume"]
        print(f"{nom:<18}" + "".join(f"{r[c]['moyenne']:>7.2f} [{r[c]['ic_bas']:.2f}-{r[c]['ic_haut']:.2f}]" for c in ("Recall@5", "MRR", "nDCG@5"))
              + f"{r['latence_ms']['mediane']:>15.1f} ms")
    print("\nRecall@5 PAR TYPE" + " " * 9 + "".join(f"{nom:>12}" for nom in noms))
    par_type = {nom: defaultdict(list) for nom in noms}
    for nom in noms:
        for l in resultats[nom]["questions"]: par_type[nom][l["type"]].append(l["Recall@5"])
    for t, v in par_type[noms[0]].items():
        print(f"{t + f' ({len(v)})':<26}" + "".join(f"{sum(par_type[nom][t]) / len(v):>12.2f}" for nom in noms))

def principal(configs, chemin="data/evaluation/questions.xlsx"):
    resultats, qs = {}, None
    for c in configs:
        t = time.time(); rag = RAG(c); nom = rag.cfg["nom"]
        if nom in resultats: raise ValueError(f"deux configurations portent le nom « {nom} »")
        qs = qs or questions.charger(chemin, rag.docs)
        print(f"{nom} : {len(rag.chunks)} chunks, préparé en {time.time() - t:.0f} s", flush=True)
        lignes = evaluer(rag, qs)
        resultats[nom] = {"config": rag.cfg, "nb_chunks": len(rag.chunks), "resume": resumer(lignes), "questions": lignes}
    afficher(resultats)
    try: commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError): commit = ""
    os.makedirs("results", exist_ok=True)
    sortie = f"results/eval_{'_'.join(resultats)[:60]}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(sortie, "w", encoding="utf-8") as f:
        json.dump({"commit": commit, "configurations": resultats}, f, ensure_ascii=False, indent=1)
    print("\nEnregistré :", sortie)
    return sortie

if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    principal(sys.argv[1:])
