"""Compare des configurations sur le jeu d'évaluation (récupération seule, sans LLM) :
python -m src.evaluer configs/baseline.yaml configs/bm25.yaml
Par défaut, seules les questions de réglage sont utilisées. Options :
--bm25  refait chaque configuration avec BM25 à la place du dense
--test  questions de test : seulement à la fin, une fois tous les choix faits"""
import json, os, subprocess, sys, time, yaml
from collections import defaultdict
from . import questions
from .metriques import difference_ic, evaluer_question, moyenne_ic
from .pipeline import RAG

COLONNES = ("Recall@1", "Recall@3", "Recall@5", "Recall@10", "MRR", "nDCG@5")

def lire_configs(chemins, bm25=False):
    """Un fichier contient une configuration, ou une partie « commun » et une liste de « variantes »."""
    res = []
    for c in chemins:
        cfg = yaml.safe_load(open(c, encoding="utf-8"))
        res += [{**cfg["commun"], **v} for v in cfg["variantes"]] if "variantes" in cfg else [cfg]
    if bm25:  # mêmes chunks, comptés avec le tokenizer du modèle dense
        res = [{**c, "nom": c["nom"] + "+bm25", "chunker": {"tokenizer": c["retriever"]["modele"], **c["chunker"]},
                "retriever": {"type": "bm25", "top_k": c["retriever"]["top_k"]}}
               for c in res if c["retriever"]["type"] == "dense"]
    return res

def evaluer(rag, qs, profondeur=10):
    """Une ligne par question. Les questions sans réponse n'ont pas de bon passage : elles sont exclues ici."""
    qs = [q for q in qs if q["sources"]]
    rag.retriever.chercher(qs[0]["question"], profondeur)  # mise en route, non mesurée
    lignes = []
    for q in qs:
        t = time.perf_counter(); passages = rag.retriever.chercher(q["question"], profondeur)
        latence = (time.perf_counter() - t) * 1000
        m, rang = evaluer_question(passages, q)
        tokens = sum(len(rag.tokenizer(p["texte"], return_offsets_mapping=True, add_special_tokens=False, truncation=False,
                                       verbose=False)["offset_mapping"]) for p in passages[:5])
        lignes.append({"id": q["id"], "type": q["type"], "rang": rang, "latence_ms": latence, "tokens_top5": tokens, **m,
                       **({"requetes": rag.transformation.requetes} if rag.transformation else {}),
                       "passages": [{c: p[c] for c in ("rang", "score", "doc_id", "articles", "debut", "fin")} for p in passages]})
    return lignes

def resumer(lignes):
    r = {}
    for c in COLONNES: r[c] = dict(zip(("moyenne", "ic_bas", "ic_haut"), moyenne_ic([l[c] for l in lignes])))
    t = sorted(l["latence_ms"] for l in lignes)
    r["latence_ms"] = {"mediane": t[len(t) // 2], "p95": t[int(0.95 * (len(t) - 1))]}
    r["tokens_top5"] = sum(l["tokens_top5"] for l in lignes) / len(lignes)
    return r

def afficher(resultats):
    noms = list(resultats); n = len(resultats[noms[0]]["questions"])
    print(f"\nRÉCUPÉRATION, {n} questions : moyenne [intervalle de confiance à 95 %]")
    print(f"{'configuration':<18}" + "".join(f"{c:>19}" for c in ("Recall@5", "MRR", "nDCG@5")) + f"{'latence':>12}{'tokens (5 passages)':>21}")
    for nom in noms:
        r = resultats[nom]["resume"]
        print(f"{nom:<18}" + "".join(f"{r[c]['moyenne']:>7.2f} [{r[c]['ic_bas']:.2f}-{r[c]['ic_haut']:.2f}]" for c in ("Recall@5", "MRR", "nDCG@5"))
              + f"{r['latence_ms']['mediane']:>9.1f} ms{r['tokens_top5']:>21.0f}")
    if len(noms) > 1:
        print(f"\nÉCART AVEC {noms[0]}, question par question (si l'intervalle contient 0 : pas de différence démontrée)")
        for nom in noms[1:]:
            print(f"{nom:<18}", end="")
            for c in ("Recall@5", "MRR", "nDCG@5"):
                d = difference_ic(*([l[c] for l in resultats[x]["questions"]] for x in (noms[0], nom)))
                print(f"   {c} {d[0]:+.2f} [{d[1]:+.2f} ; {d[2]:+.2f}]", end="")
            print()
    print("\nRecall@5 PAR TYPE" + " " * 9 + "".join(f"{nom[:19]:>20}" for nom in noms))
    par_type = {nom: defaultdict(list) for nom in noms}
    for nom in noms:
        for l in resultats[nom]["questions"]: par_type[nom][l["type"]].append(l["Recall@5"])
    for t, v in par_type[noms[0]].items():
        print(f"{t + f' ({len(v)})':<26}" + "".join(f"{sum(par_type[nom][t]) / len(v):>20.2f}" for nom in noms))

def principal(configs, chemin="data/evaluation/questions.xlsx", groupe="reglage", bm25=False):
    """configs : chemins de fichiers YAML, ou configurations déjà lues."""
    resultats, qs = {}, None
    for c in [x for c in configs for x in ([c] if isinstance(c, dict) else lire_configs([c], bm25))]:
        t = time.time(); rag = RAG(c); nom = rag.cfg["nom"]
        if nom in resultats: raise ValueError(f"deux configurations portent le nom « {nom} »")
        qs = qs or questions.charger(chemin, rag.docs, groupe)
        print(f"{nom} : {len(rag.chunks)} chunks, préparé en {time.time() - t:.0f} s", flush=True)
        lignes = evaluer(rag, qs)
        resultats[nom] = {"config": rag.cfg, "nb_chunks": len(rag.chunks), "resume": resumer(lignes), "questions": lignes}
    print(f"\nQuestions utilisées : {groupe or 'toutes'}")
    afficher(resultats)
    try: commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError): commit = ""
    os.makedirs("results", exist_ok=True)
    sortie = f"results/eval_{groupe or 'toutes'}_{'_'.join(resultats)[:50]}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(sortie, "w", encoding="utf-8") as f:
        json.dump({"commit": commit, "groupe": groupe or "toutes", "configurations": resultats}, f, ensure_ascii=False, indent=1)
    print("\nEnregistré :", sortie)
    return sortie

if __name__ == "__main__":
    chemins = [a for a in sys.argv[1:] if not a.startswith("--")]; options = set(sys.argv[1:]) - set(chemins)
    if not chemins or options - {"--bm25", "--test"}: sys.exit(__doc__)
    principal(chemins, groupe="test" if "--test" in options else "reglage", bm25="--bm25" in options)
