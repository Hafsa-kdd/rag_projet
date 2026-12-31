# Projet RAG : réglementation marocaine des OPC

## Installer (VS Code)
```
git clone https://github.com/Hafsa-kdd/rag_projet.git
cd rag_projet
pip install faiss-cpu numpy pyyaml openpyxl
python -m tests.test_rag
```
Ces quatre paquets suffisent pour les tests. Pour exécuter les vrais modèles : `pip install -r requirements.txt`.

## Exécuter avec un GPU (Colab)
1. Dans Colab : *Fichier* → *Ouvrir le notebook* → *GitHub* → `Hafsa-kdd/rag_projet` → `notebooks/01_rag_minimal.ipynb`.
2. *Exécution* → *Modifier le type d'exécution* → **GPU T4**, puis exécuter les cellules.
3. Mettre le fichier de résultats téléchargé dans `results/` et l'envoyer sur GitHub.

## Travailler à plusieurs
1. `git switch main`, puis `git pull` : partir de la dernière version.
2. `git switch -c nom-de-la-tache` : créer sa branche.
3. Modifier le code, puis relancer `python -m tests.test_rag`.
4. `git add .`, `git commit -m "Ce que j'ai fait"`, puis `git push -u origin nom-de-la-tache`.
5. Sur GitHub : *Compare & pull request*, relecture par un autre membre, puis *Merge*.

Une nouvelle expérience = un nouveau fichier dans `configs/`. Ne pas modifier `baseline.yaml`.
Ne jamais mettre de mot de passe ni de clé d'API dans le code.

## Fichiers

| Fichier | Rôle |
|---|---|
| `configs/baseline.yaml` | Réglages de la baseline (dense) |
| `configs/bm25.yaml` | Mêmes réglages, avec BM25 |
| `src/corpus.py` | Charge les textes, métadonnées et positions d'articles |
| `src/chunkers.py` | Découpage (taille fixe pour l'instant) |
| `src/retrievers.py` | Récupération dense (FAISS) et lexicale (BM25) |
| `src/generateur.py` | Prompt, LLM, contrôle des citations |
| `src/pipeline.py` | Assemble le tout et mesure les latences |
| `notebooks/02_bm25_vs_dense.ipynb` | Compare les deux récupérations sur quelques questions |
| `src/questions.py` | Lit les questions d'évaluation et retrouve leur source dans le corpus |
| `data/evaluation/questions.xlsx` | Questions, réponses et passages sources (voir le `LISEZMOI.md` du dossier) |
| `src/metriques.py` | Recall@k, MRR, nDCG@k et intervalles de confiance |
| `src/evaluer.py` | Compare des configurations : `python -m src.evaluer configs/baseline.yaml configs/bm25.yaml` |
| `notebooks/03_evaluation.ipynb` | La même comparaison, dans Colab |
| `tests/test_metriques.py` | Vérifie les métriques sur des cas calculés à la main |
| `tests/test_questions.py` | Vérifie les questions : `python -m tests.test_questions` |
| `tests/test_rag.py` | Tests sans modèle : `python -m tests.test_rag` |

Les modèles de la baseline sont des points de départ : à confirmer avec le classement MTEB.
