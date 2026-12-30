# Corpus de domaine : réglementation marocaine des OPC

42 textes en français (OPCVM, FPCT, OPCI, OPCC) : 39 en vigueur et 3 abrogés. 235 pages sources.

## Contenu
- `textes/` : un fichier .txt par texte, sans en-têtes ni numéros de page.
- `articles.jsonl` : une ligne par article (ou préambule). `debut` et `fin` sont les positions en caractères dans `textes/<doc_id>.txt`.
- `metadonnees.csv` : type, fonds, dates, statut, texte remplaçant, pages sources, remarques.
- `scripts/construire_corpus.py` : reproduit le corpus à partir des PDF (`pip install pymupdf`).

## Utilisation
- Découper les fichiers de `textes/`, pas `articles.jsonl` : les 4 chunkings partent ainsi du même texte.
- Vérité de référence : (`doc_id`, `debut`, `fin`). Un chunk est pertinent s'il recouvre cette zone.
- `notes` contient les notes de l'AMMC, retirées du texte. Elles signalent souvent un renvoi au dahir abrogé.

## Sources et limites
- Textes en vigueur : recueil AMMC, novembre 2026 (documentaire ; seul le Bulletin officiel fait foi). `page_debut` = page du recueil.
- Textes abrogés : PDF fournis par le groupe. `page_debut` = page de ces PDF.
- « en vigueur » signifie : présent dans le recueil de novembre 2026. Exceptions : 13 articles marqués `abrogé` dans `articles.jsonl` (6 de la loi 41-05, 6 de la loi 33-06 et l'article II.2.30 de la circulaire). Deux textes contiennent des règles qui ne concordent plus avec la loi 03-25 : voir `remarque` dans `metadonnees.csv` (arrete_2898-94, circulaire_consolidee_livre_2).
- Exclus : annexes et formulaires de la circulaire 02/18, arrêtés sur les sukuk, annexes de la circulaire 02/19 (absentes du recueil).
- Dates non renseignées quand elles n'ont pas été vérifiées.
