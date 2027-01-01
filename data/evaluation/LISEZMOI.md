# Jeu d'évaluation

`questions.xlsx` : une ligne par question (feuille `questions`), avec un guide et l'avancement (feuille `guide`). Les questions ont été rédigées avec l'aide d'un LLM (Claude) à partir du corpus, puis relues par le groupe.

## Colonnes
| Colonne | Contenu |
|---|---|
| `type` | `factuelle`, `paraphrasee`, `termes_exacts`, `multi_sauts`, `sans_reponse`, `contradictoire` ou `distracteur` |
| `question`, `reponse` | Question et réponse de référence |
| `doc_1`, `article_1`, `phrase_1` | Texte, article et phrase exacte qui contient la réponse |
| `doc_2`, `article_2`, `phrase_2` | Deuxième source. Pour `multi_sauts`, les deux sont nécessaires ; sinon, une seule suffit |
| `piege` | Texte proche ou dépassé qui donne une autre réponse |
| `verifie_par`, `avis`, `commentaire` | À remplir pendant la relecture |
| `groupe` | `reglage` (pour choisir les méthodes) ou `test` (résultat final seulement). Tiré au hasard dans chaque type : 30 % / 70 % pour les lots 1 et 2, 50 % / 50 % pour le lot 3, afin d'avoir assez de questions de réglage. Total : 58 / 97. **Ne plus modifier** |

## Relire une question
1. La question est-elle claire et naturelle ? Se comprend-elle sans voir le texte ?
2. Ouvrir `data/corpus/textes/<doc_1>.txt`, aller à l'article : la réponse est-elle exacte et complète ?
3. Existe-t-il une autre réponse possible ailleurs dans le corpus (autre texte, exception) ?
4. Pour `sans_reponse` : chercher les mots clés dans `data/corpus/textes/` pour vérifier que la réponse est vraiment absente.
5. Mettre son prénom dans `verifie_par`, et `ok`, `corriger` ou `supprimer` dans `avis`. Expliquer dans `commentaire`.

Ne pas modifier `phrase_1` ni `phrase_2` : elles doivent rester identiques au corpus.
Après la relecture : `python -m tests.test_questions`.

## Bilan des relectures
| Lot | Questions | `ok` | `corriger` | `supprimer` | Corrections appliquées |
|---|---|---|---|---|---|
| 1 | Q001 à Q035 | 33 | 2 | 0 | Q003 (réponse incomplète), Q027 (point de départ du délai) |
| 2 | Q036 à Q095 | 59 | 1 | 0 | Q071 (exceptions ajoutées), Q041 et Q069 (questions précisées), Q089 (commentaire) |
| 3 | Q096 à Q155 | | | | **Non relu à la main** (`verifie_par` = Claude). Contrôle automatique : phrase source unique dans le corpus, recherche d'autres réponses possibles |
