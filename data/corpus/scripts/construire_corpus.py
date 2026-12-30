"""Construit le corpus OPC propre à partir du recueil AMMC (nov. 2026) et des 3 textes abrogés.
Usage : python construire_corpus.py RECUEIL.pdf DOSSIER_PDF_ANCIENS DOSSIER_SORTIE
Sorties : textes/*.txt, articles.jsonl, metadonnees.csv
"""
import sys, re, json, csv, pathlib
import pymupdf

RECUEIL, ANCIENS, OUT = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
SRC = "Recueil AMMC, novembre 2026"
# id, titre, type_texte, type_fonds, date_signature, première page, dernière page
DOCS = [
 ("loi_03-25","Loi n° 03-25 relative aux OPCVM","loi","OPCVM","2025-11-14",176,207),
 ("decret_2-25-1062","Décret n° 2-25-1062 pris pour l'application de la loi n° 03-25","décret","OPCVM","2026-04-02",502,502),
 ("arrete_1665-26","Arrêté n° 1665-26 : composition de l'actif et règles prudentielles des OPCVM","arrêté","OPCVM","2026-07-29",537,538),
 ("arrete_1666-26","Arrêté n° 1666-26 pris en application de l'article 97 de la loi n° 03-25","arrêté","OPCVM","2026-07-29",539,539),
 ("arrete_1670-07","Arrêté n° 1670-07 : classification des OPCVM","arrêté","OPCVM","2007-08-24",533,534),
 ("arrete_1938-04","Arrêté n° 1938-04 : commission annuelle due par les OPCVM à l'AMMC","arrêté","OPCVM","2004-11-04",535,535),
 ("arrete_2304-95","Arrêté n° 2304-95 : évaluation des valeurs des OPCVM","arrêté","OPCVM","1995-09-13",536,536),
 ("arrete_2898-94","Arrêté n° 2898-94 : capital minimum des établissements de gestion de FCP","arrêté","OPCVM","1994-10-24",540,540),
 ("arrete_1872-04","Arrêté n° 1872-04 : frais de gestion maximum des OPCVM","arrêté","OPCVM","2004-10-25",541,541),
 ("arrete_2897-94","Arrêté n° 2897-94 : informations des rapports annuel et semestriel","arrêté","OPCVM","1994-10-24",542,542),
 ("arrete_95-16","Arrêté n° 95-16 : règles comptables des OPCVM","arrêté","OPCVM","2016-01-04",543,543),
 ("loi_33-06","Loi n° 33-06 relative à la titrisation des actifs (version consolidée)","loi","FPCT","2008-10-20",208,235),
 ("decret_2-08-530","Décret n° 2-08-530 pris pour l'application de la loi n° 33-06","décret","FPCT","2010-06-30",482,484),
 ("arrete_1786-20","Arrêté n° 1786-20 : garantie du risque de financement par un FPCT","arrêté","FPCT","2020-07-13",544,545),
 ("arrete_897-22","Arrêté n° 897-22 : octroi de financement par un FPCT","arrêté","FPCT","2022-03-22",546,548),
 ("arrete_2562-10","Arrêté n° 2562-10 : capital minimum des établissements gestionnaires de FPCT","arrêté","FPCT","2010-09-06",549,549),
 ("arrete_2563-10","Arrêté n° 2563-10 : organismes pouvant garantir les FPCT","arrêté","FPCT","2010-09-06",550,550),
 ("arrete_2564-10","Arrêté n° 2564-10 : plafond des emprunts d'espèces des FPCT","arrêté","FPCT","2010-09-06",551,551),
 ("arrete_2565-10","Arrêté n° 2565-10 : journaux d'annonces légales pour les FPCT","arrêté","FPCT","2010-09-06",552,552),
 ("arrete_2566-10","Arrêté n° 2566-10 : commission annuelle des FPCT","arrêté","FPCT","2010-09-06",553,553),
 ("arrete_832-14","Arrêté n° 832-14 : cession des actifs éligibles par un FPCT","arrêté","FPCT","2014-08-04",554,554),
 ("arrete_2173-18","Arrêté n° 2173-18 : documents relatifs aux actifs éligibles cédés","arrêté","FPCT","2018-07-04",564,564),
 ("arrete_97-16","Arrêté n° 97-16 : règles comptables de titrisation chez l'initiateur","arrêté","FPCT","2016-01-04",565,565),
 ("circulaire_03-18","Circulaire AMMC n° 03/18 : document de synthèse des FPCT","circulaire","FPCT","2018-08-02",744,746),
 ("loi_70-14","Loi n° 70-14 relative aux OPCI","loi","OPCI","2016-08-25",236,256),
 ("decret_2-17-420","Décret n° 2-17-420 pris en application de la loi n° 70-14","décret","OPCI","2018-04-26",485,486),
 ("decret_2-18-32","Décret n° 2-18-32 : articles 31 et 33 de la loi n° 70-14","décret","OPCI","2018-04-26",487,489),
 ("arrete_2305-18","Arrêté n° 2305-18 pris en application de la loi n° 70-14","arrêté","OPCI","2018-08-27",566,567),
 ("arrete_283-24","Arrêté n° 283-24 : rapport annuel des évaluateurs immobiliers","arrêté","OPCI","2024-02-01",599,599),
 ("circulaire_02-18","Circulaire AMMC n° 02/18 relative aux sociétés de gestion d'OPCI (articles)","circulaire","OPCI","2019-04-09",700,714),
 ("circulaire_02-19","Circulaire AMMC n° 02/19 relative aux OPCI (articles)","circulaire","OPCI","",778,785),
 ("loi_41-05","Loi n° 41-05 relative aux OPCC (version consolidée)","loi","OPCC","",257,277),
 ("decret_2-07-1300","Décret n° 2-07-1300 pris pour l'application de la loi n° 41-05","décret","OPCC","2009-05-28",490,490),
 ("arrete_96-16","Arrêté n° 96-16 : règles comptables des OPCC","arrêté","OPCC","2016-01-04",568,568),
 ("arrete_2924-17","Arrêté n° 2924-17 pris pour l'application de la loi n° 41-05","arrêté","OPCC","2017-10-24",569,570),
 ("arrete_129-19","Arrêté n° 129-19 : fonds propres des sociétés de gestion d'OPCC","arrêté","OPCC","2019-01-24",571,571),
 ("arrete_130-19","Arrêté n° 130-19 : commission due par les OPCC à l'AMMC","arrêté","OPCC","2019-01-24",572,572),
 ("circulaire_01-19","Circulaire AMMC n° 01/19 : agrément des sociétés de gestion d'OPCC et de FPCT","circulaire","OPCC;FPCT","",774,777),
 ("circulaire_consolidee_livre_2","Circulaire consolidée de l'AMMC, Livre II : gestion pour compte de tiers","circulaire","OPCVM;OPCC;FPCT","",637,660),
]
OLD = [
 ("dahir_1-93-213_abroge","Dahir portant loi n° 1-93-213 relatif aux OPCVM","dahir","OPCVM","1993-09-21","04_","abrogé","loi_03-25"),
 ("arrete_2541-13_abroge","Arrêté n° 2541-13 : composition des actifs des OPCVM","arrêté","OPCVM","2014-03-14","05_","abrogé","arrete_1665-26"),
 ("arrete_2542-13_abroge","Arrêté n° 2542-13 : plafond des emprunts d'espèces des OPCVM","arrêté","OPCVM","2014-03-14","06_","abrogé","arrete_1665-26"),
]
PUB = {"circulaire_02-19":"2019-09-05","loi_03-25":"2025-12-04","decret_2-25-1062":"2026-04-16","arrete_1665-26":"2026-11-19",
       "arrete_2542-13_abroge":"2014-04-17"}
REM = {
 "loi_41-05":"L'article 57 est suivi, dans le même bloc, d'articles de la loi 18-14 et d'autres textes non intégrés",
 "arrete_1665-26":"Art. 12 : délai de 3 mois après publication pour respecter les seuils des articles premier et 5",
 "loi_33-06":"Consolidation avec la loi 69-17 fondée sur une traduction non officielle de l'AMMC",
 "arrete_2173-18":"Traduction non officielle de l'AMMC","circulaire_03-18":"Traduction non officielle de l'AMMC",
 "arrete_2898-94":"Capital minimum de 1 MDH fondé sur le dahir abrogé ; la loi 03-25 (art. 123) exige un capital social de 5 MDH",
 "circulaire_02-18":"Annexes et formulaires (p. 715-743) exclus",
 "circulaire_consolidee_livre_2":"Renvoie encore au dahir 1-93-213 abrogé ; notes de l'AMMC conservées dans le champ notes ; art. II.2.6 : délai d'agrément de 45 jours, alors que la loi 03-25 (art. 12) prévoit 30 jours ouvrables pour un OPCVM",
 "arrete_2541-13_abroge":"Version 2014, sans la modification de l'arrêté 1804-19",
}
BULLET = re.compile(r"^(?:[-−–•▪➢✓*o]\s|\d{1,2}\s?[-.)°](?!\d)|[a-z]\s?\)|[ivx]+\s?\)|[«]\s?[^»]{2,60}»\s*:)")
ART = re.compile(r"^(?:[–-]\s*)?(?:Article|ARTICLE)\s+((?:premier|Premier|PREMIER)(?:\s?-\s?\d+)?|unique|[IVX]+\.\d+\.\d+(?:\s*-\s*\d+)?|\d+(?:er)?(?:\s?[-–.]\s?\d+)*(?:\s(?:bis|ter|quater))?)\s*(\*{0,3})\s*(?:[:.–-]\s*|$)")
HEAD = re.compile(r"^(?:LIVRE|(?:PREMI[ÈE]RE|DEUXI[ÈE]ME|TROISI[ÈE]ME|QUATRI[ÈE]ME|CINQUI[ÈE]ME|SIXI[ÈE]ME|SEPTI[ÈE]ME|HUITI[ÈE]ME)\s+PARTIE|TITRE|CHAPITRE|SECTION|SOUS\s?[-–]\s?SECTION|PARAGRAPHE)\b", re.I)

def lignes(page, recueil):
    """Lignes visuelles (y, x0, x1, texte, taille, refs de notes), en-tête et pied retirés."""
    seg = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            x0, y0, x1, y1 = l["bbox"]
            brut = "".join(s["text"] for s in l["spans"])
            if len(brut) - len(brut.rstrip()) > 2:  # espaces de fin : ils débordent sur l'autre colonne
                x1 = x0 + (x1 - x0) * len(brut.rstrip()) / len(brut)
            if recueil and (y0 < 60 or y0 > 785): continue
            if not recueil and y0 > 770: continue
            t, refs, size = "", [], 0
            corps = max([s["size"] for s in l["spans"] if s["text"].strip()] or [0])
            for s in l["spans"]:
                if s["size"] < 7 and s["text"].strip().isdigit():
                    if corps > 9: refs.append(s["text"].strip())
                    else: t += "[[%s]]" % s["text"].strip()
                    continue
                t += s["text"]
            if t.strip() or refs: seg.append([y0, x0, x1, t, corps, refs, y1])
    return seg

def ordre(seg, recueil):
    """Ordre de lecture : bandes séparées par les lignes pleine largeur, puis colonne gauche, droite."""
    if not recueil:
        return [("P", fus(seg))]
    plein = [s for s in seg if s[1] < 292 and s[2] > 325 and s[3].strip()]
    ys = sorted({round(s[0]) for s in plein})
    reste = [s for s in seg if s not in plein]
    out, bornes = [], []
    # blocs pleine largeur consécutifs
    blocs = []
    for y in ys:
        if blocs and y - blocs[-1][1] < 30 and not any(blocs[-1][1]+3 < s[0] < y-3 and s[3].strip() for s in reste): blocs[-1][1] = y
        else: blocs.append([y, y])
    prev = -1
    for a, b in blocs + [[9999, 9999]]:
        for col in (0, 1):
            out.append(("GD"[col], fus([s for s in reste if prev < s[0] < a-1 and (s[1] >= 300) == bool(col)])))
        out.append(("P", fus([s for s in seg if a-1 <= s[0] <= b+1])))
        prev = b+1
    return [o for o in out if o[1]]

def fus(seg):
    """Recolle les morceaux d'une même ligne justifiée."""
    seg = sorted(seg, key=lambda s: (round(s[0]), s[1])); L = []
    for s in seg:
        if L and abs(L[-1][0]-s[0]) < 4:
            m = L[-1]; parts = m[7] + [(s[1], s[3])]; parts.sort()
            m[7] = parts; m[3] = " ".join(p[1] for p in parts); m[1] = min(m[1], s[1]); m[2] = max(m[2], s[2])
            m[4] = max(m[4], s[4]); m[5] += s[5]
        else: L.append(s + [[(s[1], s[3])]])
    return [m for m in L if m[3].strip()]

def net(t):
    t = t.replace("\u00ad", "").replace("\uf0b7", "•").replace("\uf0a7", "▪").replace("\uf02d", "-").replace("\u2212", "-")
    return re.sub(r"\s+", " ", t).strip()

def traiter(pdf, pages, recueil):
    """Retourne la liste des paragraphes (page, texte, centré, refs) et les notes."""
    paras, notes = [], {}
    ouvert = False
    for p in pages:
        for zone, L in ordre(lignes(pdf[p-1], recueil), recueil):
            corps = [m for m in L if not (recueil and m[4] < 8.6)]
            petit = [m for m in L if recueil and m[4] < 8.6]
            num = None
            for m in petit:
                t = net(m[3]); k = re.match(r"\[\[(\d+)\]\]\s*(.*)", t)
                if k: num = k.group(1); notes[num] = k.group(2)
                elif notes: num = num or list(notes)[-1]; notes[num] += " " + t
            yprev = None
            for m in corps:
                t = net(m[3])
                if not t: continue
                mil = {"G": 177, "D": 421, "P": 297.6}[zone]; larg = {"G": 212, "D": 212, "P": 455}[zone]
                centre = abs((m[1]+m[2])/2 - mil) < (6 if t[0].islower() else 14) and (m[2]-m[1]) < larg*0.86 and m[1] > mil-larg/2+8
                nouveau = (not paras or bool(ART.match(t)) or bool(HEAD.match(t) and (centre or t.isupper())) or bool(BULLET.match(t))
                           or centre != paras[-1]["c"] or (yprev is not None and m[0]-yprev > 15.5))
                if yprev is None and paras and not centre and not paras[-1]["c"] and not ART.match(t) and not BULLET.match(t):
                    # changement de colonne ou de page : on continue la phrase si elle n'est pas finie
                    nouveau = bool(re.search(r"[.;:!?]\s*$", paras[-1]["t"]))
                if (nouveau and paras and t[0].islower() and not BULLET.match(t) and not paras[-1]["c"]
                        and not re.search(r"[.;:!?»]\s*$", paras[-1]["t"])): nouveau = False  # phrase non terminée
                if not nouveau:
                    q = paras[-1]
                    q["t"] += ("" if re.search(r"\w[-‐]$", q["t"]) else " ") + t; q["r"] += m[5]
                else: paras.append({"p": p, "t": t, "c": centre, "r": list(m[5])})
                yprev = m[0]
    for q in paras: q["t"] = net(q["t"])
    return paras, notes

def ecrire(doc, titre, paras, notes):
    """Écrit le texte et découpe par article, avec des positions exactes dans le fichier .txt."""
    txt, arts, cur, plan = "", [], None, {}
    niveaux = [("livre", r"^LIVRE"), ("partie", r"PARTIE\b"), ("titre", r"^TITRE"), ("chapitre", r"^CHAPITRE"), ("section", r"^SECTION"), ("sous_section", r"^SOUS"), ("paragraphe", r"^PARAGRAPHE")]
    dernier = None
    def fermer():
        nonlocal cur
        if cur: cur["fin"] = len(txt.rstrip()); arts.append(cur); cur = None
    for q in paras:
        t = q["t"]; a = ART.match(t); h = HEAD.match(t) and t[0].isupper() and (q["c"] or len(t) < 160) and not a
        if h and re.search(r"[;.]$", t) and not q["c"]: h = False
        if h:
            fermer()
            for i, (n, rx) in enumerate(niveaux):
                if re.search(rx, t, re.I):
                    for m, _ in niveaux[i:]: plan.pop(m, None)
                    plan[n] = t; dernier = n; break
        elif dernier and cur is None and not a and (q["c"] or (len(t) < 250 and not re.search(r"[.;:,]$", t))):
            plan[dernier] = plan[dernier] + " " + t
        elif q["c"] and not a and cur and len(txt) - cur["debut"] > 60 and len(t) < 160 and not re.search(r"[;,.]$", t):
            pass
        if a:
            fermer(); dernier = None
            cur = {"doc_id": doc, "article": re.sub(r"\s+", "", a.group(1)) if a.group(1)[0].isdigit() or "." in a.group(1) else a.group(1).lower(),
                   "modif": len(a.group(2)), "plan": " > ".join(plan.values()), "page_debut": q["p"], "debut": len(txt), "refs": []}
        if cur is None and not h and not arts and not plan:
            cur = {"doc_id": doc, "article": "préambule", "modif": 0, "plan": "", "page_debut": q["p"], "debut": len(txt), "refs": []}
        if cur: cur["page_fin"] = q["p"]; cur["refs"] += q["r"]
        txt += t + "\n\n"
    fermer(); txt = txt.rstrip() + "\n"
    (OUT/"textes"/f"{doc}.txt").write_text(txt, encoding="utf-8")
    for x in arts:
        x["texte"] = txt[x["debut"]:x["fin"]]; x["titre"] = titre
        x["notes"] = [{"n": r, "texte": notes.get(r, "")} for r in dict.fromkeys(x.pop("refs"))]
        x["id"] = f'{doc}#{x["article"]}'
    vus = {}
    for x in arts:
        vus[x["id"]] = vus.get(x["id"], 0) + 1
        if vus[x["id"]] > 1: x["id"] += f'_{vus[x["id"]]}'
    return txt, arts

def main():
    (OUT/"textes").mkdir(parents=True, exist_ok=True)
    rec = pymupdf.open(RECUEIL); tous, meta = [], []
    def ajoute(doc, titre, typ, fonds, date, statut, rempl, source, pages, paras, notes):
        txt, arts = ecrire(doc, titre, paras, notes)
        for x in arts: x.update(type_texte=typ, type_fonds=fonds.split(";"), statut="abrogé" if re.match(r"[^\n]*\n\n\[?(?:Article )?(?:abrogé|supprimé)", x["texte"], re.I) else statut, source=source)
        tous.extend(arts)
        meta.append(dict(doc_id=doc, titre=titre, type_texte=typ, type_fonds=fonds, date_signature=date, date_publication=PUB.get(doc, ""),
            statut=statut, remplace_par=rempl, source=source, pages_source=f"{pages[0]}-{pages[-1]}", nb_pages=len(pages),
            nb_articles=sum(a["article"] != "préambule" for a in arts), nb_mots=len(txt.split()), remarque=REM.get(doc, "")))
    for doc, titre, typ, fonds, date, a, b in DOCS:
        pages = list(range(a, b+1)); ajoute(doc, titre, typ, fonds, date, "en vigueur", "", SRC, pages, *traiter(rec, pages, True))
    for doc, titre, typ, fonds, date, pre, statut, rempl in OLD:
        f = next(ANCIENS.glob(pre+"*.pdf")); pdf = pymupdf.open(f); pages = list(range(1, len(pdf)+1))
        ajoute(doc, titre, typ, fonds, date, statut, rempl, f.name, pages, *traiter(pdf, pages, False))
    with open(OUT/"articles.jsonl", "w", encoding="utf-8") as g:
        for x in tous:
            cle = ["id","doc_id","titre","article","plan","type_texte","type_fonds","statut","source","page_debut","page_fin","debut","fin","texte","notes"]
            g.write(json.dumps({k: x[k] for k in cle}, ensure_ascii=False) + "\n")
    with open(OUT/"metadonnees.csv", "w", encoding="utf-8-sig", newline="") as g:
        w = csv.DictWriter(g, meta[0].keys()); w.writeheader(); w.writerows(meta)
    print(len(meta), "textes,", sum(m["nb_pages"] for m in meta), "pages,", sum(m["nb_mots"] for m in meta), "mots,", len(tous), "unités")
if __name__ == "__main__": main()
