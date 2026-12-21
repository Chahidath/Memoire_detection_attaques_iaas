#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
injecter_elastic.py — envoie les preuves forensiques dans Elasticsearch.

Deux sources sont injectées dans le meme index, distinguees par le champ "origine" :
  - "reconstruction"  : la chronologie reconstruite depuis les captures reseau
                        (rapport-pcap.json), produite sans consulter la verite terrain ;
  - "verite_terrain"  : le journal des attaques reellement menees (journal-nov8.csv).

Les superposer dans Kibana montre visuellement le taux de recuperation des preuves.

Usage :
  python3 injecter_elastic.py [--rapport rapport-pcap.json] [--journal journal-nov8.csv]
                              [--index forensic] [--es http://localhost:9200]
"""
import json, csv, argparse, urllib.request, urllib.error, sys
from datetime import datetime

def pt(s):
    """Normalise un horodatage (ISO, avec ou sans 'Z' / 'T') en ISO 8601."""
    s = str(s).strip().rstrip("Z").replace("T", " ")[:19]
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S").isoformat()

def appel(url, methode="GET", corps=None, ctype="application/json"):
    req = urllib.request.Request(url, data=corps, method=methode)
    if corps is not None:
        req.add_header("Content-Type", ctype)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8") or "{}")
    except urllib.error.URLError as e:
        print("\nERREUR : impossible de joindre Elasticsearch a %s" % url)
        print("  Cause : %s" % e.reason)
        print("  Verifie que le service tourne :  sudo systemctl is-active elasticsearch")
        sys.exit(1)

MAPPING = {
    "mappings": {
        "properties": {
            "@timestamp": {"type": "date"},
            "fin":        {"type": "date"},
            "source":     {"type": "keyword"},
            "cible":      {"type": "keyword"},
            "type":       {"type": "keyword"},
            "origine":    {"type": "keyword"},
            "detail":     {"type": "text"},
        }
    }
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapport", default="rapport-pcap.json")
    ap.add_argument("--journal", default="journal-nov8.csv")
    ap.add_argument("--index",   default="forensic")
    ap.add_argument("--es",      default="http://localhost:9200")
    a = ap.parse_args()

    docs = []

    # 1) Chronologie reconstruite depuis les pcaps
    try:
        rap = json.load(open(a.rapport, encoding="utf-8"))
        for e in rap.get("chronologie", []):
            docs.append({
                "@timestamp": pt(e["horodatage"]),
                "source":     e.get("source", ""),
                "type":       e.get("type", ""),
                "detail":     e.get("detail", ""),
                "origine":    "reconstruction",
            })
        print("Reconstruction : %d evenements lus (%s)" % (len(docs), a.rapport))
    except FileNotFoundError:
        print("ATTENTION : %s introuvable, reconstruction ignoree" % a.rapport)

    # 2) Verite terrain (journal de l'attaquant)
    n0 = len(docs)
    try:
        with open(a.journal, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                docs.append({
                    "@timestamp": pt(r["debut_utc"]),
                    "fin":        pt(r["fin_utc"]),
                    "source":     r.get("source", ""),
                    "cible":      r.get("cible", ""),
                    "type":       r.get("type", ""),
                    "detail":     r.get("description", ""),
                    "origine":    "verite_terrain",
                })
        print("Verite terrain : %d attaques lues (%s)" % (len(docs) - n0, a.journal))
    except FileNotFoundError:
        print("ATTENTION : %s introuvable, verite terrain ignoree" % a.journal)

    if not docs:
        print("Rien a injecter. Verifie les chemins des fichiers."); sys.exit(1)

    # 3) Index remis a neuf (pour pouvoir relancer le script sans doublons)
    appel("%s/%s" % (a.es, a.index), "DELETE")
    st, rep = appel("%s/%s" % (a.es, a.index), "PUT",
                    json.dumps(MAPPING).encode("utf-8"))
    if st >= 300:
        print("Erreur a la creation de l'index :", rep); sys.exit(1)
    print("Index '%s' cree." % a.index)

    # 4) Envoi en masse (API _bulk : une ligne d'action, une ligne de document)
    lignes = []
    for d in docs:
        lignes.append(json.dumps({"index": {"_index": a.index}}))
        lignes.append(json.dumps(d, ensure_ascii=False))
    corps = ("\n".join(lignes) + "\n").encode("utf-8")

    st, rep = appel("%s/_bulk?refresh=true" % a.es, "POST", corps,
                    "application/x-ndjson")
    if st >= 300:
        print("Erreur HTTP %s :" % st, rep); sys.exit(1)

    erreurs = [it for it in rep.get("items", [])
               if it.get("index", {}).get("status", 200) >= 300]
    print("Documents envoyes : %d | erreurs : %d" % (len(docs), len(erreurs)))
    if erreurs:
        print("Premiere erreur :", json.dumps(erreurs[0], ensure_ascii=False)[:300])

    # 5) Verification
    st, rep = appel("%s/%s/_count" % (a.es, a.index))
    print("Documents presents dans l'index : %s" % rep.get("count"))
    print("\nTermine. Dans Kibana : cree une 'Data view' sur l'index '%s'," % a.index)
    print("avec '@timestamp' comme champ temporel.")

if __name__ == "__main__":
    main()
