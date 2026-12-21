#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mesure_forensique.py — Mesure des indicateurs forensiques du mémoire :
  1) Taux de récupération des preuves  (objectif : > 87 %)
  2) Temps d'analyse par gigaoctet et réduction par rapport à une analyse manuelle

Principe
--------
Le "taux de récupération" compare la VÉRITÉ TERRAIN (journal des attaques réellement
menées, journal-attaques.csv, côté attaquant) à la CHRONOLOGIE RECONSTRUITE par le
pipeline forensique (rapport.json produit par rapport.py). Un événement d'attaque est
considéré "récupéré" s'il existe dans la chronologie un événement proche dans le temps
(fenêtre de tolérance) et compatible en source.

Usage
-----
  python3 mesure_forensique.py \
      --verite journal-attaques.csv \
      --rapport rapport.json \
      --logs /var/log/collecte \
      --tolerance 3 \
      --debit-manuel 50      # Mo/heure qu'un analyste traite à la main (hypothèse)

Sorties : affichage lisible + fichier mesure_forensique.json
"""
import argparse, csv, json, os, glob, sys
from datetime import datetime

MOIS = {"Jan":1,"Feb":2,"Mar":3,"Apr":4,"May":5,"Jun":6,
        "Jul":7,"Aug":8,"Sep":9,"Oct":10,"Nov":11,"Dec":12}

def parse_ts(s):
    """Analyse des formats de date courants, sans dépendre de la locale système."""
    s = str(s).strip().strip('[]')
    # ISO : 2026-10-27 14:33:05 / 2026-10-27T14:33:05
    for f in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d %H:%M:%S"):
        try: return datetime.strptime(s[:19], f)
        except ValueError: pass
    # nginx : 27/Oct/2026:14:33:05
    try:
        d = s.split()[0]
        jour, mois, reste = d.split('/')
        annee, h, m, sec = reste.split(':')
        return datetime(int(annee), MOIS.get(mois, 1), int(jour), int(h), int(m), int(sec))
    except Exception:
        return None

def charger_verite(path):
    """journal-attaques.csv : colonnes attendues (souples) horodatage, source, action."""
    evts = []
    if not path or not os.path.exists(path):
        return evts
    with open(path, newline='', encoding='utf-8', errors='replace') as f:
        for row in csv.DictReader(f):
            row = { (k or '').strip().lower(): (v or '').strip() for k, v in row.items() }
            ts = None
            for k in ("debut_utc","horodatage","timestamp","date","heure","time","debut","start"):
                if k in row and row[k]:
                    ts = parse_ts(row[k]);
                    if ts: break
            fin = None
            for k in ("fin_utc","fin","end","fin_time"):
                if k in row and row[k]:
                    fin = parse_ts(row[k])
                    if fin: break
            src = row.get("source") or row.get("ip") or row.get("src") or ""
            act = row.get("type") or row.get("action") or row.get("attaque") or row.get("description") or ""
            if ts: evts.append({"ts": ts, "fin": fin or ts, "source": src, "action": act})
    return evts

def charger_rapport(path):
    """rapport.json : liste d'événements corrélés (chronologie reconstruite)."""
    evts = []
    if not path or not os.path.exists(path):
        return evts
    with open(path, encoding='utf-8', errors='replace') as f:
        data = json.load(f)
    items = data.get("evenements") or data.get("events") or data.get("chronologie") or data
    if isinstance(items, dict): items = items.get("evenements", [])
    for e in items:
        if not isinstance(e, dict): continue
        ts = None
        for k in ("horodatage","timestamp","date","heure","ts"):
            if k in e and e[k]:
                ts = parse_ts(e[k]);
                if ts: break
        src = e.get("source") or e.get("ip") or e.get("src") or ""
        typ = e.get("type") or ""
        if ts: evts.append({"ts": ts, "source": src, "type": typ})
    return evts

# Correspondance entre un type d'attaque (vérité terrain) et les types de
# preuves réseau acceptés dans la chronologie reconstruite.
TYPE_MAP = {
    "scan_ports": {"scan"},
    "scan": {"scan"},
    "brute_force_ssh": {"ssh"},
    "bruteforce_ssh": {"ssh"},
    "brute_force_web": {"web"},
    "bruteforce_web": {"web"},
    "injection_sql": {"web"},
    "contournement_auth_sql": {"web"},
    "contournement": {"web"},
}

def _types_attendus(action):
    a = (action or "").strip().lower()
    for k, v in TYPE_MAP.items():
        if k in a:
            return v
    return None   # type inconnu -> on accepte n'importe quelle preuve

def taux_recuperation(verite, rapport, tolerance=3, par_type=False):
    """Une attaque est récupérée s'il existe, dans sa fenêtre [debut, fin] (élargie
    de 'tolerance' secondes), au moins une preuve reconstruite de même source.
    Si par_type=True, la preuve doit en plus être d'un type compatible avec
    l'attaque (caractérisation stricte)."""
    from datetime import timedelta
    tol = timedelta(seconds=tolerance)
    recuperes = 0
    details = []
    for v in verite:
        deb = v["ts"] - tol
        fin = v.get("fin", v["ts"]) + tol
        attendus = _types_attendus(v.get("action")) if par_type else None
        ok = False
        for r in rapport:
            if not (deb <= r["ts"] <= fin):
                continue
            src_ok = (not v["source"]) or (not r.get("source")) or \
                     (v["source"] in r["source"]) or (r["source"] in v["source"])
            if not src_ok:
                continue
            typ_ok = (attendus is None) or (not r.get("type")) or (r.get("type") in attendus)
            if typ_ok:
                ok = True; break
        recuperes += int(ok)
        details.append({"horodatage": v["ts"].isoformat(), "source": v["source"],
                        "action": v["action"], "recupere": ok})
    total = len(verite)
    taux = (100.0 * recuperes / total) if total else 0.0
    return taux, recuperes, total, details

def volume_logs(chemin):
    """Taille totale des journaux analysés, en octets."""
    total = 0
    if chemin and os.path.isdir(chemin):
        for f in glob.glob(os.path.join(chemin, "**", "*"), recursive=True):
            if os.path.isfile(f): total += os.path.getsize(f)
    elif chemin and os.path.isfile(chemin):
        total = os.path.getsize(chemin)
    return total

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verite", default="journal-attaques.csv")
    ap.add_argument("--rapport", default="rapport.json")
    ap.add_argument("--logs", default=".", help="dossier/fichier des journaux analysés")
    ap.add_argument("--tolerance", type=float, default=3.0, help="fenêtre en secondes")
    ap.add_argument("--duree-analyse", type=float, default=None,
                    help="durée (s) du pipeline ; sinon lue dans rapport.json si présente")
    ap.add_argument("--debit-manuel", type=float, default=50.0,
                    help="Mo/heure traités par un analyste humain (hypothèse de comparaison)")
    ap.add_argument("--decalage-heures", type=float, default=0.0,
                    help="décalage horaire appliqué à la vérité terrain, en heures "
                         "(ex: 1 si le journal est en UTC et les traces serveur en heure locale UTC+1)")
    ap.add_argument("--par-type", action="store_true",
                    help="exige en plus que la preuve soit du type attendu (caractérisation stricte)")
    a = ap.parse_args()

    verite = charger_verite(a.verite)
    if a.decalage_heures:
        from datetime import timedelta
        for v in verite:
            v["ts"] = v["ts"] + timedelta(hours=a.decalage_heures)
    rapport = charger_rapport(a.rapport)
    if not verite:
        print("ATTENTION : vérité terrain absente ou vide (%s)." % a.verite)
        print("  -> Place le journal des attaques (côté attaquant) à cet emplacement.")
    if not rapport:
        print("ATTENTION : chronologie reconstruite absente ou vide (%s)." % a.rapport)
        print("  -> Lance d'abord rapport.py pour produire rapport.json.")

    taux, rec, tot, details = taux_recuperation(verite, rapport, a.tolerance, a.par_type)

    octets = volume_logs(a.logs)
    # durée et volume : priorité aux valeurs fournies par la reconstruction
    duree = a.duree_analyse
    if os.path.exists(a.rapport):
        try:
            with open(a.rapport, encoding='utf-8') as f: d = json.load(f)
            if duree is None:
                duree = d.get("duree_s") or d.get("duration_s")
            if d.get("volume_octets"):
                octets = d.get("volume_octets")      # volume réellement analysé (prioritaire)
        except Exception: pass
    duree = float(duree) if duree else None
    go = octets / (1024**3) if octets else 0.0

    temps_par_go = (duree / go) if (duree and go) else None
    # temps manuel : volume / débit analyste
    mo = octets / (1024**2) if octets else 0.0
    temps_manuel_s = (mo / a.debit_manuel) * 3600 if mo else None
    reduction = None
    if temps_manuel_s and duree:
        reduction = 100.0 * (1 - duree / temps_manuel_s)

    print("\n===== INDICATEURS FORENSIQUES =====")
    print("Taux de récupération des preuves : %.1f %%  (%d / %d événements)  [objectif > 87 %%]"
          % (taux, rec, tot))
    print("  -> %s" % ("OBJECTIF ATTEINT" if taux >= 87 else "sous l'objectif"))
    print("Volume de journaux analysés      : %.3f Go (%.1f Mo)" % (go, mo))
    if temps_par_go is not None:
        print("Temps d'analyse automatisé       : %.1f s  (%.1f s/Go)" % (duree, temps_par_go))
    if temps_manuel_s and duree:
        print("Temps d'analyse manuel (estimé)  : %.0f s  (débit %.0f Mo/h)" % (temps_manuel_s, a.debit_manuel))
        print("Réduction du temps d'analyse     : %.1f %%" % reduction)
    print("===================================\n")

    out = {"taux_recuperation_pct": round(taux, 2), "recuperes": rec, "total": tot,
           "objectif_87_atteint": taux >= 87, "volume_go": round(go, 4),
           "duree_pipeline_s": duree, "temps_par_go_s": temps_par_go,
           "temps_manuel_estime_s": temps_manuel_s, "reduction_temps_pct": reduction,
           "tolerance_s": a.tolerance, "details": details}
    with open("mesure_forensique.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("Écrit : mesure_forensique.json")

if __name__ == "__main__":
    main()
