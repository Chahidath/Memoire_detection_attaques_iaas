#!/usr/bin/env python3
# rapport.py  <dossier_incident>  "AAAA-MM-JJ HH:MM:SS"  "AAAA-MM-JJ HH:MM:SS"
# Construit la chronologie + l'attribution a partir des preuves collectees.
# Independant de la locale systeme.
import sys, os, re, json, csv
from datetime import datetime

DIR, DEBUT, FIN = sys.argv[1], sys.argv[2], sys.argv[3]
fen = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
t0, t1 = fen(DEBUT), fen(FIN)

MOIS = {"Jan":1,"Feb":2,"Mar":3,"Apr":4,"May":5,"Jun":6,
        "Jul":7,"Aug":8,"Sep":9,"Oct":10,"Nov":11,"Dec":12}
MACH = {"192.168.92.21":"poste1","192.168.92.22":"poste2",
        "192.168.50.10":"attaquant-interne","192.168.92.1":"hote"}

def t_nginx(ts):           # ts = "08/Nov/2026:09:24:22"
    d, mon, rest = ts.split("/")
    y, hh, mm, ss = rest.split(":")
    return datetime(int(y), MOIS[mon], int(d), int(hh), int(mm), int(ss))

ev = []
rx = re.compile(r'(\d+\.\d+\.\d+\.\d+).*\[([^\]]+)\] "(\S+) (\S+)[^"]*" (\d+) \S+ "[^"]*" "([^"]*)"')

f = os.path.join(DIR, "nginx_access.log")
if os.path.exists(f):
    for l in open(f, errors="ignore"):
        m = rx.search(l)
        if not m:
            continue
        ip, ts, meth, path, st, ua = m.groups()
        try:
            t = t_nginx(ts.split()[0])
        except Exception:
            continue
        if t0 <= t <= t1:
            ev.append((t, "web", ip, MACH.get(ip, ip), f"{meth} {path} -> {st}", ua))

j = os.path.join(DIR, "journal-attaques.csv")
if os.path.exists(j):
    for r in csv.reader(open(j, errors="ignore")):
        if len(r) < 2:
            continue
        brut = r[0].strip()[:19].replace("T", " ")
        t = None
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
            try:
                t = datetime.strptime(brut, fmt); break
            except Exception:
                pass
        if t is None or not (t0 <= t <= t1):
            continue
        ipj = r[3].strip() if len(r) > 3 else ""
        ev.append((t, "journal", ipj, MACH.get(ipj, ""), "ATTAQUE: " + " | ".join(x.strip() for x in r[1:]), ""))

ev.sort(key=lambda e: e[0])

ips = {}
for e in ev:
    if e[2]:
        ips[e[2]] = ips.get(e[2], 0) + 1
top = sorted(ips.items(), key=lambda x: -x[1])

R = ["="*60, f"RAPPORT D'INVESTIGATION — {os.path.basename(DIR)}", "="*60,
     f"Fenetre : {DEBUT} -> {FIN}",
     f"Evenements correles : {len(ev)}", "",
     "ATTRIBUTION (sources par volume) :"]
if not top:
    R.append("  (aucune source identifiee dans la fenetre)")
for ip, n in top[:6]:
    R.append(f"  - {ip:16s} ({MACH.get(ip,'inconnu')}) : {n} evt")
R += ["", "CHRONOLOGIE :"]
if not ev:
    R.append("  (aucun evenement dans la fenetre)")
for t, src, ip, mach, det, ua in ev:
    R.append(f"  {t.strftime('%H:%M:%S')}  [{src:8s}] {mach:18s} {det}")
R += ["", "Preuves scellees par SHA-256 (voir manifest.sha256)."]
txt = "\n".join(R)
open(os.path.join(DIR, "rapport.txt"), "w").write(txt)

json.dump({"incident": os.path.basename(DIR), "debut": DEBUT, "fin": FIN,
           "n_evenements": len(ev),
           "attribution": [{"ip": i, "machine": MACH.get(i, "inconnu"), "n": n} for i, n in top],
           "chronologie": [{"t": t.isoformat(), "source": s, "machine": m, "detail": d}
                           for t, s, ip, m, d, u in ev]},
          open(os.path.join(DIR, "rapport.json"), "w"), indent=2, ensure_ascii=False)
print(txt)
