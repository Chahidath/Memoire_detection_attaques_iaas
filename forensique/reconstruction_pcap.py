#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reconstruction_pcap.py — reconstruit la chronologie des attaques à partir des
captures réseau (.pcap), de façon INDÉPENDANTE de la vérité terrain.

Principe : on lit le trafic avec tcpdump, on ne garde que les paquets émis par
l'attaquant vers la cible, et on classe l'activité en types d'attaques :
  - scan   : balayage de ports (beaucoup de ports distincts en peu de temps)
  - ssh    : trafic vers le port 22 (force brute SSH)
  - web    : trafic vers les ports 80/443/8080 (force brute web, injection SQL,
             contournement d'authentification)

Sortie : un rapport.json contenant la chronologie reconstruite, la durée de
traitement et le volume analysé — exploitable par mesure_forensique.py.

Usage :
  python3 reconstruction_pcap.py --attaquant 192.168.50.10 --cible 172.24.4.224 \
      --debut "2026-11-08 09:55:00" --fin "2026-11-08 10:02:00" \
      --sortie rapport.json  fichier1.pcap [fichier2.pcap ...]
"""
import sys, os, re, json, time, argparse, subprocess
from collections import defaultdict
from datetime import datetime

# tcpdump -tttt : "2026-11-08 09:58:58.371241 IP 192.168.50.10.52386 > 172.24.4.224.80: Flags [S], ..."
LIGNE = re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\.\d+\s+IP\s+'
                   r'(\d+\.\d+\.\d+\.\d+)\.(\d+)\s+>\s+(\d+\.\d+\.\d+\.\d+)\.(\d+):\s*(.*)$')

PORTS_WEB = {"80", "443", "8080", "8000"}
PORT_SSH = "22"
SEUIL_SCAN = 15      # nb de ports distincts dans un intervalle de 10 s -> balayage

def analyser_lignes(lignes, attaquant, cible=None):
    """Analyse des lignes tcpdump -tttt. Retourne (evenements, stats)."""
    paquets = []    # (datetime, dport, a_syn)
    for l in lignes:
        m = LIGNE.match(l)
        if not m:
            continue
        ts_s, src, sport, dst, dport, reste = m.groups()
        if src != attaquant:
            continue
        if cible and dst != cible:
            continue
        try:
            t = datetime.strptime(ts_s, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        paquets.append((t, dport, "[S]" in reste))

    # Détection de balayage : ports distincts par tranche de 10 s
    ports_par_tranche = defaultdict(set)
    for t, dport, syn in paquets:
        tr = t.replace(second=(t.second // 10) * 10, microsecond=0)
        ports_par_tranche[tr].add(dport)
    tranches_scan = {tr for tr, ports in ports_par_tranche.items() if len(ports) >= SEUIL_SCAN}

    # Agrégation : un événement par (seconde, type)
    evts = defaultdict(int)
    for t, dport, syn in paquets:
        sec = t.replace(microsecond=0)
        tr = t.replace(second=(t.second // 10) * 10, microsecond=0)
        if tr in tranches_scan:
            typ = "scan"
        elif dport == PORT_SSH:
            typ = "ssh"
        elif dport in PORTS_WEB:
            typ = "web"
        else:
            typ = "autre"
        evts[(sec, typ)] += 1

    evenements = [{"ts": sec, "type": typ, "n": n}
                  for (sec, typ), n in sorted(evts.items(), key=lambda x: x[0][0])]
    return evenements, {"paquets_attaquant": len(paquets)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pcaps", nargs="+", help="fichiers .pcap à analyser")
    ap.add_argument("--attaquant", required=True, help="IP source de l'attaquant")
    ap.add_argument("--cible", default=None, help="IP cible (pour filtrer le bruit)")
    ap.add_argument("--debut", default=None, help='fenêtre début "AAAA-MM-JJ HH:MM:SS" (UTC)')
    ap.add_argument("--fin", default=None, help='fenêtre fin "AAAA-MM-JJ HH:MM:SS" (UTC)')
    ap.add_argument("--sortie", default="rapport.json")
    ap.add_argument("--tcpdump", default="tcpdump", help="chemin de tcpdump")
    a = ap.parse_args()

    t0 = time.time()
    tous, octets = [], 0
    for pc in a.pcaps:
        if not os.path.exists(pc):
            print("introuvable :", pc); continue
        octets += os.path.getsize(pc)
        try:
            out = subprocess.run([a.tcpdump, "-nr", pc, "-tttt"],
                                 capture_output=True, text=True, errors="ignore")
            lignes = out.stdout.splitlines()
        except Exception as e:
            print("erreur tcpdump sur %s : %s" % (pc, e)); lignes = []
        ev, st = analyser_lignes(lignes, a.attaquant, a.cible)
        tous.extend(ev)

    if a.debut and a.fin:
        d = datetime.strptime(a.debut, "%Y-%m-%d %H:%M:%S")
        f = datetime.strptime(a.fin, "%Y-%m-%d %H:%M:%S")
        tous = [e for e in tous if d <= e["ts"] <= f]
    tous.sort(key=lambda e: e["ts"])
    duree = round(time.time() - t0, 2)

    chrono = [{"horodatage": e["ts"].isoformat(), "source": a.attaquant,
               "type": e["type"], "detail": "%d paquets (%s)" % (e["n"], e["type"])}
              for e in tous]
    types = defaultdict(int)
    for e in tous:
        types[e["type"]] += 1

    rap = {"source": "pcap", "duree_s": duree, "volume_octets": octets,
           "attaquant": a.attaquant, "cible": a.cible,
           "types_detectes": dict(types), "chronologie": chrono}
    with open(a.sortie, "w", encoding="utf-8") as fp:
        json.dump(rap, fp, indent=2, ensure_ascii=False)

    print("[reconstruction] %d événements | types=%s | %.2fs | %.1f Mo analysés"
          % (len(chrono), dict(types), duree, octets / 1e6))
    print("Écrit :", a.sortie)

if __name__ == "__main__":
    main()
