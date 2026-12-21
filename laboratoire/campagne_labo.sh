#!/bin/bash
# campagne_labo.sh - enchaîne des "tours" : activité normale, puis un abus
# (compte et mode tournants), puis activité normale. Les 9 tours couvrent les
# 3 modes x 3 comptes. Une exécution de 3 tours dure environ 1 h 30 à 2 h.
# Usage : ./campagne_labo.sh NB_TOURS [TOUR_DE_DEPART]
#   jour 1 : ./campagne_labo.sh 3 0     jour 2 : ./campagne_labo.sh 3 3     jour 3 : ./campagne_labo.sh 3 6
# Variable : DUREE_NORMAL_MIN (défaut 10) = minutes d'activité normale avant et après chaque abus.
cd "$(dirname "$0")"; source ./config_labo.sh
NB="${1:-3}"; DEP="${2:-0}"; DN="${DUREE_NORMAL_MIN:-10}"
MODES=(rapide moyen lent)
for c in "${COMPTES[@]}"; do
  v="MDP_$c"
  if [ -z "${!v}" ]; then read -r -s -p "Mot de passe de $c : " x; echo; export "$v=$x"; fi
done
read -r -p "Aucun autre trafic ne doit partir de ce poste. Lancer ($NB tours depuis le tour $DEP) ? (o/n) " C
[ "$C" = "o" ] || exit 0
for ((t=DEP; t<DEP+NB; t++)); do
  M="${MODES[$((t % 3))]}"; A="${COMPTES[$(( (t / 3) % ${#COMPTES[@]} ))]}"
  echo "=== Tour $t : abus $M par $A ==="
  ./journaliser_v2.sh "debut_tour_$t" >/dev/null
  ./activite_normale_v3.sh "$DN"
  ./abus_compte_v3.sh "$M" "$A"
  ./activite_normale_v3.sh "$DN"
  ./journaliser_v2.sh "fin_tour_$t" >/dev/null
done
echo "Terminé. Récupère journal-applicatif.csv et journal-attaques.csv."
