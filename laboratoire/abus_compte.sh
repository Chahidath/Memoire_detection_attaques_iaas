#!/bin/bash
# abus_compte_v3.sh - abus de compte légitime : lectures authentifiées du portail
# de TON laboratoire avec un compte de test. Lectures (GET) seulement.
# Usage : ./abus_compte_v3.sh MODE COMPTE
#   MODE  rapide : 300 requêtes, pause 0,1 s        (scénario abus_compte)
#         moyen  : 100 requêtes, pause 5 à 10 s     (scénario abus_moyen, ~12 min)
#         lent   : 60 requêtes, pause 25 à 35 s     (scénario abus_lent, ~30 min)
# Le mot de passe est lu dans MDP_<COMPTE>. Ne lancer AUCUN autre trafic depuis ce poste.
cd "$(dirname "$0")"; source ./config_labo.sh
MODE="$1"; COMPTE="$2"
case "$MODE" in
  rapide) NOM="abus_compte"; REQ="${REQ:-300}"; PMIN=0;  PMAX=0 ;;
  moyen)  NOM="abus_moyen";  REQ="${REQ:-100}"; PMIN="${PMIN:-5}";  PMAX="${PMAX:-10}" ;;
  lent)   NOM="abus_lent";   REQ="${REQ:-60}";  PMIN="${PMIN:-25}"; PMAX="${PMAX:-35}" ;;
  *) echo "Usage : $0 rapide|moyen|lent COMPTE" >&2; exit 1 ;;
esac
[ -n "$COMPTE" ] || { echo "Compte manquant." >&2; exit 1; }
[ -x ./journaliser_v2.sh ] || { echo "journaliser_v2.sh absent ou non exécutable." >&2; exit 1; }
SRC="$(hostname -I 2>/dev/null | awk '{print $1}')"; [ -z "$SRC" ] && SRC="inconnue"

JAR="$(mktemp)"
CODE=$(se_connecter "$COMPTE" "$(mdp_de "$COMPTE")" "$JAR")
log_req "$COMPTE" "$NOM" "/login.php" "$CODE"
./journaliser_v2.sh "debut_$NOM" "$SRC"
for i in $(seq 1 "$REQ"); do
  P="${PAGES_ABUS[$(( (i-1) % ${#PAGES_ABUS[@]} ))]}"
  C=$(curl -s -o /dev/null -w '%{http_code}' -b "$JAR" "$BASE_URL$P")
  log_req "$COMPTE" "$NOM" "$P" "$C"
  if [ "$PMAX" -eq 0 ]; then sleep 0.1; else sleep $(( PMIN + RANDOM % (PMAX - PMIN + 1) )); fi
done
./journaliser_v2.sh "fin_$NOM" "$SRC"
rm -f "$JAR"
echo "Vérification : $(grep -c ",$COMPTE,$NOM," "$JOURNAL_APP") lignes pour $COMPTE / $NOM ; codes HTTP :"
grep ",$COMPTE,$NOM," "$JOURNAL_APP" | cut -d, -f6 | sort | uniq -c
