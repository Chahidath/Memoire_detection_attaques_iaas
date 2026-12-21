#!/bin/bash
# activite_normale_v3.sh - activité LÉGITIME des comptes, avec journal applicatif.
# Usage : ./activite_normale_v3.sh DUREE_EN_MINUTES
# Les mots de passe sont lus dans MDP_alice, MDP_bob, MDP_carol (voir campagne_labo.sh).
# À lancer depuis le poste légitime, jamais depuis la machine attaquante.
cd "$(dirname "$0")"; source ./config_labo.sh
DUREE_MIN="${1:-10}"
FIN=$(( $(date +%s) + $(awk -v m="$DUREE_MIN" 'BEGIN{printf "%d", m*60}') ))
echo "Activité normale pendant $DUREE_MIN min."
while [ "$(date +%s)" -lt "$FIN" ]; do
  COMPTE="${COMPTES[$((RANDOM % ${#COMPTES[@]}))]}"
  JAR="$(mktemp)"
  CODE=$(se_connecter "$COMPTE" "$(mdp_de "$COMPTE")" "$JAR")
  log_req "$COMPTE" normal "/login.php" "$CODE"
  NB=$(( 2 + RANDOM % 6 ))
  for _ in $(seq "$NB"); do
    [ "$(date +%s)" -lt "$FIN" ] || break
    P="${PAGES_NORMALES[$((RANDOM % ${#PAGES_NORMALES[@]}))]}"
    C=$(curl -s -o /dev/null -w '%{http_code}' -b "$JAR" "$BASE_URL$P")
    log_req "$COMPTE" normal "$P" "$C"
    PMN=$(pause_min_de "$COMPTE"); PMX=$(pause_max_de "$COMPTE")
    sleep "$(awk -v a="$PMN" -v b="$PMX" -v r="$RANDOM" -v f="$PAUSE_FACTEUR" 'BEGIN{printf "%.2f", (a + (b-a)*(r/32767))*f}')"
  done
  rm -f "$JAR"
  sleep $(( ENTRE_SESSIONS_MIN + RANDOM % (ENTRE_SESSIONS_MAX - ENTRE_SESSIONS_MIN + 1) ))
done
echo "Terminé."
