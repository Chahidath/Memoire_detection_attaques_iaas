#!/bin/bash
# journaliser_v2.sh - verite terrain, horodatee en UTC (date -u), quelle que soit
# la configuration de la machine.
# Usage : ./journaliser_v2.sh "action" [source]
# Variable optionnelle : JOURNAL=autre-fichier.csv

CSV="${JOURNAL:-journal-attaques.csv}"
[ -f "$CSV" ] || echo "horodatage,source,action" > "$CSV"

ACTION="$1"
[ -z "$ACTION" ] && { echo "Usage : $0 \"action\" [source]" >&2; exit 1; }

SRC="$2"
[ -z "$SRC" ] && SRC="$(hostname -I 2>/dev/null | awk '{print $1}')"
[ -z "$SRC" ] && SRC="inconnue"

TS="$(date -u '+%Y-%m-%d %H:%M:%S')"
echo "$TS,$SRC,$ACTION" >> "$CSV"
echo "[journalisé UTC] $TS | $SRC | $ACTION -> $CSV"
