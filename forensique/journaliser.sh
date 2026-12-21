#!/bin/bash
# journaliser.sh — enregistre la "vérité terrain" des attaques dans journal-attaques.csv
#
# À exécuter sur la MACHINE ATTAQUANTE, juste avant (ou au moment) de lancer chaque attaque.
#
# Usage :
#   ./journaliser.sh "action"                 -> source = IP locale détectée
#   ./journaliser.sh "action" "192.168.50.10" -> source forcée
#
# Exemples :
#   ./journaliser.sh "scan-ports"       192.168.50.10
#   ./journaliser.sh "bruteforce-ssh"   192.168.50.10
#   ./journaliser.sh "exfiltration"     192.168.50.10
#
# Le fichier journal-attaques.csv (colonnes : horodatage,source,action) est créé
# s'il n'existe pas, puis complété ligne par ligne.

CSV="${JOURNAL:-journal-attaques.csv}"

# Crée l'en-tête à la première utilisation
if [ ! -f "$CSV" ]; then
    echo "horodatage,source,action" > "$CSV"
fi

# Horodatage au format ISO (compatible avec mesure_forensique.py)
TS="$(date '+%Y-%m-%d %H:%M:%S')"

# Action (obligatoire)
ACTION="$1"
if [ -z "$ACTION" ]; then
    echo "Usage : $0 \"action\" [source]" >&2
    exit 1
fi

# Source : argument 2, sinon première IP locale
SRC="$2"
if [ -z "$SRC" ]; then
    SRC="$(hostname -I 2>/dev/null | awk '{print $1}')"
    [ -z "$SRC" ] && SRC="inconnue"
fi

echo "$TS,$SRC,$ACTION" >> "$CSV"
echo "[journalisé] $TS | $SRC | $ACTION   -> $CSV"
