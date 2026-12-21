# config_labo.sh - réglages communs, lus par les autres scripts (source config_labo.sh)
# Adapte UNIQUEMENT cette section à ton portail.

BASE_URL="${BASE_URL:-http://172.24.4.224}"
LOGIN_PATH="/login.php"
LOGIN_USER_FIELD="username"
LOGIN_PASS_FIELD="password"

COMPTES=(alice bob carol)

# Pages que les comptes consultent dans l'usage normal. Les deux pages
# utilisées par l'abus (serveurs, tickets) y figurent aussi, plus rarement :
# ainsi le modèle ne peut pas détecter l'abus seulement parce que la page
# est inconnue. Adapte les chemins à ton portail réel.
PAGES_NORMALES=("/dashboard.php" "/dashboard.php" "/profil.php" "/rapports.php" "/rapports.php" "/index.php?page=serveurs" "/index.php?page=tickets")
PAGES_ABUS=("/index.php?page=serveurs" "/index.php?page=tickets")

# Journal applicatif unique (équivalent du journal d'accès du portail avec
# le compte connecté). Colonnes : epoch_utc,horodatage_utc,compte,scenario,page,code_http
JOURNAL_APP="${JOURNAL_APP:-journal-applicatif.csv}"

# Rythme de l'activité normale (secondes). Chaque compte a son propre rythme :
# alice travaille vite, bob à vitesse moyenne, carol lentement. Ainsi le "normal"
# de chaque compte est différent, ce qui permet de tester une référence par compte.
# PAUSE_FACTEUR (défaut 1) sert seulement aux essais : 0.05 = 20 fois plus vite.
PAUSE_FACTEUR="${PAUSE_FACTEUR:-1}"
pause_min_de() { case "$1" in alice) echo 3;; bob) echo 3;; *) echo 10;; esac; }
pause_max_de() { case "$1" in alice) echo 20;; bob) echo 40;; *) echo 70;; esac; }
ENTRE_SESSIONS_MIN="${ENTRE_SESSIONS_MIN:-20}"
ENTRE_SESSIONS_MAX="${ENTRE_SESSIONS_MAX:-200}"

[ -f "$JOURNAL_APP" ] || echo "epoch_utc,horodatage_utc,compte,scenario,page,code_http" > "$JOURNAL_APP"

# Écrit une ligne dans le journal applicatif : log_req compte scenario page code
log_req() {
  echo "$(date -u +%s),$(date -u '+%Y-%m-%d %H:%M:%S'),$1,$2,$3,$4" >> "$JOURNAL_APP"
}

# Connexion : se_connecter compte motdepasse jarfile -> affiche le code HTTP
se_connecter() {
  curl -s -o /dev/null -c "$3" "$BASE_URL$LOGIN_PATH"
  curl -s -o /dev/null -w '%{http_code}' -c "$3" -b "$3" \
    --data-urlencode "$LOGIN_USER_FIELD=$1" --data-urlencode "$LOGIN_PASS_FIELD=$2" "$BASE_URL$LOGIN_PATH"
}

# Mot de passe d'un compte, lu dans la variable MDP_<compte> (jamais écrit dans un fichier)
mdp_de() { local v="MDP_$1"; echo "${!v}"; }
