# --- Réglages ----------------------------------------------------------------
SOURCE      = "miroir"   # "miroir" = téléchargement direct (Hugging Face) ; "drive" = archives .tar.bz2 dans ton Drive
DRIVE_DIR   = "/content/drive/MyDrive/CERT"       # utilisé seulement si SOURCE = "drive"
LOCAL       = "/content/cert"                     # décompactage local (plus rapide que Drive)
AVEC_HTTP   = False     # True = ajoute les pages web visitées (fichier http.csv très gros : 10 à 20 min de plus)
SEEDS       = [0, 1, 2]
EPOCHS      = 30
FRAC_APP    = 0.6       # part chronologique des jours utilisée pour l'entraînement
HEURES_TRAVAIL = (7, 18)  # en dehors de [7 h ; 18 h[ = hors-heures
DOMAINE_INTERNE = "dtaa.com"

import os, glob, zipfile, numpy as np, pandas as pd
os.makedirs(LOCAL, exist_ok=True)
if SOURCE == "drive":
    try:
        from google.colab import drive; drive.mount("/content/drive")
    except Exception as e:
        print("Hors Colab : mets simplement les fichiers dans", LOCAL)

# --- Décompactage (une seule fois) ---------------------------------------------
HF = "https://huggingface.co/datasets/jinmang2/cert_insider_threat/resolve/main/"
if SOURCE == "miroir":
    fichiers = ["r4.2/logon.csv", "r4.2/device.csv", "r4.2/file.csv", "r4.2/email.csv", "answers/insiders.csv"]
    if AVEC_HTTP: fichiers.append("r4.2/http.csv")
    for f in fichiers:
        dest = LOCAL + "/" + f
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if not (os.path.exists(dest) and os.path.getsize(dest) > 0):
            rc = os.system("wget -q -O '%s' '%s%s'" % (dest, HF, f))
            assert rc == 0 and os.path.getsize(dest) > 0, "Téléchargement impossible : %s%s (essaie SOURCE = 'drive')" % (HF, f)
        print("OK", f, "%.0f Mo" % (os.path.getsize(dest) / 1e6))
elif not glob.glob(LOCAL + "/**/logon.csv", recursive=True):
    garder = "--wildcards '*logon.csv' '*device.csv' '*email.csv' '*file.csv' '*psychometric.csv'"
    if AVEC_HTTP: garder += " '*http.csv'"
    os.system("tar -xjf '%s/r4.2.tar.bz2' -C '%s' %s" % (DRIVE_DIR, LOCAL, garder))
    os.system("tar -xjf '%s/answers.tar.bz2' -C '%s'" % (DRIVE_DIR, LOCAL))
for f in sorted(glob.glob(LOCAL + "/**/*.csv", recursive=True))[:40]:
    print(f, "%.0f Mo" % (os.path.getsize(f) / 1e6))
def trouve(nom):
    r = glob.glob(LOCAL + "/**/" + nom, recursive=True)
    assert r, "Fichier introuvable : %s (vérifie le décompactage ci-dessus)" % nom
    return r[0]

# --- Lecture par morceaux et agrégation par employé et par jour ---------------------
FMT = "%m/%d/%Y %H:%M:%S"
H0, H1 = HEURES_TRAVAIL

def lire(nom, cols, fn):
    """Lit le fichier par morceaux, applique fn(morceau) -> DataFrame agrégé (user, jour, ...) et regroupe."""
    parts = []
    for ch in pd.read_csv(trouve(nom), usecols=cols, chunksize=1_000_000):
        ch["date"] = pd.to_datetime(ch["date"], format=FMT)
        ch["jour"] = ch["date"].dt.normalize()
        ch["off"] = ((ch["date"].dt.hour < H0) | (ch["date"].dt.hour >= H1)).astype("int8")
        parts.append(fn(ch))
    d = pd.concat(parts)
    return d.groupby(level=["user", "jour"]).sum()

def f_logon(ch):
    ch = ch[ch.activity == "Logon"]
    return ch.groupby(["user", "jour"]).agg(n_logon=("pc", "size"), n_logon_off=("off", "sum"))
def f_device(ch):
    ch = ch[ch.activity == "Connect"]
    return ch.groupby(["user", "jour"]).agg(n_usb=("pc", "size"), n_usb_off=("off", "sum"))
def f_email(ch):
    ch = ch.rename(columns={ATT: "attachments"})
    for col in ("to", "cc", "bcc"): ch[col] = ch[col].fillna("")
    ext = (ch["to"] + ";" + ch["cc"] + ";" + ch["bcc"]).str.contains("@(?!" + DOMAINE_INTERNE.replace(".", "\\.") + ")", regex=True)
    ch = ch.assign(ext=ext.astype("int8"), pj=(pd.to_numeric(ch["attachments"], errors="coerce").fillna(0) > 0).astype("int8"),
                   taille=pd.to_numeric(ch["size"], errors="coerce").fillna(0) / 1e3)
    return ch.groupby(["user", "jour"]).agg(n_mail=("pc", "size"), n_mail_off=("off", "sum"),
                                            n_mail_ext=("ext", "sum"), n_mail_pj=("pj", "sum"), mail_ko=("taille", "sum"))
def f_file(ch):
    return ch.groupby(["user", "jour"]).agg(n_file=("pc", "size"), n_file_off=("off", "sum"))
def f_http(ch):
    return ch.groupby(["user", "jour"]).agg(n_http=("pc", "size"), n_http_off=("off", "sum"))

ATT = [c for c in pd.read_csv(trouve("email.csv"), nrows=0).columns if "attach" in c.lower()][0]
print("Colonne des pièces jointes :", ATT)
blocs = [lire("logon.csv", ["date", "user", "pc", "activity"], f_logon),
         lire("device.csv", ["date", "user", "pc", "activity"], f_device),
         lire("email.csv", ["date", "user", "pc", "to", "cc", "bcc", "size", ATT], f_email),
         lire("file.csv", ["date", "user", "pc", "filename"], f_file)]
if AVEC_HTTP: blocs.append(lire("http.csv", ["date", "user", "pc", "url"], f_http))
D = pd.concat(blocs, axis=1).fillna(0).reset_index()
# nombre de machines différentes utilisées dans la journée
pcs = []
for ch in pd.read_csv(trouve("logon.csv"), usecols=["date", "user", "pc"], chunksize=1_000_000):
    ch["jour"] = pd.to_datetime(ch["date"], format=FMT).dt.normalize()
    pcs.append(ch.groupby(["user", "jour", "pc"]).size().reset_index()[["user", "jour", "pc"]])
npc = pd.concat(pcs).drop_duplicates().groupby(["user", "jour"]).size().rename("n_pc").reset_index()
D = D.merge(npc, on=["user", "jour"], how="left").fillna({"n_pc": 0})
VARS = [c for c in D.columns if c not in ("user", "jour")]
print(D.shape, "| employés :", D.user.nunique(), "| période :", D.jour.min().date(), "->", D.jour.max().date())
print("Variables :", VARS)

# --- Vérité terrain : jours d'initiés malveillants ------------------------------------
rep = pd.read_csv(trouve("insiders.csv"))
rep.columns = [x.strip().lower() for x in rep.columns]
print("Colonnes du fichier de réponses :", list(rep.columns))
print(rep.head(3).to_string())
col_ds = next((c for c in rep.columns if "dataset" in c), None)
if col_ds: rep = rep[rep[col_ds].astype(str).str.contains(r"4\.2")]
for k in ("user", "start", "end"):
    assert k in rep.columns, "Colonne '%s' absente : adapte le nom ci-dessus à ton fichier insiders.csv" % k
rep["start"] = pd.to_datetime(rep["start"]); rep["end"] = pd.to_datetime(rep["end"])
rep["j0"] = rep["start"].dt.normalize(); rep["j1"] = rep["end"].dt.normalize()
col_sc = next((c for c in rep.columns if "scenario" in c), None)
rep["scenario"] = rep[col_sc].astype(str) if col_sc else "?"
print("Initiés r4.2 :", rep.user.nunique(), "| par scénario :", rep.groupby("scenario").user.nunique().to_dict())

D["mal"] = 0; D["scen"] = ""
for _, r in rep.iterrows():
    m = (D.user == r.user) & (D.jour >= r.j0) & (D.jour <= r.j1)
    D.loc[m, "mal"] = 1; D.loc[m, "scen"] = r.scenario
print("Jours employé malveillants :", int(D.mal.sum()), "sur", len(D), "(%.3f %%)" % (100 * D.mal.mean()))

# --- Découpage chronologique et variables ------------------------------------------------
T_SPLIT = D.loc[D.mal == 0, "jour"].quantile(FRAC_APP)
D["train"] = ((D.mal == 0) & (D.jour < T_SPLIT)).astype(int)
D["test"] = (((D.mal == 0) & (D.jour >= T_SPLIT)) | (D.mal == 1)).astype(int)
print("Coupure :", T_SPLIT.date(), "| entraînement :", int(D.train.sum()), "| test :", int(D.test.sum()), "dont malveillants", int(D.mal.sum()))

L = np.log1p(D[VARS].clip(lower=0))
# Jeu G : valeurs brutes (échelle globale)
XG = L.values.astype("float32")
# Jeu U : écart à ses propres habitudes (moyenne et écart-type de l'employé sur ses jours d'entraînement)
tr = D.train == 1
mu_u = L[tr].groupby(D.user[tr]).mean(); sd_u = L[tr].groupby(D.user[tr]).std()
mu_g = L[tr].mean(); sd_g = L[tr].std() + 1e-6
mu = mu_u.reindex(D.user).values; sd = sd_u.reindex(D.user).values
mu = np.where(np.isnan(mu), mu_g.values, mu)
sd = np.where(np.isnan(sd) | (sd < 0.25), np.maximum(sd_g.values, 0.25), sd)     # plancher : évite les divisions par ~0
XU = np.clip((L.values - mu) / sd, -10, 10).astype("float32")
XGU = np.hstack([XG, XU])
JEUX = {"G global (valeurs brutes)": XG, "U par employé (écart à ses habitudes)": XU, "G+U": XGU}
y = D.mal.values; itr = np.where(D.train == 1)[0]; ite = np.where(D.test == 1)[0]
print({k: v.shape for k, v in JEUX.items()})

import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score

def ae_scores(Xtr, Xte, seed):
    tf.keras.utils.set_random_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    d = A.shape[1]; i = layers.Input((d,)); x = i
    for u in (32, 16, 8, 16, 32): x = layers.Dense(u, activation="relu")(x)
    m = Model(i, layers.Dense(d)(x)); m.compile(optimizer="adam", loss="mse")
    m.fit(A, A, epochs=EPOCHS, batch_size=512, verbose=0)
    err = lambda Z: np.mean((m.predict(Z, batch_size=4096, verbose=0) - Z) ** 2, axis=1)
    return err(A), err(B)
def if_scores(Xtr, Xte, seed):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    m = IsolationForest(n_estimators=200, max_samples=20000, random_state=seed, n_jobs=-1).fit(A)
    return -m.score_samples(A), -m.score_samples(B)

yt = y[ite]; scen_te = D.scen.values[ite]; user_te = D.user.values[ite]
p = yt.mean()
def evaluer(s_tr, s_te):
    out = {"AUC-ROC": roc_auc_score(yt, s_te), "PR-AUC": average_precision_score(yt, s_te)}
    for fpr in (0.05, 0.01, 0.001):
        thr = np.quantile(s_tr, 1 - fpr)               # seuil appris sur le normal d'entraînement
        al = s_te > thr
        out["Rappel @FPR %g%%" % (100 * fpr)] = al[yt == 1].mean()
        out["FPR réel @%g%%" % (100 * fpr)] = al[yt == 0].mean()
        if fpr == 0.01:
            out["Initiés repérés @1%"] = len(set(user_te[(al) & (yt == 1)]))
            for s in sorted(set(scen_te[yt == 1])): out["Rappel scénario %s @1%%" % s] = al[(yt == 1) & (scen_te == s)].mean()
    return out

res = []
for nom_jeu, X in JEUX.items():
    for g in SEEDS:
        a, b = ae_scores(X[itr], X[ite], g); res.append({"jeu": nom_jeu, "modèle": "AE dense", "graine": g, **evaluer(a, b)})
    a, b = if_scores(X[itr], X[ite], 0); res.append({"jeu": nom_jeu, "modèle": "Isolation Forest", "graine": 0, **evaluer(a, b)})
    print(nom_jeu, "ok")
# Règle simple : plus grand écart (en écarts-types) à ses propres habitudes, sans apprentissage
a, b = np.abs(XU[itr]).max(1), np.abs(XU[ite]).max(1)
res.append({"jeu": "U par employé (écart à ses habitudes)", "modèle": "Règle max |z|", "graine": 0, **evaluer(a, b)})
R = pd.DataFrame(res)
SORTIES = {"cert_par_graine.csv": R}
print("Part de journées malveillantes dans le test : %.3f %%  (un détecteur au hasard aurait PR-AUC ≈ %.4f)" % (100 * p, p))

# --- Synthèse -------------------------------------------------------------------------------
num = [c for c in R.columns if c not in ("jeu", "modèle", "graine")]
S = R.groupby(["jeu", "modèle"])[num].agg(["mean", "std"]).round(4)
S.columns = [" ".join(c) for c in S.columns]
SORTIES["cert_synthese.csv"] = S.reset_index()
pd.set_option("display.width", 250, "display.max_columns", 30)
cle = ["AUC-ROC mean", "PR-AUC mean", "Rappel @FPR 5% mean", "Rappel @FPR 1% mean", "Rappel @FPR 0.1% mean", "Initiés repérés @1% mean"]
print(S[[c for c in cle if c in S.columns]].to_string())
print("\nInitiés au total :", rep.user.nunique())

# --- Export ----------------------------------------------------------------------------------
os.makedirs("/content/resultats_cert", exist_ok=True)
for nom, df in SORTIES.items(): df.to_csv("/content/resultats_cert/" + nom, index=False)
rep.drop(columns=["j0", "j1"]).to_csv("/content/resultats_cert/inities_utilises.csv", index=False)
with zipfile.ZipFile("/content/resultats_cert.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob("/content/resultats_cert/*.csv"): z.write(f, os.path.basename(f))
print("Fichier à m'envoyer : /content/resultats_cert.zip")
try:
    from google.colab import files; files.download("/content/resultats_cert.zip")
except Exception: pass
