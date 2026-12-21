import os, glob, warnings, numpy as np, pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, accuracy_score, roc_auc_score, roc_curve)
import tensorflow as tf
from tensorflow.keras import layers, Model

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED); tf.random.set_seed(SEED)

DATA_DIR = "/content/cicids2017"   # dossier où le jeu est téléchargé puis lu
SAMPLE_SIZE = 200_000              # échantillon global (None = tout)
SEQ_SAMPLE = 60_000               # sous-échantillon pour les modèles séquentiels (plus coûteux)
EPOCHS_DENSE = 20
EPOCHS_SEQ = 12

import subprocess

# >>> COLLER ICI VOTRE TOKEN KAGGLE (il commence par KGAT_) <<<
TOKEN = "KGAT_xxxxxxxxxxxxxxxx"

os.makedirs("/root/.kaggle", exist_ok=True)
with open("/root/.kaggle/access_token", "w") as f:
    f.write(TOKEN)
os.chmod("/root/.kaggle/access_token", 0o600)

def csv_presents():
    return glob.glob(os.path.join(DATA_DIR, "**", "*.csv"), recursive=True)

for slug in ["chethuhn/network-intrusion-dataset", "cicdataset/cicids2017"]:
    if csv_presents():
        break
    print("Téléchargement :", slug)
    subprocess.run(["kaggle", "datasets", "download", "-d", slug,
                    "-p", DATA_DIR, "--unzip", "-q"])
print(len(csv_presents()), "fichiers CSV disponibles dans", DATA_DIR)

from collections import Counter
# Recherche des CSV (sous-dossiers compris) ; on retient le dossier qui en contient le plus
tous = glob.glob(os.path.join(DATA_DIR, "**", "*.csv"), recursive=True)
dossier = Counter(os.path.dirname(f) for f in tous).most_common(1)[0][0]
csv_files = sorted(f for f in tous if os.path.dirname(f) == dossier)
print(len(csv_files), "fichiers CSV dans", dossier)
df = pd.concat((pd.read_csv(f, low_memory=False) for f in csv_files), ignore_index=True)
df.columns = df.columns.str.strip()
df = df.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
if SAMPLE_SIZE and len(df) > SAMPLE_SIZE:
    df = df.sample(n=SAMPLE_SIZE, random_state=SEED).reset_index(drop=True)

df["Label"] = df["Label"].astype(str).str.strip()
df["y"] = (df["Label"].str.upper() != "BENIGN").astype(int)   # 0 = normal, 1 = attaque
print("Dimensions :", df.shape)
print(df["y"].value_counts().rename({0: "normal", 1: "attaque"}))
print("\nTypes d'attaques :")
print(df.loc[df.y == 1, "Label"].value_counts())

num = df.select_dtypes(include=[np.number]).drop(columns=["y"], errors="ignore")
num = num.loc[:, num.std(numeric_only=True) > 0]
FEATURES = num.columns.tolist()
X = num.values.astype("float32")
y = df["y"].values.astype(int)
label_detail = df["Label"].values

idx = np.arange(len(X))
Xtr, Xte, ytr, yte, itr, ite = train_test_split(
    X, y, idx, test_size=0.30, random_state=SEED, stratify=y)
label_test = label_detail[ite]            # type d'attaque des échantillons de test

scaler = StandardScaler().fit(Xtr)
Xtr = scaler.transform(Xtr).astype("float32")
Xte = scaler.transform(Xte).astype("float32")
Xtr_norm = Xtr[ytr == 0]                   # trafic normal uniquement (apprentissage non supervisé)
n = Xtr.shape[1]
print("Caractéristiques :", n, "| apprentissage normal :", Xtr_norm.shape)

def erreur(model, X, seq=False):
    Xin = X.reshape((X.shape[0], X.shape[1], 1)) if seq else X
    recon = model.predict(Xin, batch_size=512, verbose=0)
    recon = recon.reshape(X.shape[0], -1)
    return np.mean(np.square(X - recon), axis=1)

def evaluer(nom, y_true, y_pred, score):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "Modèle": nom,
        "Exactitude": accuracy_score(y_true, y_pred),
        "Précision": precision_score(y_true, y_pred, zero_division=0),
        "Rappel": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC-ROC": roc_auc_score(y_true, score),
        "FPR": fp / (fp + tn) if (fp + tn) else 0.0,
        "FNR": fn / (fn + tp) if (fn + tp) else 0.0,
    }

def seuil_et_pred(err_norm, err_test, pct=95):
    s = np.percentile(err_norm, pct)
    return (err_test > s).astype(int), s

resultats = {}       # nom -> dict de métriques
scores = {}          # nom -> score d'anomalie sur le test (pour cartographie/robustesse)
preds = {}           # nom -> prédiction binaire sur le test

inp = layers.Input(shape=(n,))
x = layers.Dense(64, activation="relu")(inp)
x = layers.Dense(32, activation="relu")(x)
x = layers.Dense(16, activation="relu")(x)
x = layers.Dense(32, activation="relu")(x)
x = layers.Dense(64, activation="relu")(x)
out = layers.Dense(n, activation="linear")(x)
ae = Model(inp, out); ae.compile(optimizer="adam", loss="mse")
h_ae = ae.fit(Xtr_norm, Xtr_norm, epochs=EPOCHS_DENSE, batch_size=256,
              validation_split=0.1, shuffle=True, verbose=1)

err_n = erreur(ae, Xtr_norm); err_t = erreur(ae, Xte)
p, _ = seuil_et_pred(err_n, err_t)
resultats["AE dense"] = evaluer("AE dense", yte, p, err_t)
scores["AE dense"] = err_t; preds["AE dense"] = p

ae.summary()

plt.figure(figsize=(7, 4))
plt.plot(h_ae.history["loss"], label="apprentissage")
plt.plot(h_ae.history["val_loss"], label="validation")
plt.xlabel("Époque"); plt.ylabel("Perte (MSE)")
plt.title("Courbe d'apprentissage de l'auto-encodeur")
plt.legend(); plt.tight_layout(); plt.show()

e_n = erreur(ae, Xtr_norm); e_t = erreur(ae, Xte)
_, SEUIL = seuil_et_pred(e_n, e_t)
print("Seuil (95e centile du trafic normal) :", SEUIL)
bins = np.linspace(0, np.percentile(e_t, 99), 60)
plt.figure(figsize=(7, 4))
plt.hist(e_t[yte == 1], bins=bins, alpha=0.6, label="attaque", color="tab:orange")
plt.hist(e_t[yte == 0], bins=bins, alpha=0.6, label="normal", color="tab:blue")
plt.axvline(SEUIL, color="red", linestyle="--", label="seuil")
plt.yscale("log")
plt.xlabel("Erreur de reconstruction"); plt.ylabel("Nombre d'échantillons (échelle log)")
plt.title("Distribution des erreurs : normal contre attaque")
plt.legend(); plt.tight_layout(); plt.show()

fpr, tpr, _ = roc_curve(yte, e_t)
plt.figure(figsize=(5, 4.5))
plt.plot(fpr, tpr, label="AE dense (AUC = %.4f)" % roc_auc_score(yte, e_t))
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("Taux de faux positifs"); plt.ylabel("Taux de vrais positifs")
plt.title("Courbe ROC de l'auto-encodeur")
plt.legend(); plt.tight_layout(); plt.show()

rng = np.random.RandomState(SEED)
sel = rng.choice(len(Xtr_norm), size=min(SEQ_SAMPLE, len(Xtr_norm)), replace=False)
Xtr_seq = Xtr_norm[sel].reshape((-1, n, 1))

inp = layers.Input(shape=(n, 1))
e = layers.LSTM(32, activation="tanh")(inp)
e = layers.RepeatVector(n)(e)
d = layers.LSTM(32, activation="tanh", return_sequences=True)(e)
out = layers.TimeDistributed(layers.Dense(1))(d)
lstm = Model(inp, out); lstm.compile(optimizer="adam", loss="mse")
h_lstm = lstm.fit(Xtr_seq, Xtr_seq, epochs=EPOCHS_SEQ, batch_size=256,
                  validation_split=0.1, shuffle=True, verbose=1)

err_n = erreur(lstm, Xtr_norm[sel], seq=True); err_t = erreur(lstm, Xte, seq=True)
p, _ = seuil_et_pred(err_n, err_t)
resultats["AE LSTM"] = evaluer("AE LSTM", yte, p, err_t)
scores["AE LSTM"] = err_t; preds["AE LSTM"] = p

def bloc_transformer(x, d_model=16, heads=2, ff=32):
    att = layers.MultiHeadAttention(num_heads=heads, key_dim=d_model)(x, x)
    x = layers.LayerNormalization()(x + att)
    f = layers.Dense(ff, activation="relu")(x)
    f = layers.Dense(d_model)(f)
    return layers.LayerNormalization()(x + f)

inp = layers.Input(shape=(n, 1))
x = layers.Dense(16)(inp)                 # projection vers d_model
x = bloc_transformer(x)
x = bloc_transformer(x)
x = layers.Flatten()(x)
x = layers.Dense(64, activation="relu")(x)
out = layers.Dense(n, activation="linear")(x)
trf = Model(inp, out); trf.compile(optimizer="adam", loss="mse")

Xtr_seq2 = Xtr_norm[sel].reshape((-1, n, 1))
h_trf = trf.fit(Xtr_seq2, Xtr_norm[sel], epochs=EPOCHS_SEQ, batch_size=256,
                validation_split=0.1, shuffle=True, verbose=1)

def err_trf(X):
    recon = trf.predict(X.reshape((-1, n, 1)), batch_size=512, verbose=0)
    return np.mean(np.square(X - recon), axis=1)
err_n = err_trf(Xtr_norm[sel]); err_t = err_trf(Xte)
p, _ = seuil_et_pred(err_n, err_t)
resultats["AE Transformer"] = evaluer("AE Transformer", yte, p, err_t)
scores["AE Transformer"] = err_t; preds["AE Transformer"] = p

# Caractéristiques couramment discriminantes dans CIC-IDS2017
candidats = ["Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s",
             "Flow Duration", "Total Fwd Packets", "SYN Flag Count",
             "Total Length of Fwd Packets", "Destination Port"]
regles = [c for c in candidats if c in FEATURES]
print("Règles construites sur :", regles)

Xtr_df = pd.DataFrame(scaler.inverse_transform(Xtr), columns=FEATURES)
Xte_df = pd.DataFrame(scaler.inverse_transform(Xte), columns=FEATURES)
seuils = {c: np.percentile(Xtr_df.loc[ytr == 0, c], 99) for c in regles}

flag = np.zeros(len(Xte_df), dtype=int)
score_regles = np.zeros(len(Xte_df), dtype=float)
for c in regles:
    depasse = (Xte_df[c].values > seuils[c]).astype(int)
    flag = np.maximum(flag, depasse)
    score_regles += depasse            # nombre de règles déclenchées = score d'anomalie
resultats["Règles/signatures"] = evaluer("Règles/signatures", yte, flag, score_regles)
scores["Règles/signatures"] = score_regles; preds["Règles/signatures"] = flag

iso = IsolationForest(n_estimators=200, contamination=float(ytr.mean()),
                      random_state=SEED, n_jobs=-1).fit(Xtr)
s_iso = -iso.score_samples(Xte)
p_iso = (iso.predict(Xte) == -1).astype(int)
resultats["Isolation Forest"] = evaluer("Isolation Forest", yte, p_iso, s_iso)
scores["Isolation Forest"] = s_iso; preds["Isolation Forest"] = p_iso

ordre = ["Règles/signatures", "Isolation Forest", "AE dense", "AE LSTM", "AE Transformer"]
tab = pd.DataFrame([resultats[k] for k in ordre]).set_index("Modèle")
tab = tab[["Exactitude", "Précision", "Rappel", "F1", "AUC-ROC", "FPR", "FNR"]]
tab = (tab * 100).round(2)
tab.to_csv("resultats_comparatif.csv")
print(tab.to_string())
tab

# Figure : comparaison des F1 et AUC
fig, ax = plt.subplots(figsize=(8, 4.5))
tab[["F1", "AUC-ROC"]].plot(kind="bar", ax=ax)
ax.set_ylabel("Pourcentage"); ax.set_title("Comparaison des modèles (F1 et AUC-ROC)")
ax.set_xticklabels(tab.index, rotation=20, ha="right")
plt.tight_layout(); plt.savefig("fig_comparatif.png", dpi=150); plt.show()

types = [t for t in pd.Series(label_test[yte == 1]).value_counts().index]
carto = {}
for nom in ordre:
    p = preds[nom]
    carto[nom] = {t: p[(label_test == t)].mean() for t in types}
carto_df = (pd.DataFrame(carto) * 100).round(1)
carto_df.index.name = "Type d'attaque"
carto_df.to_csv("cartographie_attaques.csv")
print(carto_df.to_string())
carto_df

fig, ax = plt.subplots(figsize=(9, max(4, 0.5 * len(types))))
im = ax.imshow(carto_df.values, aspect="auto", cmap="viridis", vmin=0, vmax=100)
ax.set_xticks(range(len(ordre))); ax.set_xticklabels(ordre, rotation=25, ha="right")
ax.set_yticks(range(len(carto_df.index))); ax.set_yticklabels(carto_df.index)
for i in range(len(carto_df.index)):
    for j in range(len(ordre)):
        ax.text(j, i, f"{carto_df.values[i, j]:.0f}", ha="center", va="center",
                color="white", fontsize=8)
plt.colorbar(im, label="Taux de détection (%)")
ax.set_title("Cartographie : taux de détection par type d'attaque et par modèle")
plt.tight_layout(); plt.savefig("fig_cartographie.png", dpi=150); plt.show()

def rappel_sous_bruit(nom, model, seq=False, is_iso=False, is_rule=False, sigmas=(0,0.5,1,2,3)):
    att = Xte[yte == 1]
    rappels = []
    for s in sigmas:
        Xp = att + np.random.RandomState(SEED).normal(0, s, att.shape).astype("float32")
        if is_iso:
            pr = (model.predict(Xp) == -1).astype(int)
        elif is_rule:
            Xp_df = pd.DataFrame(scaler.inverse_transform(Xp), columns=FEATURES)
            f = np.zeros(len(Xp_df), dtype=int)
            for c in regles:
                f = np.maximum(f, (Xp_df[c].values > seuils[c]).astype(int))
            pr = f
        else:
            e = erreur(model, Xp, seq=seq)
            e_ref = erreur(model, Xtr_norm[sel] if seq else Xtr_norm, seq=seq)
            pr = (e > np.percentile(e_ref, 95)).astype(int)
        rappels.append(pr.mean() * 100)
    return rappels

sigmas = (0, 0.5, 1, 2, 3)
courbes = {
    "AE dense": rappel_sous_bruit("AE dense", ae, sigmas=sigmas),
    "AE LSTM": rappel_sous_bruit("AE LSTM", lstm, seq=True, sigmas=sigmas),
    "Isolation Forest": rappel_sous_bruit("Isolation Forest", iso, is_iso=True, sigmas=sigmas),
    "Règles/signatures": rappel_sous_bruit("Règles", None, is_rule=True, sigmas=sigmas),
}
plt.figure(figsize=(7, 4.5))
for nom, r in courbes.items():
    plt.plot(sigmas, r, marker="o", label=nom)
plt.xlabel("Amplitude du bruit (écart-type)"); plt.ylabel("Rappel (%)")
plt.title("Robustesse : rappel en fonction du bruit adverse")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("fig_robustesse.png", dpi=150); plt.show()
pd.DataFrame(courbes, index=[f"sigma={s}" for s in sigmas]).round(1)

# --- Réglages (réduire si Colab est trop lent) ---------------------------------
SEEDS = [0, 1, 2, 3, 4]        # 5 graines ; 10 si tu as le temps
AVEC_TRANSFORMER = True        # mets False si trop long
EPOCHS_DENSE_C, EPOCHS_SEQ_C = 20, 12   # identiques au notebook principal

import time, os, psutil, subprocess, numpy as np, pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix

for v in ["Xtr","Xte","ytr","yte","Xtr_norm","sel","n","label_test","preds","FEATURES"]:
    assert v in globals(), "Variable manquante : %s -> exécute d'abord TOUT le notebook principal dans cette session." % v
RAM = lambda: psutil.Process(os.getpid()).memory_info().rss / 1e6
SORTIES = {}      # nom de fichier -> DataFrame, exportés à la fin
print("Test :", len(yte), "flux dont", int(yte.sum()), "attaques (%.2f %%)" % (100*yte.mean()))

def metriques(y_true, pred, score=None):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0,1]).ravel()
    r = {"F1": f1_score(y_true, pred, zero_division=0), "Précision": precision_score(y_true, pred, zero_division=0),
         "Rappel": recall_score(y_true, pred, zero_division=0), "FPR": fp/(fp+tn) if (fp+tn) else 0.0}
    r["AUC-ROC"] = roc_auc_score(y_true, score) if score is not None else np.nan
    return r

def build_dense():
    inp = layers.Input(shape=(n,))
    x = layers.Dense(64, activation="relu")(inp); x = layers.Dense(32, activation="relu")(x)
    x = layers.Dense(16, activation="relu")(x);   x = layers.Dense(32, activation="relu")(x)
    x = layers.Dense(64, activation="relu")(x);   out = layers.Dense(n, activation="linear")(x)
    m = Model(inp, out); m.compile(optimizer="adam", loss="mse"); return m

def build_lstm():
    inp = layers.Input(shape=(n, 1))
    e = layers.LSTM(32, activation="tanh")(inp); e = layers.RepeatVector(n)(e)
    d = layers.LSTM(32, activation="tanh", return_sequences=True)(e)
    out = layers.TimeDistributed(layers.Dense(1))(d)
    m = Model(inp, out); m.compile(optimizer="adam", loss="mse"); return m

def bloc(x, d_model=16, heads=2, ff=32):
    att = layers.MultiHeadAttention(num_heads=heads, key_dim=d_model)(x, x)
    x = layers.LayerNormalization()(x + att)
    f = layers.Dense(ff, activation="relu")(x); f = layers.Dense(d_model)(f)
    return layers.LayerNormalization()(x + f)

def build_trf():
    inp = layers.Input(shape=(n, 1)); x = layers.Dense(16)(inp)
    x = bloc(x); x = bloc(x); x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x); out = layers.Dense(n, activation="linear")(x)
    m = Model(inp, out); m.compile(optimizer="adam", loss="mse"); return m

p = yte.mean()
triv = {"Exactitude": p, "Précision": p, "Rappel": 1.0, "F1": 2*p/(1+p), "FPR": 1.0}
print("Détecteur trivial (tout = attaque) :", {k: round(100*float(v), 2) for k, v in triv.items()})
SORTIES["trivial.csv"] = pd.DataFrame([triv], index=["Trivial"]).mul(100).round(2)

types = list(pd.Series(label_test[yte == 1]).value_counts().index)
eff = pd.DataFrame({"n test": [int((label_test == t).sum()) for t in types]}, index=types)
eff.index.name = "Type d'attaque"; print(eff.to_string()); SORTIES["effectifs_test.csv"] = eff

def une_execution(nom, seed):
    tf.keras.utils.set_random_seed(seed)
    seq = nom != "AE dense"
    X_app = Xtr_norm[sel] if seq else Xtr_norm
    m = {"AE dense": build_dense, "AE LSTM": build_lstm, "AE Transformer": build_trf}[nom]()
    Xin = X_app.reshape((-1, n, 1)) if seq else X_app
    cible = Xin if nom == "AE LSTM" else X_app
    epochs = EPOCHS_DENSE_C if nom == "AE dense" else EPOCHS_SEQ_C
    t0 = time.perf_counter(); r0 = RAM()
    m.fit(Xin, cible, epochs=epochs, batch_size=256, validation_split=0.1, shuffle=True, verbose=0)
    t_train = time.perf_counter() - t0; dram = RAM() - r0
    def err(X):
        Xi = X.reshape((-1, n, 1)) if seq else X
        rec = m.predict(Xi, batch_size=512, verbose=0).reshape(len(X), -1)
        return np.mean((X - rec) ** 2, axis=1)
    e_ref = err(X_app)
    t1 = time.perf_counter(); e_te = err(Xte); t_inf = time.perf_counter() - t1
    pred = (e_te > np.percentile(e_ref, 95)).astype(int)
    r = metriques(yte, pred, e_te)
    r.update({"t_train_s": t_train, "t_infer_ms_par_1000": 1e6 * t_inf / len(Xte), "params": m.count_params(), "dRAM_Mo": dram})
    return r

MODELES = ["AE dense", "AE LSTM"] + (["AE Transformer"] if AVEC_TRANSFORMER else [])
brut = []
for nom in MODELES:
    for s in SEEDS:
        r = une_execution(nom, s); r["Modèle"] = nom; r["graine"] = s; brut.append(r)
        print(nom, "graine", s, "F1 = %.2f %%  AUC = %.2f %%  (%.0f s)" % (100*r["F1"], 100*r["AUC-ROC"], r["t_train_s"]), flush=True)
brut = pd.DataFrame(brut); SORTIES["graines_brut.csv"] = brut

cols = ["F1", "Précision", "Rappel", "AUC-ROC", "FPR"]
moy = brut.groupby("Modèle")[cols].mean() * 100
ec  = brut.groupby("Modèle")[cols].std(ddof=1) * 100
resume = moy.round(2).astype(str) + " ± " + ec.round(2).astype(str)
print("Moyenne ± écart-type sur", len(SEEDS), "graines (en %) :"); print(resume.to_string())
SORTIES["graines_resume.csv"] = resume

if "AE Transformer" in MODELES:
    d = (brut[brut["Modèle"]=="AE Transformer"].set_index("graine")["F1"] - brut[brut["Modèle"]=="AE dense"].set_index("graine")["F1"]) * 100
    print("\nÉcart de F1 Transformer - dense (points), par graine :", d.round(2).tolist())
    print("moyenne = %.2f ; écart-type = %.2f" % (d.mean(), d.std(ddof=1)))

perf = brut.groupby("Modèle")[["params", "t_train_s", "t_infer_ms_par_1000", "dRAM_Mo"]].mean().round(2)
perf.columns = ["Paramètres", "Entraînement (s)", "Inférence (ms / 1000 flux)", "Mémoire ajoutée (Mo)"]
print("\n", perf.to_string()); SORTIES["temps_memoire.csv"] = perf
mat = subprocess.run("nvidia-smi -L; lscpu | grep 'Model name'; free -h | head -2", shell=True, capture_output=True, text=True).stdout
print(mat); open("materiel.txt", "w").write(mat)

iso_res = []
for s in SEEDS:
    iso_s = IsolationForest(n_estimators=200, contamination=float(ytr.mean()), random_state=s, n_jobs=-1).fit(Xtr)
    iso_res.append(metriques(yte, (iso_s.predict(Xte) == -1).astype(int), -iso_s.score_samples(Xte)))
iso_df = pd.DataFrame(iso_res) * 100
print("Forêt d'isolation (protocole du mémoire), moyenne ± écart-type :")
print((iso_df.mean().round(2).astype(str) + " ± " + iso_df.std(ddof=1).round(2).astype(str)).to_string())

isoN = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1).fit(Xtr_norm)
thr = np.percentile(-isoN.score_samples(Xtr_norm), 95)
s_isoN = -isoN.score_samples(Xte); p_isoN = (s_isoN > thr).astype(int)
r_isoN = metriques(yte, p_isoN, s_isoN)
print("\nForêt d'isolation entraînée sur le normal seul :", {k: round(100*float(v), 2) for k, v in r_isoN.items()})

t0 = time.perf_counter()
rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42).fit(Xtr, ytr)
t_rf = time.perf_counter() - t0
p_rf = rf.predict(Xte); s_rf = rf.predict_proba(Xte)[:, 1]
r_rf = metriques(yte, p_rf, s_rf)
print("Random Forest (supervisé) :", {k: round(100*float(v), 2) for k, v in r_rf.items()}, "| entraînement %.1f s" % t_rf)
SORTIES["isolation_graines.csv"] = iso_df.round(2)
SORTIES["isolation_normal_seul_et_RF.csv"] = pd.DataFrame([r_isoN, r_rf], index=["Forêt d'isolation (normal seul)", "Random Forest (supervisé)"]).mul(100).round(2)

lab = np.asarray(label_test).astype(str)
att = (yte == 1)
dos = att & np.array([("DoS" in l) or ("DDoS" in l) for l in lab])
aut = att & ~dos
print("Attaques du test : DoS/DDoS =", int(dos.sum()), "| autres =", int(aut.sum()), "| normal =", int((yte==0).sum()))

def composition(nom, pred):
    tp_d, tp_a = int(pred[dos].sum()), int(pred[aut].sum())
    sous = (yte == 0) | aut                       # normal + attaques hors DoS
    r = metriques(yte[sous], pred[sous])
    return {"Modèle": nom, "attaques détectées": tp_d + tp_a,
            "part DoS/DDoS parmi les détections (%)": round(100 * tp_d / max(tp_d + tp_a, 1), 2),
            "rappel DoS/DDoS (%)": round(100 * tp_d / dos.sum(), 2),
            "rappel hors DoS (%)": round(100 * tp_a / aut.sum(), 2),
            "précision hors DoS (%)": round(100 * r["Précision"], 2), "F1 hors DoS (%)": round(100 * r["F1"], 2)}

lignes = [composition("AE dense (graine 42, notebook principal)", preds["AE dense"]),
          composition("Forêt d'isolation (normal seul)", p_isoN),
          composition("Random Forest (supervisé)", p_rf)]
for k in ["AE LSTM", "AE Transformer", "Règles/signatures", "Isolation Forest"]:
    if k in preds: lignes.append(composition(k + " (notebook principal)", preds[k]))
comp = pd.DataFrame(lignes).set_index("Modèle"); print(comp.to_string())
SORTIES["composition_detections.csv"] = comp

types = list(pd.Series(label_test[yte == 1]).value_counts().index)
carto = pd.DataFrame({"n test": [int((label_test == t).sum()) for t in types],
                      "AE dense (%)": [round(100 * preds["AE dense"][label_test == t].mean(), 1) for t in types],
                      "Random Forest (%)": [round(100 * p_rf[label_test == t].mean(), 1) for t in types]}, index=types)
carto.index.name = "Type d'attaque"; print(carto.to_string()); SORTIES["cartographie_rf_vs_ae.csv"] = carto

import zipfile
for nom, df in SORTIES.items(): df.to_csv(nom)
with zipfile.ZipFile("resultats_complements_CIC.zip", "w") as z:
    for nom in list(SORTIES) + ["materiel.txt"]: z.write(nom)
print("Créé : resultats_complements_CIC.zip  (", len(SORTIES), "tableaux )")
try:
    from google.colab import files; files.download("resultats_complements_CIC.zip")
except Exception as e: print("Télécharge le zip depuis le panneau de fichiers à gauche.")
