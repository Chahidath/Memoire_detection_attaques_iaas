import os, glob
# Authentification déjà faite dans la session ; sinon, décommenter la ligne suivante :
# open("/root/.kaggle/access_token","w").write("KGAT_xxxxxxxxxxxxxxxx")
!kaggle datasets download -d dhoogla/unswnb15 -p /content/unsw --unzip -q
csv = sorted(glob.glob("/content/unsw/*.csv"))
if not csv:   # repli sur un autre dépôt UNSW-NB15 si le premier est indisponible
    !kaggle datasets download -d mrwellsdavid/unsw-nb15 -p /content/unsw --unzip -q
    csv = sorted(glob.glob("/content/unsw/*.csv"))
print(csv)

import warnings, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, accuracy_score, roc_auc_score)
import tensorflow as tf
from tensorflow.keras import layers, Model
warnings.filterwarnings("ignore")
SEED = 42; np.random.seed(SEED); tf.random.set_seed(SEED)

files = sorted(glob.glob("/content/unsw/*.csv"))
train_f = [f for f in files if "train" in f.lower()]
test_f  = [f for f in files if "test" in f.lower()]
if train_f and test_f:
    df_tr = pd.read_csv(train_f[0]); df_te = pd.read_csv(test_f[0])
    df = pd.concat([df_tr, df_te], ignore_index=True)
else:
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
df.columns = [c.strip().lower() for c in df.columns]
print("Dimensions :", df.shape)
print(df.columns.tolist())

df = df.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
ycol = "label"
attack_col = "attack_cat" if "attack_cat" in df.columns else None
df[ycol] = df[ycol].astype(int)

drop = [c for c in [ycol, attack_col, "id"] if c and c in df.columns]
num = df.drop(columns=drop, errors="ignore").select_dtypes(include=[np.number])
num = num.loc[:, num.std(numeric_only=True) > 0]
FEATURES = num.columns.tolist()
X = num.values.astype("float32"); y = df[ycol].values.astype(int)
cat = df[attack_col].astype(str).values if attack_col else np.where(y==1,"attaque","normal")

idx = np.arange(len(X))
Xtr, Xte, ytr, yte, itr, ite = train_test_split(X, y, idx, test_size=0.30,
                                                 random_state=SEED, stratify=y)
cat_test = cat[ite]
scaler = StandardScaler().fit(Xtr)
Xtr = scaler.transform(Xtr).astype("float32"); Xte = scaler.transform(Xte).astype("float32")
Xtr_norm = Xtr[ytr == 0]; n = Xtr.shape[1]
print("Caractéristiques :", n, "| normal (apprentissage) :", Xtr_norm.shape)
print(pd.Series(y).value_counts().rename({0:"normal",1:"attaque"}))

def evaluer(nom, y_true, y_pred, score):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {"Modèle": nom, "Exactitude": accuracy_score(y_true, y_pred),
            "Précision": precision_score(y_true, y_pred, zero_division=0),
            "Rappel": recall_score(y_true, y_pred, zero_division=0),
            "F1": f1_score(y_true, y_pred, zero_division=0),
            "AUC-ROC": roc_auc_score(y_true, score),
            "FPR": fp/(fp+tn) if (fp+tn) else 0.0, "FNR": fn/(fn+tp) if (fn+tp) else 0.0}
def err(model, Xm):
    r = model.predict(Xm, batch_size=512, verbose=0); return np.mean(np.square(Xm-r), axis=1)
resultats = {}; preds = {}

inp = layers.Input(shape=(n,))
x = layers.Dense(64, activation="relu")(inp)
x = layers.Dense(32, activation="relu")(x)
x = layers.Dense(16, activation="relu")(x)
x = layers.Dense(32, activation="relu")(x)
x = layers.Dense(64, activation="relu")(x)
out = layers.Dense(n, activation="linear")(x)
ae = Model(inp, out); ae.compile(optimizer="adam", loss="mse")
ae.fit(Xtr_norm, Xtr_norm, epochs=20, batch_size=256, validation_split=0.1,
       shuffle=True, verbose=1)
e_n = err(ae, Xtr_norm); e_t = err(ae, Xte)
SEUIL = np.percentile(e_n, 95); p = (e_t > SEUIL).astype(int)
resultats["Auto-encodeur"] = evaluer("Auto-encodeur", yte, p, e_t); preds["Auto-encodeur"] = p

cont = min(0.49, float(ytr.mean()))      # contamination doit rester <= 0.5
iso = IsolationForest(n_estimators=200, contamination=cont,
                      random_state=SEED, n_jobs=-1).fit(Xtr)
s_iso = -iso.score_samples(Xte); p_iso = (iso.predict(Xte) == -1).astype(int)
resultats["Isolation Forest"] = evaluer("Isolation Forest", yte, p_iso, s_iso); preds["Isolation Forest"] = p_iso

# Règles : 99e percentile du normal sur quelques caractéristiques fortes si présentes
cand = ["sbytes","dbytes","rate","sload","dload","spkts","dpkts","dur"]
regles = [c for c in cand if c in FEATURES]
Xtr_df = pd.DataFrame(scaler.inverse_transform(Xtr), columns=FEATURES)
Xte_df = pd.DataFrame(scaler.inverse_transform(Xte), columns=FEATURES)
seuils = {c: np.percentile(Xtr_df.loc[ytr==0, c], 99) for c in regles}
flag = np.zeros(len(Xte_df), dtype=int); sc = np.zeros(len(Xte_df))
for c in regles:
    d = (Xte_df[c].values > seuils[c]).astype(int); flag = np.maximum(flag, d); sc += d
resultats["Règles/signatures"] = evaluer("Règles/signatures", yte, flag, sc); preds["Règles/signatures"] = flag
print("Règles sur :", regles)

ordre = ["Règles/signatures", "Isolation Forest", "Auto-encodeur"]
tab = pd.DataFrame([resultats[k] for k in ordre]).set_index("Modèle")
tab = tab[["Exactitude","Précision","Rappel","F1","AUC-ROC","FPR","FNR"]]
tab = (tab*100).round(2); tab.to_csv("resultats_unsw.csv")
print(tab.to_string()); tab

cic = {"F1": 62.90, "AUC-ROC": 87.68}     # résultats auto-encodeur sur CIC-IDS2017
unsw = {"F1": tab.loc["Auto-encodeur","F1"], "AUC-ROC": tab.loc["Auto-encodeur","AUC-ROC"]}
comp = pd.DataFrame({"CIC-IDS2017": cic, "UNSW-NB15": unsw}).T
print(comp.round(2).to_string())
ax = comp.plot(kind="bar", figsize=(6,4)); ax.set_ylabel("%")
ax.set_title("Généralisation de l'auto-encodeur : CIC-IDS2017 vs UNSW-NB15")
plt.xticks(rotation=0); plt.tight_layout(); plt.savefig("fig_generalisation.png", dpi=150); plt.show()

cats = [c for c in pd.Series(cat_test[yte==1]).value_counts().index]
carto = {nom: {c: preds[nom][cat_test==c].mean()*100 for c in cats} for nom in ordre}
carto_df = pd.DataFrame(carto).round(1); carto_df.index.name="Catégorie"
carto_df.to_csv("cartographie_unsw.csv"); print(carto_df.to_string()); carto_df

SEEDS = [0, 1, 2, 3, 4]
import time, numpy as np, pandas as pd, zipfile
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix
for v in ["Xtr","Xte","ytr","yte","Xtr_norm","n","cat_test"]:
    assert v in globals(), "Variable manquante : %s -> exécute d'abord TOUT le notebook UNSW dans cette session." % v
SORTIES = {}

def metriques(y_true, pred, score=None):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0,1]).ravel()
    r = {"Exactitude": (tp+tn)/len(y_true), "Précision": precision_score(y_true, pred, zero_division=0),
         "Rappel": recall_score(y_true, pred, zero_division=0), "F1": f1_score(y_true, pred, zero_division=0),
         "FPR": fp/(fp+tn) if (fp+tn) else 0.0}
    r["AUC-ROC"] = roc_auc_score(y_true, score) if score is not None else np.nan
    return r

p = yte.mean()
print("Proportion d'attaques dans le test : %.2f %%" % (100*p))
triv = {"Exactitude": p, "Précision": p, "Rappel": 1.0, "F1": 2*p/(1+p), "FPR": 1.0}
print("Détecteur trivial :", {k: round(100*float(v), 2) for k, v in triv.items()})
SORTIES["unsw_trivial.csv"] = pd.DataFrame([triv], index=["Trivial"]).mul(100).round(2)

def un_ae(seed):
    tf.keras.utils.set_random_seed(seed)
    inp = layers.Input(shape=(n,))
    x = layers.Dense(64, activation="relu")(inp); x = layers.Dense(32, activation="relu")(x)
    x = layers.Dense(16, activation="relu")(x);   x = layers.Dense(32, activation="relu")(x)
    x = layers.Dense(64, activation="relu")(x);   out = layers.Dense(n, activation="linear")(x)
    m = Model(inp, out); m.compile(optimizer="adam", loss="mse")
    t0 = time.perf_counter()
    m.fit(Xtr_norm, Xtr_norm, epochs=20, batch_size=256, validation_split=0.1, shuffle=True, verbose=0)
    tt = time.perf_counter() - t0
    err = lambda X: np.mean((X - m.predict(X, batch_size=512, verbose=0)) ** 2, axis=1)
    e_te = err(Xte); pred = (e_te > np.percentile(err(Xtr_norm), 95)).astype(int)
    r = metriques(yte, pred, e_te); r["t_train_s"] = tt; r["graine"] = seed; return r

brut = pd.DataFrame([un_ae(s) for s in SEEDS])
for _, r in brut.iterrows(): print("graine", int(r["graine"]), "F1 = %.2f %%  AUC = %.2f %%" % (100*r["F1"], 100*r["AUC-ROC"]))
cols = ["Exactitude", "Précision", "Rappel", "F1", "AUC-ROC", "FPR"]
print("\nAuto-encodeur UNSW-NB15, moyenne ± écart-type (%) :")
res = (brut[cols].mean()*100).round(2).astype(str) + " ± " + (brut[cols].std(ddof=1)*100).round(2).astype(str)
print(res.to_string()); SORTIES["unsw_graines_brut.csv"] = brut; SORTIES["unsw_graines_resume.csv"] = res.to_frame("AE dense")

isoN = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1).fit(Xtr_norm)
thr = np.percentile(-isoN.score_samples(Xtr_norm), 95)
s_isoN = -isoN.score_samples(Xte); r_isoN = metriques(yte, (s_isoN > thr).astype(int), s_isoN)

cont = min(0.49, float(ytr.mean()))
isoT = IsolationForest(n_estimators=200, contamination=cont, random_state=42, n_jobs=-1).fit(Xtr)
s_isoT = -isoT.score_samples(Xte); r_isoT = metriques(yte, (isoT.predict(Xte) == -1).astype(int), s_isoT)

rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42).fit(Xtr, ytr)
r_rf = metriques(yte, rf.predict(Xte), rf.predict_proba(Xte)[:, 1])
tab = pd.DataFrame([r_isoT, r_isoN, r_rf], index=["Forêt d'isolation (protocole du mémoire : tout l'apprentissage)",
                   "Forêt d'isolation (normal seul)", "Random Forest (supervisé, borne haute)"]).mul(100).round(2)
print(tab.to_string()); SORTIES["unsw_isolation_RF.csv"] = tab

for nom, df in SORTIES.items(): df.to_csv(nom)
with zipfile.ZipFile("resultats_complements_UNSW.zip", "w") as z:
    for nom in SORTIES: z.write(nom)
print("Créé : resultats_complements_UNSW.zip")
try:
    from google.colab import files; files.download("resultats_complements_UNSW.zip")
except Exception: print("Télécharge le zip depuis le panneau de fichiers à gauche.")
