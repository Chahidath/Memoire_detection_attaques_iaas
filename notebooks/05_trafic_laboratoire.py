!pip install scapy -q
import glob
PCAPS = sorted(glob.glob("/content/*.pcap"))
print("Captures trouvées :")
for p in PCAPS: print("  ", p)
assert PCAPS, "Depose au moins un fichier .pcap dans /content"
print(len(PCAPS), "capture(s) prete(s)")

SERVER = "172.24.4.224"      # serveur cible (on ne garde que le trafic vers lui)
ATTAQUANT = "192.168.50.10"  # source considérée comme attaquante (pour l'évaluation)
BIN = 10                     # regroupement temporel des flux, en secondes

import numpy as np, pandas as pd
from collections import defaultdict
from scapy.all import rdpcap, IP, TCP

def extraire(paths, server, bin_s=10):
    bins = defaultdict(lambda: {"n":0,"oct":0,"tail":[],"dp":set(),"sp":set(),"syn":0,"p80":0,"p22":0,"src":None})
    for path in paths:
        for p in rdpcap(path):
            if IP not in p or TCP not in p: continue
            ip, tc = p[IP], p[TCP]
            if ip.dst != server: continue
            b = (ip.src, int(float(p.time)//bin_s))
            d = bins[b]; d["src"] = ip.src
            d["n"] += 1; d["oct"] += len(p); d["tail"].append(len(p))
            d["dp"].add(int(tc.dport)); d["sp"].add(int(tc.sport))
            if int(tc.flags) & 0x02: d["syn"] += 1
            if int(tc.dport) == 80: d["p80"] += 1
            if int(tc.dport) == 22: d["p22"] += 1
    lignes = []
    for (src, bid), d in bins.items():
        t = d["tail"]
        lignes.append({"src":src,"n_pkts":d["n"],"n_octets":d["oct"],
            "taille_moy":float(np.mean(t)),"taille_std":float(np.std(t)),
            "n_dports":len(d["dp"]),"n_sports":len(d["sp"]),
            "syn":d["syn"],"frac80":d["p80"]/d["n"],"frac22":d["p22"]/d["n"]})
    return pd.DataFrame(lignes)

flux = extraire(PCAPS, SERVER, BIN)
flux["attaque"] = (flux["src"] == ATTAQUANT).astype(int)
print("Flux extraits :", flux.shape)
print(flux["attaque"].value_counts().rename({0:"normal (postes)",1:"attaquant"}))
flux.head()

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
CARACT = ["n_pkts","n_octets","taille_moy","taille_std","n_dports","n_sports","syn","frac80","frac22"]

normal = flux[flux.attaque == 0]
attaque = flux[flux.attaque == 1]
assert len(normal) > 20 and len(attaque) > 0, "Il faut du trafic normal ET de l'attaque (vérifie tes pcaps)"

Xn_tr, Xn_te = train_test_split(normal[CARACT].values.astype("float32"), test_size=0.3, random_state=42)
scaler = StandardScaler().fit(Xn_tr)
Xn_tr = scaler.transform(Xn_tr).astype("float32")
Xn_te = scaler.transform(Xn_te).astype("float32")
Xa    = scaler.transform(attaque[CARACT].values.astype("float32")).astype("float32")
print("normal apprentissage:", Xn_tr.shape, "| normal test:", Xn_te.shape, "| attaque:", Xa.shape)

import tensorflow as tf
from tensorflow.keras import layers, Model
tf.random.set_seed(42); np.random.seed(42)
n = Xn_tr.shape[1]
inp = layers.Input(shape=(n,))
x = layers.Dense(16, activation="relu")(inp)
x = layers.Dense(8, activation="relu")(x)
x = layers.Dense(4, activation="relu")(x)
x = layers.Dense(8, activation="relu")(x)
x = layers.Dense(16, activation="relu")(x)
out = layers.Dense(n, activation="linear")(x)
ae = Model(inp, out); ae.compile(optimizer="adam", loss="mse")
ae.fit(Xn_tr, Xn_tr, epochs=60, batch_size=16, validation_split=0.1, verbose=0)

def err(X):
    r = ae.predict(X, verbose=0); return np.mean((X-r)**2, axis=1)
e_tr = err(Xn_tr); e_te = err(Xn_te); e_at = err(Xa)
SEUIL = np.percentile(e_tr, 95)
print("Seuil (95e percentile du normal) : %.3f" % SEUIL)

pred_normal = (e_te > SEUIL).astype(int)   # devrait être majoritairement 0
pred_attaque = (e_at > SEUIL).astype(int)  # devrait être majoritairement 1
tp = pred_attaque.sum(); fn = len(pred_attaque)-tp
fp = pred_normal.sum(); tn = len(pred_normal)-fp
precision = tp/(tp+fp) if (tp+fp) else 0
rappel = tp/(tp+fn) if (tp+fn) else 0
f1 = 2*precision*rappel/(precision+rappel) if (precision+rappel) else 0
print("Flux d'attaque signalés  : %d / %d  (%.1f %%)" % (tp, len(pred_attaque), 100*rappel))
print("Faux positifs (normaux)  : %d / %d  (%.1f %%)" % (fp, len(pred_normal), 100*fp/max(1,len(pred_normal))))
print("Précision=%.1f %% | Rappel=%.1f %% | F1=%.1f %%" % (100*precision,100*rappel,100*f1))

# Résumé pour le mémoire (à capturer avec la sortie de la cellule précédente)
print("Flux normaux au total      :", len(normal), "(apprentissage %d + test %d)" % (len(Xn_tr), len(Xn_te)))
print("Flux d'attaque             :", len(attaque))
print("Matrice : TP=%d  FN=%d  FP=%d  TN=%d" % (tp, fn, fp, tn))
print("Seuil = %.3f | Précision = %.1f %% | Rappel = %.1f %% | F1 = %.1f %% | FPR = %.1f %%"
      % (SEUIL, 100*precision, 100*rappel, 100*f1, 100*fp/max(1,len(pred_normal))))

import matplotlib.pyplot as plt
plt.figure(figsize=(7,4))
plt.hist(e_te, bins=30, alpha=0.6, label="normal (postes)", density=True)
plt.hist(e_at, bins=30, alpha=0.6, label="attaquant", density=True)
plt.axvline(SEUIL, color="red", ls="--", label="seuil")
plt.xlabel("Erreur de reconstruction"); plt.ylabel("Densité")
plt.title("Détection des flux de l'attaquant dans le trafic réel du lab")
plt.legend(); plt.tight_layout(); plt.savefig("fig_pont_vm.png", dpi=150); plt.show()

print("Flux normaux au total :", len(normal), "| flux d'attaque :", len(attaque))
Xn_tr0, Xn_te0 = train_test_split(normal[CARACT].values.astype("float32"), test_size=0.3, random_state=42)
print("Découpage officiel (graine 42) : apprentissage", len(Xn_tr0), "| test normal", len(Xn_te0), "| test attaque", len(attaque))
print("Matrice : TP=%d FN=%d FP=%d TN=%d" % (tp, fn, fp, tn))
print("Sources présentes dans les flux normaux :", normal["src"].nunique(), "adresses ;", "flux par source :")
print(normal["src"].value_counts().to_string())

import numpy as np, pandas as pd, tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def un_essai(seed):
    tf.keras.utils.set_random_seed(seed)
    A, B = train_test_split(normal[CARACT].values.astype("float32"), test_size=0.3, random_state=seed)
    sc = StandardScaler().fit(A); A, B = sc.transform(A).astype("float32"), sc.transform(B).astype("float32")
    Xa_ = sc.transform(attaque[CARACT].values.astype("float32")).astype("float32")
    n_ = A.shape[1]
    inp = layers.Input(shape=(n_,)); x = layers.Dense(16, activation="relu")(inp); x = layers.Dense(8, activation="relu")(x)
    x = layers.Dense(4, activation="relu")(x); x = layers.Dense(8, activation="relu")(x); x = layers.Dense(16, activation="relu")(x)
    m = Model(inp, layers.Dense(n_, activation="linear")(x)); m.compile(optimizer="adam", loss="mse")
    m.fit(A, A, epochs=60, batch_size=16, validation_split=0.1, verbose=0)
    e = lambda X: np.mean((X - m.predict(X, verbose=0)) ** 2, axis=1)
    s = np.percentile(e(A), 95)
    pn, pa = e(B) > s, e(Xa_) > s
    tp_, fp_ = pa.sum(), pn.sum()
    prec = tp_ / (tp_ + fp_) if (tp_ + fp_) else 0; rap = tp_ / len(pa)
    return {"graine": seed, "rappel": rap, "FPR": fp_ / len(pn), "précision": prec,
            "F1": 2 * prec * rap / (prec + rap) if (prec + rap) else 0, "n_test_normal": len(B)}
R = pd.DataFrame([un_essai(s) for s in range(20)])
print(R.round(3).to_string())
print("\nMoyenne ± écart-type (en %) :")
for c in ["rappel", "FPR", "précision", "F1"]:
    print("  %-10s %.1f ± %.1f" % (c, 100 * R[c].mean(), 100 * R[c].std(ddof=1)))
R.to_csv("labo_graines.csv", index=False)
