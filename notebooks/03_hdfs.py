import urllib.request, os
BASE = "https://raw.githubusercontent.com/wuyifan18/DeepLog/master/data/"
for nom in ["hdfs_train", "hdfs_test_normal", "hdfs_test_abnormal"]:
    if not os.path.exists(nom):
        urllib.request.urlretrieve(BASE + nom, nom)
    print(nom, ":", sum(1 for _ in open(nom)), "séquences")

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, Model

SEED = 42; np.random.seed(SEED); tf.random.set_seed(SEED)
FENETRE = 10          # longueur de la fenêtre glissante (historique)
G = 9                 # une clé est "normale" si elle figure dans le top-G prédit
EPOQUES = 8

def lire(nom):
    seqs = []
    for ligne in open(nom):
        vals = ligne.strip().split()
        if vals:
            seqs.append([int(v) - 1 for v in vals])   # clés ramenées à 0..K-1
    return seqs

train = lire("hdfs_train")
test_normal = lire("hdfs_test_normal")
test_anormal = lire("hdfs_test_abnormal")
NB_CLES = 1 + max(max(s) for s in train + test_normal + test_anormal)
print("Nombre de clés d'événements :", NB_CLES)
print("Séquences — train:", len(train), "| test normal:", len(test_normal), "| test anormal:", len(test_anormal))

def fenetres(seqs):
    X, y = [], []
    for s in seqs:
        for i in range(len(s) - FENETRE):
            X.append(s[i:i+FENETRE]); y.append(s[i+FENETRE])
    return np.array(X), np.array(y)

Xtr, ytr = fenetres(train)
print("Fenêtres d'apprentissage :", Xtr.shape)

inp = layers.Input(shape=(FENETRE,))
x = layers.Embedding(NB_CLES, 32)(inp)
x = layers.LSTM(64)(x)
out = layers.Dense(NB_CLES, activation="softmax")(x)
lstm = Model(inp, out)
lstm.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
hist = lstm.fit(Xtr, ytr, epochs=EPOQUES, batch_size=2048, validation_split=0.1, verbose=1)

plt.figure(figsize=(6,4))
plt.plot(hist.history["loss"], label="apprentissage")
plt.plot(hist.history["val_loss"], label="validation")
plt.xlabel("Époque"); plt.ylabel("Perte"); plt.title("Apprentissage du LSTM (HDFS)")
plt.legend(); plt.tight_layout(); plt.savefig("fig_lstm_hdfs_app.png", dpi=150); plt.show()

def est_anormale(seq, model, g=G):
    if len(seq) <= FENETRE:
        return False
    X = np.array([seq[i:i+FENETRE] for i in range(len(seq)-FENETRE)])
    cibles = np.array([seq[i+FENETRE] for i in range(len(seq)-FENETRE)])
    probs = model.predict(X, batch_size=1024, verbose=0)
    topg = np.argsort(probs, axis=1)[:, -g:]          # g clés les plus probables
    for k in range(len(cibles)):
        if cibles[k] not in topg[k]:
            return True                               # fenêtre improbable -> anomalie
    return False

# Limite le nombre de séquences de test pour un temps de calcul raisonnable
import random; random.seed(SEED)
TN = test_normal if len(test_normal) <= 3000 else random.sample(test_normal, 3000)
TA = test_anormal if len(test_anormal) <= 3000 else random.sample(test_anormal, 3000)
print("Évaluation sur", len(TN), "normales et", len(TA), "anormales")

fp = sum(est_anormale(s, lstm) for s in TN)   # normales signalées à tort
tp = sum(est_anormale(s, lstm) for s in TA)   # anormales correctement signalées
tn = len(TN) - fp; fn = len(TA) - tp

precision = tp / (tp + fp) if (tp+fp) else 0
rappel    = tp / (tp + fn) if (tp+fn) else 0
f1 = 2*precision*rappel/(precision+rappel) if (precision+rappel) else 0
exactitude = (tp+tn)/(tp+tn+fp+fn)
fpr = fp/(fp+tn) if (fp+tn) else 0
print(f"TP={tp} FP={fp} TN={tn} FN={fn}")
res = pd.DataFrame([{
    "Modèle":"LSTM (journaux HDFS)",
    "Exactitude":round(100*exactitude,2),"Précision":round(100*precision,2),
    "Rappel":round(100*rappel,2),"F1":round(100*f1,2),"FPR":round(100*fpr,2)}]).set_index("Modèle")
res.to_csv("resultats_lstm_hdfs.csv")
res

comp = pd.DataFrame({
    "F1 (%)":[res.loc["LSTM (journaux HDFS)","F1"], 53.04, 62.90]},
    index=["LSTM / journaux HDFS","LSTM / flux CIC-IDS2017","Auto-encodeur / flux CIC-IDS2017"])
ax = comp.plot(kind="barh", figsize=(7,3.2), legend=False)
ax.set_xlabel("F1-score (%)"); ax.set_title("LSTM : séquences de journaux vs flux tabulaires")
for i,v in enumerate(comp["F1 (%)"]): ax.text(v+1, i, f"{v:.1f}", va="center")
plt.tight_layout(); plt.savefig("fig_h2_comparaison.png", dpi=150); plt.show()
comp

import os, sys, time, random, json, urllib.request
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
BASE="https://raw.githubusercontent.com/wuyifan18/DeepLog/master/data/"
for nom in ["hdfs_train","hdfs_test_normal","hdfs_test_abnormal"]:
    if not os.path.exists(nom): urllib.request.urlretrieve(BASE+nom, nom)
import numpy as np, pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score, precision_score, recall_score
FEN, G, EPOQUES = 10, 9, 8
def lire(n): return [[int(v)-1 for v in l.split()] for l in open(n) if l.strip()]
train, tn_all, ta_all = lire("hdfs_train"), lire("hdfs_test_normal"), lire("hdfs_test_abnormal")
K = 1+max(max(s) for s in train+tn_all+ta_all)
random.seed(42)
TN = random.sample(tn_all,3000); TA = random.sample(ta_all,3000)
print("K",K,"train",len(train),"TN",len(TN),"TA",len(TA),flush=True)

def fenetres(seqs):
    X,y=[],[]
    for s in seqs:
        for i in range(len(s)-FEN): X.append(s[i:i+FEN]); y.append(s[i+FEN])
    return np.array(X), np.array(y)
Xw, yw = fenetres(train); print("fenêtres",Xw.shape,flush=True)

def build():
    inp=layers.Input(shape=(FEN,)); x=layers.Embedding(K,32)(inp); x=layers.LSTM(64)(x)
    out=layers.Dense(K,activation="softmax")(x); m=Model(inp,out)
    m.compile(optimizer="adam",loss="sparse_categorical_crossentropy"); return m

def scores_seq(m, seqs, chunk=20000):
    """score = rang maximal de la clé observée parmi les fenêtres de la séquence (0 = la plus probable)."""
    rows=[]; idx=[]
    for j,s in enumerate(seqs):
        if len(s)<=FEN: continue
        for i in range(len(s)-FEN): rows.append(s[i:i+FEN]+[s[i+FEN]]); idx.append(j)
    A=np.array(rows,dtype=np.int32); idx=np.array(idx)
    rk=np.empty(len(A),dtype=np.int32)
    for a in range(0,len(A),chunk):
        P=m.predict(A[a:a+chunk,:FEN],batch_size=8192,verbose=0)
        t=A[a:a+chunk,FEN]; pt=P[np.arange(len(t)),t]
        rk[a:a+chunk]=(P>pt[:,None]).sum(axis=1)
    sc=np.zeros(len(seqs),dtype=np.int32)
    np.maximum.at(sc,idx,rk)
    return sc

def metr(y,pred,score=None):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    p=tp/(tp+fp) if tp+fp else 0; r=tp/(tp+fn) if tp+fn else 0
    return dict(TP=int(tp),FP=int(fp),TN=int(tn),FN=int(fn),Exactitude=(tp+tn)/len(y),Précision=p,Rappel=r,
                F1=2*p*r/(p+r) if p+r else 0,FPR=fp/(fp+tn),AUC=(roc_auc_score(y,score) if score is not None else np.nan))
yte=np.r_[np.zeros(len(TN)),np.ones(len(TA))].astype(int)
out={}

res=[]
for seed in [42,0,1,2,3,4]:
    tf.keras.utils.set_random_seed(seed)
    m=build(); t0=time.perf_counter()
    m.fit(Xw,yw,epochs=EPOQUES,batch_size=2048,validation_split=0.1,verbose=0)
    tt=time.perf_counter()-t0
    sc=scores_seq(m,TN+TA); r=metr(yte,(sc>=G).astype(int),sc); r["graine"]=seed; r["t_train_s"]=tt
    res.append(r); print("LSTM graine",seed,{k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
    if seed==42: m42=m
pd.DataFrame(res).to_csv("hdfs_lstm_graines.csv",index=False)

def sac(seqs):
    M=np.zeros((len(seqs),K),dtype="float32")
    for i,s in enumerate(seqs):
        for e in s: M[i,e]+=1
    return M
Btr=sac(train); Bte=np.vstack([sac(TN),sac(TA)])
mu,sd=Btr.mean(0),Btr.std(0)+1e-6; Z=lambda X:(X-mu)/sd
rows=[]
for seed in [0,1,2,3,4]:
    iso=IsolationForest(n_estimators=200,random_state=seed,n_jobs=-1).fit(Btr)
    s_tr=-iso.score_samples(Btr); s_te=-iso.score_samples(Bte)
    r=metr(yte,(s_te>np.percentile(s_tr,99)).astype(int),s_te); r.update(modele="Forêt d'isolation (sacs d'événements)",graine=seed); rows.append(r)
    tf.keras.utils.set_random_seed(seed)
    inp=layers.Input(shape=(K,)); x=layers.Dense(16,activation="relu")(inp); x=layers.Dense(8,activation="relu")(x)
    x=layers.Dense(16,activation="relu")(x); o=layers.Dense(K,activation="linear")(x)
    ae=Model(inp,o); ae.compile(optimizer="adam",loss="mse"); ae.fit(Z(Btr),Z(Btr),epochs=30,batch_size=128,validation_split=0.1,verbose=0)
    err=lambda X: np.mean((Z(X)-ae.predict(Z(X),verbose=0))**2,axis=1)
    e_tr,e_te=err(Btr),err(Bte)
    r=metr(yte,(e_te>np.percentile(e_tr,99)).astype(int),e_te); r.update(modele="Auto-encodeur dense (sacs d'événements)",graine=seed); rows.append(r)
    print("non séquentiel graine",seed,"fait",flush=True)
pd.DataFrame(rows).to_csv("hdfs_non_sequentiel.csv",index=False)

# --- D distribution native (LSTM graine 42) sur tout le test
t0=time.perf_counter()
sa=scores_seq(m42,ta_all); print("anormales natives",len(sa),"temps",round(time.perf_counter()-t0),"s",flush=True)
sn=scores_seq(m42,tn_all); print("normales natives",len(sn),"temps",round(time.perf_counter()-t0),"s",flush=True)
y=np.r_[np.zeros(len(sn)),np.ones(len(sa))].astype(int); sc=np.r_[sn,sa]
r=metr(y,(sc>=G).astype(int),sc); print("NATIF",r,flush=True)
pd.DataFrame([r]).to_csv("hdfs_lstm_natif.csv",index=False)
print("TERMINE")

tf.keras.utils.set_random_seed(42); m=build(); m.fit(Xw,yw,epochs=EPOQUES,batch_size=2048,validation_split=0.1,verbose=0)
sc=scores_seq(m,TN+TA)
rows=[]
for g in [1,2,3,5,7,9,11,13,15,20]:
    r=metr(yte,(sc>=g).astype(int),sc); r["g"]=g; rows.append(r)
pd.DataFrame(rows).to_csv("hdfs_lstm_sensibilite_g.csv",index=False); print(pd.DataFrame(rows)[["g","Précision","Rappel","F1","FPR"]].round(4).to_string(),flush=True)
def sac(seqs):
    M=np.zeros((len(seqs),K),dtype="float32")
    for i,s in enumerate(seqs):
        for e in s: M[i,e]+=1
    return M
Btr=sac(train); mu,sd=Btr.mean(0),Btr.std(0)+1e-6; Z=lambda X:(X-mu)/sd
res=[]
for seed in [0,1,2]:
    tf.keras.utils.set_random_seed(seed)
    inp=layers.Input(shape=(K,)); x=layers.Dense(16,activation="relu")(inp); x=layers.Dense(8,activation="relu")(x)
    x=layers.Dense(16,activation="relu")(x); o=layers.Dense(K,activation="linear")(x)
    ae=Model(inp,o); ae.compile(optimizer="adam",loss="mse"); ae.fit(Z(Btr),Z(Btr),epochs=30,batch_size=128,validation_split=0.1,verbose=0)
    err=lambda X: np.mean((Z(X)-ae.predict(Z(X),batch_size=8192,verbose=0))**2,axis=1)
    thr=np.percentile(err(Btr),99)
    en=err(sac(tn_all)); ea=err(sac(ta_all))
    y=np.r_[np.zeros(len(en)),np.ones(len(ea))].astype(int); s=np.r_[en,ea]
    r=metr(y,(s>thr).astype(int),s); r["graine"]=seed; res.append(r); print("AE natif graine",seed,{k:(round(float(v),4)) for k,v in r.items()},flush=True)
pd.DataFrame(res).to_csv("hdfs_ae_natif.csv",index=False)
print("TERMINE2")
