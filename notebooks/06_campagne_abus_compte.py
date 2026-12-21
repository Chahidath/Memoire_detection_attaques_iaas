# --- Réglages ---------------------------------------------------------------
FICHIER      = "/content/journal-applicatif.csv"
SEEDS        = [0, 1, 2, 3, 4]
EPOCHS       = 60
FENETRES     = (60, 300, 1800)   # secondes : 1 min, 5 min, 30 min
GAP_SESSION  = 120               # pause (s) au-delà de laquelle une nouvelle session commence
CONTAM       = 1800              # secondes écartées après la fin d'un abus
FRAC_APP     = 0.6               # part (chronologique) du normal utilisée pour entraîner
RARE         = 0.05              # une page est « rare » si < 5 % des requêtes normales du compte

import numpy as np, pandas as pd, os, zipfile
from sklearn.ensemble import IsolationForest
import tensorflow as tf
from tensorflow.keras import layers, Model
SORTIES = {}

ev = pd.read_csv(FICHIER).rename(columns={"epoch_utc": "t"})
n_avant = len(ev)
ev = ev[ev["code_http"].astype(str) != "0"]          # requêtes qui n'ont pas atteint le portail (code 000)
print("Requêtes écartées (code 000, portail non joint) :", n_avant - len(ev))
ev = ev.sort_values("t", kind="stable").reset_index(drop=True)
ev["abus"] = (ev["scenario"] != "normal").astype(int)
print(ev.groupby(["compte", "scenario"]).size().unstack(fill_value=0))
print("Durée totale : %.1f h" % ((ev.t.max() - ev.t.min()) / 3600))

# --- Épisodes d'abus : une même (compte, scénario) sans trou de plus de 10 min ----
ab = ev[ev.abus == 1].copy()
ab["run"] = -1
rid = 0
for (cpt, sc), g in ab.groupby(["compte", "scenario"]):
    nouveau = (g.t.diff().fillna(1e9) > 600).cumsum()
    for k, idx in g.groupby(nouveau).groups.items():
        ab.loc[idx, "run"] = rid; rid += 1
ev["run"] = -1
ev.loc[ab.index, "run"] = ab["run"]
runs = ab.groupby("run").agg(compte=("compte", "first"), scenario=("scenario", "first"),
                             debut=("t", "min"), fin=("t", "max"), n=("t", "size")).reset_index()
runs["duree_min"] = (runs.fin - runs.debut) / 60
print("\nÉpisodes d'abus :"); print(runs.to_string(index=False))

# --- Événements normaux contaminés (fenêtres qui contiennent un abus du même compte) ---
ev["contam"] = 0
for _, r in runs.iterrows():
    m = (ev.compte == r.compte) & (ev.abus == 0) & (ev.t > r.debut) & (ev.t <= r.fin + CONTAM)
    ev.loc[m, "contam"] = 1
print("Événements normaux écartés (après abus) :", int(ev.contam.sum()))

# --- Découpage chronologique -------------------------------------------------
propre = ev[(ev.abus == 0) & (ev.contam == 0)]
T_SPLIT = propre.t.quantile(FRAC_APP)
ev["train"] = ((ev.abus == 0) & (ev.contam == 0) & (ev.t < T_SPLIT)).astype(int)
ev["test_norm"] = ((ev.abus == 0) & (ev.contam == 0) & (ev.t >= T_SPLIT)).astype(int)
print("Entraînement (normal) :", int(ev.train.sum()), "| test normal :", int(ev.test_norm.sum()),
      "| test abus :", int(ev.abus.sum()))
assert ev.train.sum() >= 120, "Trop peu de normal pour entraîner (%d événements) : ajoute de l'activité normale" % ev.train.sum()
assert ev.test_norm.sum() >= 60, "Trop peu de normal pour tester (%d événements)." % ev.test_norm.sum()
if ev.train.sum() < 200 or ev.test_norm.sum() < 100:
    print("ATTENTION : peu de données normales (entraînement %d, test %d). Les résultats seront moins stables ; à écrire dans les limites." % (ev.train.sum(), ev.test_norm.sum()))

# Pages rares par compte (apprises sur l'entraînement seulement)
pages_rares = {}
for cpt, g in ev[ev.train == 1].groupby("compte"):
    f = g.page.value_counts(normalize=True)
    pages_rares[cpt] = set(f[f < RARE].index)

def variables_compte(d, base_n300, base_n1800):
    d = d.sort_values("t")
    t = d.t.values.astype(float); n = len(t)
    o = {}
    for w in FENETRES:
        o["n%d" % w] = np.arange(n) - np.searchsorted(t, t - w, side="left") + 1
    dt = pd.Series(np.diff(t, prepend=np.nan))
    o["gap_moy10"] = dt.rolling(10, min_periods=2).mean().fillna(GAP_SESSION * 5).values
    o["gap_std10"] = dt.rolling(10, min_periods=3).std().fillna(0).values
    sess = np.cumsum(np.nan_to_num(dt.values, nan=1e9) > GAP_SESSION)
    deb = pd.Series(t).groupby(sess).transform("first").values
    o["sess_dur"] = t - deb
    o["sess_n"] = pd.Series(np.ones(n)).groupby(sess).cumsum().values
    o["r300"] = o["n300"] / max(base_n300, 1.0)         # activité relative à SON habitude
    o["r1800"] = o["n1800"] / max(base_n1800, 1.0)
    rare = d.page.isin(pages_rares.get(d.compte.iloc[0], set())).astype(float).values
    o["frac_rare20"] = pd.Series(rare).rolling(20, min_periods=1).mean().values
    return pd.DataFrame(o, index=d.index)

# 1re passe sans référence pour calculer les habitudes (sur l'entraînement), 2e passe complète
tmp = pd.concat([variables_compte(g, 1, 1) for _, g in ev.groupby("compte")])
base = {}
for cpt, g in ev[ev.train == 1].groupby("compte"):
    base[cpt] = (tmp.loc[g.index, "n300"].mean(), tmp.loc[g.index, "n1800"].mean())
print("Habitude par compte (requêtes en 5 min, en 30 min) :", {k: (round(v[0], 1), round(v[1], 1)) for k, v in base.items()})
F = pd.concat([variables_compte(g, *base.get(cpt, (1, 1))) for cpt, g in ev.groupby("compte")]).loc[ev.index]

JEUX = {
  "A fenêtres seules":       ["n60", "n300", "n1800", "gap_moy10", "gap_std10", "sess_dur", "sess_n"],
  "B + référence par compte": ["n60", "n300", "n1800", "gap_moy10", "gap_std10", "sess_dur", "sess_n", "r300", "r1800"],
  "C + rareté des pages":    ["n60", "n300", "n1800", "gap_moy10", "gap_std10", "sess_dur", "sess_n", "r300", "r1800", "frac_rare20"],
}
def matrice(cols):
    return np.log1p(F[cols].clip(lower=0).values.astype("float32"))

def ae_scores(Xtr, Xte, seed):
    tf.keras.utils.set_random_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    d = A.shape[1]
    i = layers.Input((d,)); x = i
    for u in (16, 8, 4, 8, 16): x = layers.Dense(u, activation="relu")(x)
    m = Model(i, layers.Dense(d)(x)); m.compile(optimizer="adam", loss="mse")
    m.fit(A, A, epochs=EPOCHS, batch_size=64, verbose=0)
    err = lambda Z: np.mean((m.predict(Z, verbose=0) - Z) ** 2, axis=1)
    return err(A), err(B)

def if_scores(Xtr, Xte, seed):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    m = IsolationForest(n_estimators=200, random_state=seed).fit(A)
    return -m.score_samples(A), -m.score_samples(B)

def regle_scores(cols):
    # Règle de référence : OU des seuils P99 (appris sur l'entraînement) sur les fenêtres et la session
    sel = [c for c in ["n60", "n300", "n1800", "sess_n", "sess_dur"] if c in cols]
    th = {c: np.percentile(F.loc[ev.train == 1, c], 99) for c in sel}
    return lambda idx: np.any([F.loc[idx, c].values > th[c] for c in sel], axis=0)

# Test = événements normaux propres de la période de test + tous les abus
idx_tr = ev.index[ev.train == 1]
idx_te = ev.index[(ev.test_norm == 1) | (ev.abus == 1)]
te = ev.loc[idx_te]
heures_test = (te[te.test_norm == 1].t.max() - te[te.test_norm == 1].t.min()) / 3600
scen = sorted(ev.loc[ev.abus == 1, "scenario"].unique())

def resume(alerte, nom_jeu, nom_modele, graine):
    lignes = []
    norm = (te.test_norm == 1).values
    fp = int(alerte[norm].sum()); tn = int(norm.sum() - fp)
    for s in scen:
        m = (te.scenario == s).values
        tp = int(alerte[m].sum()); fn = int(m.sum() - tp)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rap = tp / m.sum() if m.sum() else np.nan
        f1 = 2 * prec * rap / (prec + rap) if prec + rap else 0.0
        # épisodes : détecté si au moins une alerte pendant l'épisode ; délai = secondes jusqu'à la 1re alerte
        eps = runs[runs.scenario == s]
        det, delais = 0, []
        for _, r in eps.iterrows():
            mm = (te.run == r.run).values & alerte
            if mm.any():
                det += 1; delais.append(te.t.values[mm].min() - r.debut)
        lignes.append({"jeu": nom_jeu, "modèle": nom_modele, "graine": graine, "scénario": s,
                       "Rappel": rap, "Précision": prec, "F1": f1,
                       "FPR": fp / (fp + tn), "fausses_alertes_par_heure": fp / max(heures_test, 1e-9),
                       "épisodes_détectés": "%d/%d" % (det, len(eps)),
                       "épisodes_détectés_n": det, "épisodes_total": len(eps),
                       "délai_médian_s": float(np.median(delais)) if delais else np.nan})
    return lignes

res = []
for nom_jeu, cols in JEUX.items():
    X = matrice(cols); Xtr, Xte = X[idx_tr], X[idx_te]
    for g in SEEDS:
        for nom, f in (("AE dense", ae_scores), ("Isolation Forest", if_scores)):
            s_tr, s_te = f(Xtr, Xte, g)
            thr = np.percentile(s_tr, 95)
            res += resume(s_te > thr, nom_jeu, nom, g)
        print(nom_jeu, "graine", g, "ok")
    if g == SEEDS[-1]:
        al = regle_scores(cols)(idx_te)
        res += resume(al, nom_jeu, "Règles P99 (OU)", 0)
R = pd.DataFrame(res)
SORTIES["resultats_par_graine.csv"] = R

# --- Tableau de synthèse : moyenne ± écart-type sur les graines ---------------------
def ms(x): return "%.1f ± %.1f" % (100 * x.mean(), 100 * x.std(ddof=0)) if len(x) > 1 else "%.1f" % (100 * x.iloc[0])
lignes = []
for (jeu, mod, sc), g in R.groupby(["jeu", "modèle", "scénario"]):
    lignes.append({"Jeu de variables": jeu, "Modèle": mod, "Scénario": sc,
                   "Rappel (%)": ms(g["Rappel"]), "Précision (%)": ms(g["Précision"]), "F1 (%)": ms(g["F1"]),
                   "FPR (%)": ms(g["FPR"]),
                   "Fausses alertes/h": "%.1f" % g["fausses_alertes_par_heure"].mean(),
                   "Épisodes détectés": "%.1f/%d" % (g["épisodes_détectés_n"].mean(), g["épisodes_total"].iloc[0]),
                   "Délai médian (s)": "%.0f" % g["délai_médian_s"].median() if g["délai_médian_s"].notna().any() else "-"})
S = pd.DataFrame(lignes).sort_values(["Scénario", "Modèle", "Jeu de variables"])
SORTIES["synthese.csv"] = S
pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 40)
print(S.to_string(index=False))
print("\nRappel = part des requêtes d'abus signalées. Épisodes = abus signalés au moins une fois. "
      "Le scénario abus_compte est la rafale ; abus_moyen et abus_lent sont les abus discrets.")

# --- Export --------------------------------------------------------------------
os.makedirs("/content/resultats_compte", exist_ok=True)
for nom, df in SORTIES.items():
    df.to_csv("/content/resultats_compte/" + nom, index=False)
with zipfile.ZipFile("/content/resultats_compte.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for nom in SORTIES: z.write("/content/resultats_compte/" + nom, nom)
    z.write(FICHIER, "journal-applicatif.csv")
print("Fichier à m'envoyer : /content/resultats_compte.zip")
try:
    from google.colab import files; files.download("/content/resultats_compte.zip")
except Exception: pass

# Nécessite : flux (src, bin_debut, n_pkts, n_octets, taille_moy, taille_std, n_dports, n_sports, syn, frac80, frac22, attaque)
if "flux" not in globals():
    print("Tableau 'flux' absent : cette variante est ignorée.")
else:
    BIN = 10
    de = ["n_pkts", "n_octets", "taille_moy", "taille_std", "n_dports", "n_sports", "syn", "frac80", "frac22"]
    fl = flux.sort_values(["src", "bin_debut"]).reset_index(drop=True).copy()
    morceaux = []
    for src, g in fl.groupby("src"):
        grille = pd.RangeIndex(int(g.bin_debut.min()), int(g.bin_debut.max()) + BIN, BIN)
        h = g.set_index("bin_debut").reindex(grille)
        pk = h["n_pkts"].fillna(0); actif = h["n_pkts"].notna().astype(float)
        ctx = pd.DataFrame({
            "pk_60": pk.rolling(6, min_periods=1).sum(), "pk_300": pk.rolling(30, min_periods=1).sum(),
            "pk_1800": pk.rolling(180, min_periods=1).sum(),
            "actif_300": actif.rolling(30, min_periods=1).sum(), "actif_1800": actif.rolling(180, min_periods=1).sum()},
            index=grille)
        ctx = ctx.loc[g.bin_debut.values]; ctx.index = g.index
        morceaux.append(ctx)
    fl = pd.concat([fl, pd.concat(morceaux)], axis=1)
    ctx_cols = ["pk_60", "pk_300", "pk_1800", "actif_300", "actif_1800"]
    # découpage chronologique sur les flux normaux, abus entièrement en test
    nl = fl[fl.attaque == 0]
    ts = nl.bin_debut.quantile(FRAC_APP)
    itr = fl.index[(fl.attaque == 0) & (fl.bin_debut < ts)]
    ite = fl.index[((fl.attaque == 0) & (fl.bin_debut >= ts)) | (fl.attaque == 1)]
    print("Réseau : entraînement", len(itr), "| test", len(ite), "dont abus", int(fl.loc[ite, "attaque"].sum()))
    out = []
    for nom, cols in (("10 s seulement", de), ("10 s + contexte 1/5/30 min", de + ctx_cols)):
        X = np.log1p(fl[cols].clip(lower=0).values.astype("float32"))
        for g in SEEDS:
            a, b = ae_scores(X[itr], X[ite], g)
            al = b > np.percentile(a, 95)
            y = fl.loc[ite, "attaque"].values
            out.append({"variables": nom, "graine": g, "Rappel": al[y == 1].mean(), "FPR": al[y == 0].mean(),
                        "Précision": (al & (y == 1)).sum() / max(al.sum(), 1)})
    O = pd.DataFrame(out).groupby("variables").agg(["mean", "std"]).round(3)
    SORTIES["variante_reseau.csv"] = O.reset_index()
    print(O)
    os.makedirs("/content/resultats_compte", exist_ok=True)
    O.to_csv("/content/resultats_compte/variante_reseau.csv")
    with zipfile.ZipFile("/content/resultats_compte.zip", "a", zipfile.ZIP_DEFLATED) as z:
        z.write("/content/resultats_compte/variante_reseau.csv", "variante_reseau.csv")
    print("variante_reseau.csv ajouté à resultats_compte.zip")
