"""Final-report analyses (new since Milestone Three).

1. Breast cancer: every classifier retuned and rescored on ONE split (the Milestone Two
   split, stratified on malignant = 1), with bootstrap 95% CIs, Brier scores, and a
   cutoff chosen on out-of-fold training predictions to reach >= 98% sensitivity.
2. Heart disease: labels corrected (disease = 1), missing-value codes (ca = 4, thal = 0)
   set to missing and imputed inside the pipeline, duplicate removed, categorical fields
   one-hot encoded; same models, CIs, and a cutoff for >= 90% sensitivity.
3. Nested, repeated cross-validation for both datasets (run separately: nested.py).
Writes results.json.
"""
import json, sys, warnings
import numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, confusion_matrix

warnings.filterwarnings("ignore")
RS = 42
CV = StratifiedKFold(5, shuffle=True, random_state=RS)

# ------------------------------------------------------------------ data
def load_bc():
    bc = load_breast_cancer()
    X = pd.DataFrame(bc.data, columns=bc.feature_names)
    y = pd.Series(1 - bc.target, name="malignant")
    return X, y

HEART_NUM = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
HEART_CAT = ["cp", "restecg", "slope", "thal"]
HEART_BIN = ["sex", "fbs", "exang"]

def load_heart(clean=True):
    h = pd.read_csv("heart.csv").astype(float)
    if not clean:
        return h.drop(columns="target"), (1 - h.target).astype(int)
    h = h.drop_duplicates().reset_index(drop=True)
    h.loc[h.ca == 4, "ca"] = np.nan
    h.loc[h.thal == 0, "thal"] = np.nan
    y = (h.target == 0).astype(int).rename("disease")   # corrected: 1 = disease
    return h.drop(columns="target"), y

def heart_pre():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("s", StandardScaler())]), HEART_NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), HEART_CAT),
        ("bin", "passthrough", HEART_BIN)])

def bc_pre():
    return StandardScaler()

# ------------------------------------------------------------------ model grids (as in M1/M2)
def models(pre):
    P = lambda est: Pipeline([("pre", pre()), ("m", est)])
    return {
        "Logistic regression": (P(LogisticRegression(max_iter=5000)), {"m__C": np.logspace(-3, 2, 12)}),
        "SVM, linear": (P(SVC(kernel="linear", probability=True, random_state=RS)), {"m__C": np.logspace(-2, 2, 8)}),
        "SVM, RBF": (P(SVC(kernel="rbf", probability=True, random_state=RS)),
                     {"m__C": np.logspace(-2, 2, 6), "m__gamma": np.logspace(-4, 0, 6)}),
        "Decision tree": (P(DecisionTreeClassifier(random_state=RS)),
                          {"m__max_depth": [2, 3, 4, 5, 6, 8, None], "m__min_samples_leaf": [1, 3, 5, 10]}),
        "Random forest": (P(RandomForestClassifier(random_state=RS, n_jobs=1)),
                          {"m__n_estimators": [100, 300], "m__max_depth": [None, 3, 6, 10],
                           "m__max_features": ["sqrt", 0.5], "m__min_samples_leaf": [1, 3]}),
        "KNN": (P(KNeighborsClassifier()),
                {"m__n_neighbors": list(range(1, 32, 2)), "m__weights": ["uniform", "distance"], "m__p": [1, 2]}),
        "Gradient boosting": (P(GradientBoostingClassifier(random_state=RS)),
                              {"m__learning_rate": [0.05, 0.1], "m__n_estimators": [100, 300], "m__max_depth": [2, 3],
                               "m__subsample": [0.7, 1.0], "m__min_samples_leaf": [1, 5]}),
    }

# ------------------------------------------------------------------ helpers
def boot_ci(y, p, n=2000, seed=RS):
    rng = np.random.default_rng(seed); y = np.asarray(y); p = np.asarray(p); out = []
    while len(out) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        out.append(roc_auc_score(y[i], p[i]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

def boot_diff(y, p1, p2, n=2000, seed=RS):
    rng = np.random.default_rng(seed); y = np.asarray(y); d = []
    while len(d) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    d = np.array(d)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

def cutoff_for(y, p, target):
    """Highest threshold whose sensitivity on (y, p) is >= target."""
    for t in np.sort(np.unique(p))[::-1]:
        if ((p >= t) & (y == 1)).sum() / (y == 1).sum() >= target:
            return float(t)
    return 0.0

def rates(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(threshold=round(t, 4), sens=round(tp / (tp + fn), 4), spec=round(tn / (tn + fp), 4),
                tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn), flagged=int(tp + fp))

def run(name, X, y, pre, sens_target):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=RS, stratify=y)
    res, probs = {}, {}
    for mname, (est, grid) in models(pre).items():
        gs = GridSearchCV(est, grid, scoring="roc_auc", cv=CV, n_jobs=-1).fit(Xtr, ytr)
        p = gs.predict_proba(Xte)[:, 1]; probs[mname] = p
        oof = cross_val_predict(gs.best_estimator_, Xtr, ytr, cv=CV, method="predict_proba")[:, 1]
        t = cutoff_for(ytr.values, oof, sens_target)
        res[mname] = dict(
            cv_auc=round(gs.best_score_, 4), test_auc=round(roc_auc_score(yte, p), 4),
            ci=[round(v, 4) for v in boot_ci(yte, p)], brier=round(brier_score_loss(yte, p), 4),
            gap=round(gs.best_score_ - roc_auc_score(yte, p), 4),
            default=rates(yte.values, p, 0.5), tuned=rates(yte.values, p, t),
            params={k.replace("m__", ""): (v if isinstance(v, (int, str, type(None))) else float(v))
                    for k, v in gs.best_params_.items()})
        if mname == "Logistic regression":
            lr_best = gs.best_estimator_
        print(name, mname, res[mname]["test_auc"], res[mname]["ci"], res[mname]["default"], res[mname]["tuned"], flush=True)
    best = max(res, key=lambda k: res[k]["test_auc"])
    for m in res:
        res[m]["diff_vs_best_ci"] = None if m == best else [round(v, 4) for v in boot_diff(yte.values, probs[best], probs[m])]
    return dict(n_train=len(ytr), n_test=len(yte), n_pos_test=int(yte.sum()), best=best, models=res,
                yte=yte.tolist(), probs={k: v.tolist() for k, v in probs.items()}), lr_best, (Xtr, Xte, ytr, yte)

if __name__ == "__main__":
    out = {}
    Xb, yb = load_bc()
    out["bc"], lr_b, sb = run("BC", Xb, yb, bc_pre, 0.98)
    coef = pd.Series(lr_b.named_steps["m"].coef_[0], index=Xb.columns).sort_values()
    out["bc"]["lr_coef"] = coef.round(4).to_dict()
    Xh, yh = load_heart(True)
    out["heart"], lr_h, sh = run("Heart", Xh, yh, heart_pre, 0.90)
    names = lr_h.named_steps["pre"].get_feature_names_out()
    out["heart"]["lr_coef"] = dict(zip(names, np.round(lr_h.named_steps["m"].coef_[0], 4).tolist()))
    out["heart"]["lr_C"] = float(lr_h.named_steps["m"].C)
    out["heart"]["n"] = int(len(yh)); out["heart"]["prev"] = round(float(yh.mean()), 4)
    json.dump(out, open("results.json", "w"), indent=1)
    print("done")
