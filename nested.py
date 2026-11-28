"""Nested, repeated cross-validation (new since Milestone Three).

Outer: repeated stratified 5-fold (BC 3 repeats = 15 folds; heart 5 repeats = 25 folds).
Inner: the same 5-fold GridSearchCV used for the single-split models, so every outer
score comes from a model tuned without seeing that fold. Also saves out-of-fold
probabilities from the first repeat (every patient scored once) for calibration plots.
Heart is run twice: as in Milestone Two (raw codes, reversed labels flipped only) and cleaned.
"""
import json, sys, warnings, time
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss
from analysis import load_bc, load_heart, models, bc_pre, heart_pre, CV, RS

warnings.filterwarnings("ignore")
CORE = ["Logistic regression", "SVM, RBF", "Random forest", "KNN", "Gradient boosting"]

def nested(X, y, pre, reps, names):
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=reps, random_state=RS)
    res = {}
    for m in names:
        est, grid = models(pre)[m]
        aucs, briers, oof = [], [], np.full(len(y), np.nan)
        t0 = time.time()
        for k, (tr, te) in enumerate(outer.split(X, y)):
            gs = GridSearchCV(est, grid, scoring="roc_auc", cv=CV, n_jobs=-1).fit(X.iloc[tr], y.iloc[tr])
            p = gs.predict_proba(X.iloc[te])[:, 1]
            aucs.append(roc_auc_score(y.iloc[te], p)); briers.append(brier_score_loss(y.iloc[te], p))
            if k < 5: oof[te] = p
        res[m] = dict(mean=round(float(np.mean(aucs)), 4), sd=round(float(np.std(aucs, ddof=1)), 4),
                      lo=round(float(np.min(aucs)), 4), hi=round(float(np.max(aucs)), 4),
                      brier=round(float(np.mean(briers)), 4), folds=[round(a, 4) for a in aucs],
                      oof=oof.round(5).tolist(), secs=round(time.time() - t0))
        print(m, res[m]["mean"], res[m]["sd"], res[m]["secs"], "s", flush=True)
    return res

if __name__ == "__main__":
    which = sys.argv[1]
    if which == "heart":
        Xh, yh = load_heart(True)
        out = {"clean": nested(Xh, yh, heart_pre, 5, CORE), "y": yh.tolist()}
        Xr, yr = load_heart(False)
        out["raw"] = nested(Xr, yr, lambda: StandardScaler(), 5, CORE)
        out["y_raw"] = yr.tolist()
    else:
        Xb, yb = load_bc()
        out = {"bc": nested(Xb, yb, bc_pre, 3, CORE), "y": yb.tolist()}
    json.dump(out, open(f"nested_{which}.json", "w"))
    print("done")
