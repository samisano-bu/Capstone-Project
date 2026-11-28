"""Figures for the final report. Technical report: Figure 5 (regenerated on one split and
the corrected heart data) and new Figures 8-10. Non-technical report: Figures N1-N4.
Reads results.json, nested_bc.json, nested_heart.json written by analysis.py / nested.py."""
import json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from analysis import load_bc, RS

warnings.filterwarnings("ignore")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8, "axes.grid": True, "grid.alpha": 0.3,
    "savefig.dpi": 300, "figure.dpi": 100,
})
BLUE, RED, GREEN, ORANGE, PURPLE, GREY = "tab:blue", "tab:red", "tab:green", "tab:orange", "tab:purple", "0.45"
COL = {"Logistic regression": BLUE, "SVM, RBF": GREEN, "Random forest": ORANGE, "KNN": PURPLE, "Gradient boosting": RED}
LS = {"Logistic regression": "-", "SVM, RBF": "--", "Random forest": "-.", "KNN": (0, (1, 1)), "Gradient boosting": (0, (5, 1, 1, 1))}
CORE = list(COL)
R = json.load(open("results.json"))
NB = json.load(open("nested_bc.json")); NH = json.load(open("nested_heart.json"))
log = {}

def save(fig, name):
    fig.savefig("figs/" + name, bbox_inches="tight", pad_inches=0.04); plt.close(fig)

import os; os.makedirs("figs", exist_ok=True)

SHORT = {"Logistic regression": "Logistic", "SVM, RBF": "SVM, RBF", "Random forest": "Random forest", "KNN": "KNN", "Gradient boosting": "Boosting"}
# ---------------------------------------------------------------- Figure 5 (regenerated)
bc, hr = R["bc"], R["heart"]
yb = np.array(bc["yte"]); yh = np.array(hr["yte"])
fig, ax = plt.subplots(2, 2, figsize=(6.5, 4.0))
a = ax[0, 0]
for m in CORE:
    fpr, tpr, _ = roc_curve(yb, bc["probs"][m])
    a.plot(fpr, tpr, c=COL[m], ls=LS[m], lw=1.4, label=f"{SHORT[m]} ({bc['models'][m]['test_auc']:.3f})")
a.set_xlim(-0.005, 0.30); a.set_ylim(0.50, 1.01)
a.set_xlabel("False positive rate (zoomed to 0–0.3)"); a.set_ylabel("Sensitivity (malignant)")
a.legend(loc="lower right", fontsize=6.3, title="Model (test AUC)", title_fontsize=6.3, framealpha=0.95)
a.set_title(f"(a) Breast cancer ROC (n = {bc['n_test']})")
a = ax[0, 1]
for m in ["Logistic regression", "Gradient boosting", "KNN", "Random forest"]:
    fpr, tpr, _ = roc_curve(yh, hr["probs"][m])
    a.plot(fpr, tpr, c=COL[m], ls=LS[m], lw=1.4, label=f"{SHORT[m]} ({hr['models'][m]['test_auc']:.3f})")
a.plot([0, 1], [0, 1], c=GREY, lw=0.8, ls="--")
a.set_xlabel("False positive rate"); a.set_ylabel("Sensitivity (disease)")
a.legend(loc="lower right", fontsize=6.3, title="Model (test AUC)", title_fontsize=6.3, framealpha=0.95)
a.set_title(f"(b) Heart disease ROC, corrected (n = {hr['n_test']})")
a = ax[1, 0]
Xb, ybb = load_bc()
Xtr, Xte, ytr, yte = train_test_split(Xb, ybb, test_size=0.25, random_state=RS, stratify=ybb)
p = bc["models"]["Random forest"]["params"]
rf = RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"], max_features=p["max_features"],
                            min_samples_leaf=p["min_samples_leaf"], random_state=RS, n_jobs=1).fit(Xtr, ytr)
assert abs(roc_auc_score(yte, rf.predict_proba(Xte)[:, 1]) - bc["models"]["Random forest"]["test_auc"]) < 1e-3
imp = pd.Series(rf.feature_importances_, index=Xb.columns)
base = ["radius", "texture", "perimeter", "area", "smoothness", "compactness", "concavity", "concave points", "symmetry", "fractal dimension"]
grp = lambda f: next(k for k in sorted(base, key=len, reverse=True) if k in f)
g = imp.groupby([grp(f) for f in imp.index]).sum()
log["rf_group"] = g.round(4).to_dict()
log["rf_size"] = round(float(g[["radius", "perimeter", "area"]].sum()), 3)
log["rf_concave"] = round(float(g[["concavity", "concave points"]].sum()), 3)
top = imp.nlargest(10)[::-1]
log["rf_top10"] = top[::-1].round(4).to_dict()
a.barh(range(10), top.values, color=GREEN)
a.set_yticks(range(10)); a.set_yticklabels(top.index, fontsize=8); a.set_xlabel("Mean decrease in impurity")
a.set_title("(c) Random forest: top-10 importances")
a = ax[1, 1]
NAMES = {"num__ca": "Vessels on fluoroscopy", "cat__cp_0.0": "Chest pain: asymptomatic", "cat__thal_3.0": "Thallium: reversible",
         "bin__sex": "Male sex", "bin__exang": "Exercise angina", "num__oldpeak": "ST depression",
         "cat__slope_1.0": "ST slope: flat", "num__thalach": "Max heart rate", "cat__thal_2.0": "Thallium: normal",
         "cat__cp_2.0": "Chest pain: non-anginal", "cat__slope_2.0": "ST slope: upsloping", "cat__cp_1.0": "Chest pain: atypical"}
c = pd.Series(hr["lr_coef"]); c = c.reindex(c.abs().sort_values(ascending=False).index[:10]).sort_values()
assert set(c.index) <= set(NAMES), set(c.index) - set(NAMES)
log["heart_top10"] = c.round(4).to_dict()
cb = pd.Series(bc["lr_coef"]); log["bc_top12"] = cb.reindex(cb.abs().sort_values(ascending=False).index[:12]).round(4).to_dict()
a.barh(range(len(c)), c.values, color=[RED if v > 0 else BLUE for v in c.values])
a.set_yticks(range(len(c))); a.set_yticklabels([NAMES[k] for k in c.index], fontsize=7.5)
a.axvline(0, c="k", lw=0.8); a.set_xlabel("Coefficient (log-odds of disease)")
a.set_title("(d) Heart logistic regression: top-10 coefficients")
fig.tight_layout(h_pad=1.3, w_pad=1.0)
save(fig, "fig5_results_clinical.png")

# ---------------------------------------------------------------- Figure 8 (new): uncertainty
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
for a, key, nst, title in [(ax[0], "bc", NB["bc"], "(a) Breast cancer"), (ax[1], "heart", NH["clean"], "(b) Heart disease (corrected)")]:
    for i, m in enumerate(CORE):
        r = R[key]["models"][m]
        a.errorbar(r["test_auc"], i + 0.15, xerr=[[r["test_auc"] - r["ci"][0]], [r["ci"][1] - r["test_auc"]]],
                   fmt="o", c=COL[m], ms=4.5, capsize=2, lw=1.1, label="Test set, 95% bootstrap CI" if i == 0 else None)
        a.errorbar(nst[m]["mean"], i - 0.15, xerr=nst[m]["sd"], fmt="s", mfc="white", c=COL[m], ms=4.5, capsize=2,
                   lw=1.1, label="Nested CV, mean ± SD" if i == 0 else None)
        if key == "heart":
            rw = NH["raw"][m]
            a.errorbar(rw["mean"], i - 0.38, xerr=rw["sd"], fmt="^", mfc="white", c=COL[m], ms=4.5, capsize=2, lw=0.8,
                       alpha=0.7, label="Nested CV, Milestone Two data" if i == 0 else None)
    a.set_yticks(range(len(CORE))); a.set_yticklabels(CORE)
    a.set_xlabel("ROC-AUC"); a.set_title(title)
ax[0].invert_yaxis()   # shared y axis: invert once
ax[0].set_xlim(0.955, 1.002); ax[1].set_xlim(0.78, 1.0)
ax[1].axvline(0.85, c=GREY, ls=":", lw=1); ax[1].set_ylim(4.55, -0.8); ax[1].text(0.853, -0.62, "target 0.85", fontsize=7, color=GREY, va="center")
h0, l0 = ax[0].get_legend_handles_labels(); h1, l1 = ax[1].get_legend_handles_labels()
fig.legend(h1, l1, loc="lower center", ncol=3, fontsize=7.2, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(w_pad=1.0, rect=(0, 0.07, 1, 1))
save(fig, "fig8_uncertainty.png")

# ---------------------------------------------------------------- Figure 9 (new): cutoff + calibration
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.5))
a = ax[0]
pl = np.array(bc["probs"]["Logistic regression"]); ts = np.linspace(0.005, 0.95, 400)
sens = [((pl >= t) & (yb == 1)).sum() / (yb == 1).sum() for t in ts]
spec = [((pl < t) & (yb == 0)).sum() / (yb == 0).sum() for t in ts]
a.plot(ts, sens, c=RED, lw=1.5, label="Sensitivity")
a.plot(ts, spec, c=BLUE, lw=1.5, ls="--", label="Specificity")
tc = bc["models"]["Logistic regression"]["tuned"]["threshold"]
a.axvline(0.5, c=GREY, lw=0.9, ls=":"); a.axvline(tc, c="k", lw=0.9)
a.text(0.51, 0.62, "default\n0.50", fontsize=7, color=GREY); a.text(tc + 0.01, 0.62, f"chosen\n{tc:.2f}", fontsize=7)
a.set_xlabel("Cutoff on predicted probability"); a.set_ylabel("Rate on test set"); a.set_ylim(0.6, 1.01)
a.legend(loc="lower right", fontsize=7); a.set_title("(a) Breast cancer logistic regression")
a = ax[1]
ya = np.array(NB["y"])
a.plot([0, 1], [0, 1], c=GREY, lw=0.8, ls="--")
log["calib"] = {}
for m in ["Logistic regression", "Random forest", "Gradient boosting", "KNN"]:
    o = np.array(NB["bc"][m]["oof"])
    fp, mp = calibration_curve(ya, o, n_bins=8, strategy="quantile")
    a.plot(mp, fp, marker="o", ms=3, c=COL[m], ls=LS[m], lw=1.2, label=f"{m} (Brier {NB['bc'][m]['brier']:.3f})")
a.set_xlabel("Predicted probability of malignancy"); a.set_ylabel("Observed share malignant")
a.legend(loc="upper left", fontsize=6.6); a.set_title("(b) Calibration, nested CV (n = 569)")
fig.tight_layout(w_pad=1.2)
save(fig, "fig9_cutoff_calibration.png")

json.dump(log, open("fig_log.json", "w"), indent=1)
print(json.dumps(log, indent=1))
