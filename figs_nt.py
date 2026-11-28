"""Figures for the Non-technical Report (plain labels, no jargon)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10,
                     "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.fontsize": 8.5, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
BLUE, RED, GREEN, ORANGE, GREY = "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "0.55"
R = json.load(open("results.json"))
def save(fig, n): fig.savefig("figs/" + n, bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# ---------------------------------------------------------------- N1: tool scorecard
fig, ax = plt.subplots(figsize=(6.5, 2.6))
tools = ["Breast biopsy\nmalignancy flag", "Heart disease\nrisk flag", "Cancer registry\nmortality model"]
scores = [R["bc"]["models"]["Logistic regression"]["test_auc"], R["heart"]["models"]["Logistic regression"]["test_auc"], 0.931]
lo = [R["bc"]["models"]["Logistic regression"]["ci"][0], R["heart"]["models"]["Logistic regression"]["ci"][0], None]
hi = [R["bc"]["models"]["Logistic regression"]["ci"][1], R["heart"]["models"]["Logistic regression"]["ci"][1], None]
targets = [0.95, 0.85, 0.80]
for i, (s, t) in enumerate(zip(scores, targets)):
    ax.barh(i, s - 0.5, left=0.5, color=[GREEN, ORANGE, BLUE][i], height=0.55)
    ax.plot([t, t], [i - 0.38, i + 0.38], c="k", lw=1.6)
    ax.text(t, i + 0.42, f"target {t:.2f}", ha="center", va="top", fontsize=7.5)
    if lo[i] is not None:
        ax.plot([lo[i], hi[i]], [i, i], c="k", lw=1); ax.plot([lo[i]] * 2, [i - .08, i + .08], c="k", lw=1)
    ax.text(0.515, i, f"score {s:.3f}" if i == 0 else f"score {s:.2f}", va="center", fontsize=9, color="white", fontweight="bold")
ax.barh(3, 0, left=0.5)
ax.text(0.505, 3, "Cholesterol estimate: explained about 4% of the variation (target 30%); not shown on this scale", va="center", fontsize=8)
ax.set_yticks(range(4)); ax.set_yticklabels(tools + ["Cholesterol\nestimator"])
ax.invert_yaxis(); ax.set_xlim(0.5, 1.0)
ax.set_xlabel("Score: 0.5 = no better than chance, 1.0 = perfect ranking (black whisker = likely range)")
fig.tight_layout(); save(fig, "nt1_scorecard.png")

# ---------------------------------------------------------------- N2: what the registry recorded
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.6), gridspec_kw={"width_ratios": [1.45, 1]})
a = ax[0]
cats = ["Confirmed by tissue\nbiopsy (135,396)", "Other methods\n(8,381)", "Known only from a\ndeath certificate (65,665)"]
other_n = 3227 + 784 + 1733 + 1213 + 176 + 1248
other_d = (3227 * .9092 + 784 * .8699 + 1733 * .8332 + 1213 * .789 + 176 * .7273 + 1248 * .4559) / other_n
rates = [0.3799, other_d, 1.0]
a.barh(range(3), [r * 100 for r in rates], color=[BLUE, GREY, RED], height=0.6)
for i, r in enumerate(rates): a.text(r * 100 - 2, i, f"{r*100:.0f}%", va="center", ha="right", color="white", fontweight="bold")
a.set_yticks(range(3)); a.set_yticklabels(cats, fontsize=8); a.invert_yaxis(); a.set_xlim(0, 100)
a.set_xlabel("Share recorded as deceased"); a.set_title("(a) Death rate by how the cancer was recorded", fontsize=9)
a = ax[1]
a.bar([0, 1], [0.969, 0.931], color=[RED, GREEN], width=0.55)
for i, v in enumerate([0.969, 0.931]): a.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=9)
a.set_xticks([0, 1]); a.set_xticklabels(["All records", "Artifact\nremoved"], fontsize=8.5)
a.set_ylim(0.5, 1.0); a.set_ylabel("Model score (0.5 = chance)"); a.set_title("(b) Score before and after", fontsize=9)
fig.tight_layout(w_pad=1.5); save(fig, "nt2_registry.png")

# ---------------------------------------------------------------- N3: 143 biopsies, two cutoffs
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.85))
for a, key, title in [(ax[0], "default", "(a) Standard cutoff (50%)"), (ax[1], "tuned", "(b) Cutoff chosen for safety")]:
    r = R["bc"]["models"]["Logistic regression"][key]
    cells = [RED] * r["tp"] + ["black"] * r["fn"] + [ORANGE] * r["fp"] + ["#d9d9d9"] * r["tn"]
    for k, c in enumerate(cells):
        x, y = k % 13, k // 13
        a.add_patch(Rectangle((x, -y), 0.86, 0.86, color=c))
    a.set_xlim(-0.2, 13.1); a.set_ylim(-11.3, 1.1); a.set_aspect("equal"); a.axis("off")
    a.set_title(title, fontsize=9.5)
    a.text(0, -11.25, f"Cancers flagged {r['tp']}   Cancers missed {r['fn']}\nBenign flagged {r['fp']}   Benign not flagged {r['tn']}",
           fontsize=8, va="bottom")
h = [Rectangle((0, 0), 1, 1, color=c) for c in [RED, "black", ORANGE, "#d9d9d9"]]
fig.legend(h, ["Cancer, flagged for early review", "Cancer, missed", "Benign, flagged (extra review)", "Benign, not flagged"],
           loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, "nt3_biopsies.png")
# ---------------------------------------------------------------- N4: what drives the heart flag
coef = R["heart"]["lr_coef"]
LAY = {"num__ca": "More blocked vessels on imaging", "cat__cp_0.0": "Chest pain recorded as \u201casymptomatic\u201d",
       "cat__thal_3.0": "Abnormal heart scan (reversible defect)", "bin__sex": "Male",
       "bin__exang": "Chest pain during exercise", "num__oldpeak": "Larger change on exercise heart tracing",
       "num__thalach": "Higher heart rate during exercise", "cat__thal_2.0": "Normal heart scan"}
import pandas as pd
c = pd.Series({k: coef[k] for k in LAY}).sort_values()
top = pd.Series(coef).abs().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(6.5, 3.0))
ax.barh(range(len(c)), c.values, color=[RED if v > 0 else BLUE for v in c.values], height=0.6)
ax.set_yticks(range(len(c))); ax.set_yticklabels([LAY[k] for k in c.index])
ax.axvline(0, c="k", lw=0.8)
ax.set_xlabel("\u2190 lowers estimated risk          raises estimated risk \u2192")
ax.set_xticks([])
fig.tight_layout(); save(fig, "nt4_heart_factors.png")
print("ok", other_n, round(other_d, 3), "top8 by size:", list(top.index[:8]))
