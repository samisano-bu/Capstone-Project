"""Build the combined final submission from the submitted Milestone Three .docx.
All numbers come from results.json, nested_*.json and fig_log.json."""
import copy, json, re
import numpy as np
from lxml import etree
from docx.oxml import parse_xml
from dx import Doc, P, H1, H2, NUM, REF, label, title, note, runs, W

R = json.load(open("results.json")); NB = json.load(open("nested_bc.json")); NH = json.load(open("nested_heart.json"))
FL = json.load(open("fig_log.json"))
B, H = R["bc"]["models"], R["heart"]["models"]
CORE = ["Logistic regression", "SVM, RBF", "Random forest", "KNN", "Gradient boosting"]
f3 = lambda v: f"{v:.3f}"
f2 = lambda v: f"{v:.2f}"
ci = lambda m: f"{m['ci'][0]:.3f}–{m['ci'][1]:.3f}"

# ---------------------------------------------------------------- derived numbers used in the text
six = [m for m in B if m != "Decision tree"]
bc_min6 = min(B[m]["test_auc"] for m in six)
nb_means = [NB["bc"][m]["mean"] for m in CORE]; nh_means = [NH["clean"][m]["mean"] for m in CORE]
nb_sd = np.mean([NB["bc"][m]["sd"] for m in CORE]); nh_sd = np.mean([NH["clean"][m]["sd"] for m in CORE])
lr_d, lr_t = B["Logistic regression"]["default"], B["Logistic regression"]["tuned"]
hl_d, hl_t = H["Logistic regression"]["default"], H["Logistic regression"]["tuned"]
brier_lr = B["Logistic regression"]["brier"]
nb_brier = {m: NB["bc"][m]["brier"] for m in CORE}
tuned_fp = sorted(B[m]["tuned"]["fp"] for m in six)
raw_lr, cl_lr = NH["raw"]["Logistic regression"]["mean"], NH["clean"]["Logistic regression"]["mean"]
heart_rank = sorted([m for m in H if m != "Decision tree"], key=lambda m: -H[m]["test_auc"])
gaps_ok = all(abs(H[m]["gap"]) < 0.05 for m in heart_rank)
h_ok = [m for m in heart_rank if H[m]["test_auc"] >= 0.85]
best_bc = R["bc"]["best"]
diffs_zero = all(B[m]["diff_vs_best_ci"][0] <= 0 <= B[m]["diff_vs_best_ci"][1] for m in six if m != best_bc)
assert diffs_zero, "text claims all paired intervals include zero"
assert len(h_ok) == len(heart_rank) and gaps_ok
rf_size, rf_conc = FL["rf_size"], FL["rf_concave"]
cl0 = H["Logistic regression"]["ci"][0]
assert cl0 < 0.85
dlt = {m: NH["clean"][m]["mean"] - NH["raw"][m]["mean"] for m in CORE}
assert dlt["Logistic regression"] > 0.015 and dlt["SVM, RBF"] > 0.015 and abs(dlt["KNN"]) < 0.005
assert 0.005 < dlt["Random forest"] < 0.015 and 0.005 < dlt["Gradient boosting"] < 0.015
clean_sent = ("Cleaning and encoding raised nested-CV AUC most for logistic regression "
              f"({NH['raw']['Logistic regression']['mean']:.3f} to {NH['clean']['Logistic regression']['mean']:.3f}) and the "
              f"RBF SVM ({NH['raw']['SVM, RBF']['mean']:.3f} to {NH['clean']['SVM, RBF']['mean']:.3f}), by "
              f"{min(dlt['Random forest'], dlt['Gradient boosting']):.3f}–{max(dlt['Random forest'], dlt['Gradient boosting']):.3f} for "
              "the tree ensembles, and by less than 0.001 for KNN.")

doc = Doc("m3_submitted.docx")
d = doc

# ================================================================= TITLE PAGE + CHANGE NOTE
d.set_text("Technical Report: Milestone Three Draft", "Integrated Capstone Project: Technical Report and Non-technical Report")
d.set_text("18 October 2026", "November 2026")
changes = [
    P("", indent=False),
    P("**Note to the teaching team: changes since Milestone Three.** The draft received full marks, so this report "
      "keeps its structure and most of its text. All new or revised text is highlighted, and subsections marked "
      "(New) or (Updated) hold the changes: new analyses in Sections 5.5 and 5.6 (one test split for all breast "
      "cancer models, confidence intervals, nested cross-validation, cutoffs, and Brier scores; new Figure 8); "
      "cleaned heart data in Sections 4.1, 4.2, and 5.1; a cutoff added in 5.4; rebuilt results and interpretation "
      "in Section 6 (Table 4 and Figure 5, with later figures renumbered); and revised Sections 1, 6.4, 6.5, 7.1, "
      "7.2, and 7.3. Figures 2, 3, 4, and 8 were only redrawn at a smaller height. The Non-technical Report follows "
      "the Technical Report's references.", indent=False),
]
d.insert_after(d.find("November 2026"), changes)
for _ in range(2):   # drop two of the three blank lines above the title to make room for the note
    first = d.body[0]
    if first.tag.endswith("}p") and not "".join(first.itertext()).strip(): d.body.remove(first)

# ================================================================= 1. EXECUTIVE SUMMARY
d.set_text("1. Executive Summary", "1. Executive Summary (Updated)")
d.replace_in("This project investigates", "This project investigates four proposed clinical prediction tools, and asks which one a hospital",
             "This project investigates four proposed clinical prediction tools and asks which ones a hospital")
d.replace_in("This project investigates", "using summary statistics, correlation analysis, principal component analysis, and cross-tabulations.",
             "using summary statistics, correlations, principal component analysis, and cross-tabulations.")
d.set_text("The conclusions outlined in this report",
    "The conclusions rest on three findings. First, breast cancer malignancy can be "
    f"predicted almost perfectly (ROC-AUC above 0.995 for six of seven models), so the cutoff matters more "
    "than the model: a cutoff set on training data reduced logistic regression's missed cancers from "
    f"{lr_d['fn']} of 53 to {lr_t['fn']}, at the cost of {lr_t['fp']} extra benign reviews. Second, the registry's "
    "strongest predictor of death was a recording artifact: removing death-certificate-only cases and "
    "single-outcome registries lowered ROC-AUC from 0.969 to 0.931. Third, the public heart file had "
    f"reversed labels; with the labels fixed and the data cleaned, logistic regression reached ROC-AUC "
    f"{f3(H['Logistic regression']['test_auc'])}. Cholesterol could not be predicted.")
d.set_text("My recommendations include:",
    "I recommend validating the logistic regression malignancy model on the client's own patients with a "
    "high-sensitivity cutoff, piloting the heart disease model on local angiography patients, not building the "
    "cholesterol tool, and rebuilding the registry model as a survival analysis. I also recommend checking every "
    "model for leakage, label errors, calibration, and cutoffs before deployment, so the client does not adopt a "
    "model whose accuracy comes from how the data were recorded.")

# ================================================================= 4. CLEANING
d.set_text("4.1 Cleaning and Inconsistencies", "4.1 Cleaning and Inconsistencies (Updated)")
d.replace_in("The breast cancer data had no missing values",
    "The comparisons between the two versions of models should therefore be used with caution. I will rescore all models on one split for the final report to increase confidence in the findings.",
    "For this report I retuned every breast cancer classifier compared in Section 6 and rescored it on the later "
    "split (Section 5.5).")
d.replace_in("The heart data needed more care.",
    "Reversing a label does not change ROC-AUC or accuracy, so the model scores in Section 6 are unaffected, but the disease rate is. The missing-value codes and the duplicate were left in place for this draft.",
    "I also removed the duplicate (302 patients remain) and set "
    "the remaining six out-of-range codes to missing; they are imputed inside each training fold.")
d.replace_in("The heart data needed more care.", "I therefore treat target = 0 as disease (45.5% of patients).",
             "I therefore recoded the target so that 1 means disease (45.5% of the 303 records). Other users of this "
             "widely shared copy have reported the same reversal (Burleigh, 2020).")
d.set_text("4.2 Feature Engineering and Dimensionality Reduction", "4.2 Feature Engineering and Dimensionality Reduction (Updated)")
d.replace_in("All numeric features were standardized",
    "which keeps the main ICD-O categories.",
    "which keeps the main ICD-O categories. In the heart data, chest pain type, resting ECG, ST slope, and "
    "thallium result are categories stored as numbers, so the final heart models one-hot encode them.")

# ================================================================= 5. MODELING
d.set_text("5. Modeling and Analysis", "5. Modeling and Analysis")
d.set_text("5.1 Core Models", "5.1 Core Models (Updated)")
d.replace_in("Logistic regression with an L2 penalty",
    "On breast cancer I tuned the penalty strength C over 12 values from 0.001 to 100; the heart model used the default setting.",
    "I tuned the penalty strength C over 12 values from 0.001 to 100 on both clinical datasets; the heart model "
    "reported in Milestones One and Three had used the default setting.")
d.replace_in("A random forest averages many decision trees",
    "I tuned the number of trees (100 and 300), the maximum depth, and the share of features considered at each split.",
    "For the final models I tuned the maximum depth (3, 6, 10, or unlimited), the share of features considered "
    "at each split (square root or half), the minimum leaf size (1 or 3), and the number of trees (100 or 300).")

lr_cut = lr_t["threshold"]
d.replace_in("ROC-AUC was the main metric", "For breast cancer I also report sensitivity at the default 0.5 cutoff, because missed cancers matter most for triage.",
             "For breast cancer I also report sensitivity, at the default 0.5 cutoff and at a cutoff chosen for safety "
             "(Section 5.6), because missed cancers matter most for triage.")
d.replace_in("Logistic regression with an L2 penalty", "It’s a simple and transparent model that is easy to interpret", "It is simple and easy to interpret")
new55 = [
    H2("5.5 Rescoring on One Split and Measuring Uncertainty (New)"),
    P("Milestone Three compared breast cancer models tested on two different sets of 143 patients and gave no "
      "measure of uncertainty. To fix both problems, I retuned all seven "
      "classifiers on the later split. Logistic regression, the SVMs, and the tree used the Milestone One grids, the "
      "forest and boosting used the grids in Section 5.1, and KNN searched over k, Manhattan or Euclidean distance, "
      "and uniform or distance weighting. The heart models were refit the same way on the corrected data, and each "
      "test set was scored once, after tuning."),
    P("I then measured uncertainty in two ways. First, I drew 2,000 bootstrap resamples of each test set to get a "
      "95% confidence interval for each model's ROC-AUC, plus paired intervals for the gap between each model and "
      "the top scorer (Efron & Tibshirani, 1993). Second, I ran nested, repeated cross-validation on the full "
      "datasets for five models (logistic regression, the RBF SVM, the random forest, KNN, and boosting): five outer "
      "folds, repeated three times for breast cancer and five times for heart disease, with the same five-fold grid "
      "search run inside each outer training set. Every outer score therefore comes from a model "
      "tuned without seeing that fold (Varma & Simon, 2006). To measure the effect of the heart cleaning, I also ran the "
      "nested procedure on the heart data as used in Milestone Two, with all 13 fields treated as numbers and the "
      "bad codes and duplicate left in (Figure 8b). " + clean_sent),
    *d.figure(8, "Model Comparison With Uncertainty", "figs/fig8_uncertainty.png",
              "Filled circles: held-out test set with 95% bootstrap confidence intervals (breast cancer n = 143, "
              "heart n = 76). Open squares: nested cross-validation, mean ± one standard deviation over 15 (breast "
              "cancer) or 25 (heart) outer folds. Open triangles in (b): the same nested procedure on the heart data "
              "as used in Milestone Two. Note the different x-axis ranges."),
    H2("5.6 Choosing Cutoffs and Checking the Probabilities (New)"),
    P("A model's score has to be turned into a yes-or-no flag with a cutoff, and the default of 0.5 treats a missed "
      "case and a false alarm as equally costly. In breast cancer triage, a missed cancer waits in the normal "
      "queue, while a false alarm costs only one extra early review. For each model I chose the highest cutoff that "
      "caught at least 98% of malignancies in out-of-fold predictions on the training set, a stricter target than "
      "the 0.95 in Table 1. For heart disease I aimed for 90%, "
      "since the flag would prioritize referral for an invasive test rather than rule anyone out. All cutoffs were "
      "fixed before the test sets were scored."),
    P(f"For the breast cancer logistic regression, the chosen cutoff was {lr_cut:.2f}. On the test set it raised "
      f"sensitivity from {lr_d['sens']:.3f} to {lr_t['sens']:.3f} while specificity fell from {lr_d['spec']:.3f} to "
      f"{lr_t['spec']:.3f}. I also scored the probabilities themselves with the Brier score (Brier, 1950), the mean "
      "squared error of the predicted probabilities, averaged over the outer folds of the nested cross-validation."),
]
d.insert_after(d.find("Note. (a) Breast cancer, earlier test split."), new55)

# ================================================================= 6. RESULTS
d.set_text("6.1 Model Comparison", "6.1 Model Comparison (Updated)")
tree = B["Decision tree"]
d.set_text("On breast cancer (Table 4)",
    "On breast cancer (Table 4; Figure 5a), every model except the single decision tree reached ROC-AUC above 0.995 "
    f"on the common test split. {best_bc} scored highest, but the paired bootstrap interval for its gap over each of "
    "the other five models includes zero, so this test set cannot separate them; only the tree's interval excludes zero "
    f"({f3(tree['test_auc'])}). Nested cross-validation agrees: the five nested models averaged "
    f"{min(nb_means):.3f} to {max(nb_means):.3f} (Figure 8a). The AUC and agreement criteria are both met.")
fn_lr = B["Logistic regression"]["default"]["fn"]; fn_rf = B["Random forest"]["default"]["fn"]
cut_para = P(
    f"The models differ more at the cutoff than in AUC. At 0.5, logistic regression and both SVMs missed {fn_lr} "
    f"of 53 malignancies, and KNN, the random forest, and boosting missed {fn_rf}, so none met the 0.95 sensitivity "
    "criterion; the single missed cancer reported for logistic regression in Milestone Three depended on the "
    "earlier split. At the cutoffs chosen on training data, every model except the tree caught at least "
    f"{100 * min(B[m]['tuned']['sens'] for m in six):.1f}% of malignancies while flagging {tuned_fp[0]} to {tuned_fp[-1]} "
    "of 90 benign cases (Table 4). Logistic regression "
    "and the RBF SVM had the most accurate probabilities, with nested-CV Brier scores of "
    f"{nb_brier['Logistic regression']:.3f} and {nb_brier['SVM, RBF']:.3f}, against "
    f"{min(nb_brier[m] for m in ['Random forest', 'KNN', 'Gradient boosting']):.3f}–"
    f"{max(nb_brier[m] for m in ['Random forest', 'KNN', 'Gradient boosting']):.3f} for the other three.")
d.insert_after(d.find("On breast cancer (Table 4; Figure 5a)"), [cut_para])

# ---- Table 4 rebuilt
def set_cell(tc, text, bold=False):
    ps = tc.findall(f"{{{tc.nsmap['w']}}}p")
    ppr = copy.deepcopy(ps[0].find(f"{{{tc.nsmap['w']}}}pPr"))
    for p in ps: tc.remove(p)
    for line in text.split("\n"):
        p = parse_xml(f'<w:p {W}>{runs(line, "<w:b/><w:bCs/>" if bold else "")}</w:p>')
        if ppr is not None: p.insert(0, copy.deepcopy(ppr))
        tc.append(p)

def build_table(tbl, widths, header, rows):
    w = tbl.nsmap["w"]; q = lambda t: f"{{{w}}}{t}"
    for grid in tbl.iter(q("tblGrid")):
        for g in list(grid.findall(q("gridCol"))): grid.remove(g)
        for x in widths:
            el = etree.SubElement(grid, q("gridCol")); el.set(q("w"), str(x))
        chg = grid.find(q("tblGridChange"))
        if chg is not None: grid.remove(chg); grid.append(chg)
    trs = tbl.findall(q("tr")); t_head, t_body, t_last = trs[0], trs[1], trs[-1]
    for tr in trs: tbl.remove(tr)
    def make(tmpl, cells, bold=False):
        tr = copy.deepcopy(tmpl); tcs = tr.findall(q("tc"))
        while len(tcs) < len(cells):
            tr.append(copy.deepcopy(tcs[-1])); tcs = tr.findall(q("tc"))
        for extra in tcs[len(cells):]: tr.remove(extra)
        for i, (tc, txt) in enumerate(zip(tr.findall(q("tc")), cells)):
            set_cell(tc, txt, bold)
            if i == 0:
                for p in tc.findall(q("p")):
                    ppr = p.find(q("pPr"))
                    for jc in ppr.findall(q("jc")) if ppr is not None else []: ppr.remove(jc)
        return tr
    tbl.append(make(t_head, header, bold=True))
    for i, r in enumerate(rows):
        tbl.append(make(t_last if i == len(rows) - 1 else t_body, r))
    return tbl

tbls = [e for e in d.body.iterchildren() if e.tag.endswith("}tbl")]
def row(m, reg="—"):
    b, h = B[m], H.get(m)
    bs = f"{b['tuned']['sens']:.3f} / {b['tuned']['spec']:.3f}"
    return [m, f3(b['test_auc']), bs, f3(h['test_auc']) if h else "—", reg]
rows4 = [row("Logistic regression", "0.735^b^"), row("SVM, linear"), row("SVM, RBF"), row("Decision tree"),
         row("Random forest"), row("KNN", "0.879"), row("Gradient boosting", "0.931"),
         ["Boosting, uncleaned", "—", "—", "—", "0.969^c^"]]
build_table(tbls[3], [3060, 1300, 2100, 1450, 1450],
            ["Model", "BC AUC", "BC sens. / spec.^a^", "Heart AUC", "Registry AUC"], rows4)
d.set_text("Note. BC = breast cancer; the first five BC rows",
    "*Note.* BC = breast cancer. All BC models use the same test split (n = 143); heart models use the corrected "
    "data (n = 76). Confidence intervals for the five nested models are in Figure 8. ^a^Sensitivity / specificity at the cutoff chosen on "
    "training data to catch at least 98% of malignancies. ^b^Age, year, and sex only; 20,000 uncleaned records. "
    "^c^Inflated by leakage. The tree's cutoff flags every patient because it outputs only a few distinct "
    "probabilities. Registry KNN used a 10,000-record sample.")

hr_names = {"Logistic regression": "logistic regression", "SVM, linear": "the linear SVM", "SVM, RBF": "the RBF SVM",
            "Gradient boosting": "boosting", "KNN": "KNN", "Random forest": "the random forest"}
others = ", ".join(f"{hr_names[m]} ({f3(H[m]['test_auc'])})" for m in heart_rank[1:-1])
d.set_text("On heart disease, KNN scored highest",
    f"On the corrected heart data, {hr_names[heart_rank[0]]} scored highest (ROC-AUC "
    f"{f3(H[heart_rank[0]]['test_auc'])}, 95% CI {ci(H[heart_rank[0]])}), and the other models except the tree "
    f"scored {f3(H[heart_rank[-1]]['test_auc'])} to {f3(H[heart_rank[1]]['test_auc'])} (Table 4; Figure 5b). Nested "
    f"cross-validation puts the five nested models between {min(nh_means):.3f} and {max(nh_means):.3f} with standard "
    f"deviations near {nh_sd:.2f} (Figure 8b), so they cannot be ranked. All but the tree meet the 0.85 target "
    f"with CV–test gaps under 0.05, though the best model's lower limit ({cl0:.3f}) falls just below it. At the 90% "
    f"cutoff, logistic regression caught {hl_t['tp']} of {hl_t['tp'] + hl_t['fn']} patients with disease and "
    f"flagged {hl_t['fp']} of {hl_t['fp'] + hl_t['tn']} without it. Cholesterol failed its criterion: test R² "
    "ranged from −0.306 (linear regression) to 0.043 (KNN), and the best model cut RMSE only from 46.3 to 45.3 mg/dL.")
# Figures 2-4 re-rendered shorter (same code and data); Figure 5 rebuilt
def swap_image(title_text, path, width=6.5):
    t = d.find(title_text)
    old = t._p.getnext(); old.getparent().remove(old)
    t._p.addnext(d.image(path, width, alt=title_text))
swap_image("Class Separation, Class Balance, and Cholesterol", "figs/fig2_geometry_balance.png")
swap_image("Registry Cohort and the Death-Certificate-Only Artifact", "figs/fig3_registry.png")
swap_image("Overfitting and Tuning Diagnostics", "figs/fig4_modeling.png")
swap_image("Breast Cancer and Heart Disease Performance", "figs/fig5_results_clinical.png")
swap_image("Clustering the Breast Cancer Data", "figs/fig7_unsupervised.png")
d.set_text("Breast Cancer and Heart Disease Performance", "*Breast Cancer and Heart Disease: Performance and Feature Effects*")
_f5 = [p for p in d.paras() if p.text == "Figure 5"][0]._p
_els = [_f5]
while len(_els) < 4: _els.append(_els[-1].getnext())
_anchor = d.find("The models differ more at the cutoff")._p
for _e in _els: _e.getparent().remove(_e)
for _e in _els: _anchor.addnext(_e); _anchor = _e
_t4 = [p for p in d.paras() if p.text == "Table 4"][0]._p
_els = [_t4]
while len(_els) < 4: _els.append(_els[-1].getnext())
_anchor = d.find("On breast cancer (Table 4; Figure 5a)")._p
for _e in _els: _e.getparent().remove(_e)
for _e in _els: _anchor.addnext(_e); _anchor = _e
d.set_text("Note. (a–c) Breast cancer, earlier test split.",
    "*Note.* (a) Breast cancer, common test split (n = 143). (c) Retuned random forest. (b, d) Corrected heart data; disease is the "
    "positive class. (d) Coefficients on standardized numeric features and 0/1 indicator columns; red raises the "
    "risk of disease, blue lowers it.")

# ---- 6.2
d.set_text("6.2 Interpretation", "6.2 Interpretation (Updated)")
d.set_text("In the breast cancer random forest",
    f"In the retuned breast cancer random forest, the size features (radius, perimeter, and area) account for "
    f"{rf_size:.2f} of total importance and the concavity features for {rf_conc:.2f} (Figure 5c shows the ten "
    "largest individual features), matching the "
    "clinical picture of larger, more irregular malignant nuclei. With features this correlated, group totals are "
    "more reliable than single ranks.")
cl = H["Logistic regression"]
heart_interp = [
    P("The heart logistic regression coefficients are easy to interpret (Figure 5d). The strongest signs of disease were more vessels "
      "colored on fluoroscopy, the “asymptomatic” chest pain category, a reversible thallium defect, male "
      "sex, exercise-induced angina, and ST depression, while a higher maximum heart rate and a normal thallium scan "
      f"pointed the other way. With a strong penalty (C = {R['heart']['lr_C']:.3f}), "
      "the coefficients are best read for direction and rank, not as exact odds ratios."),
]
d.insert_after(d.find("In the retuned breast cancer random forest"), heart_interp)

d.set_text("6.4 Limitations and Assumptions", "6.4 Limitations and Assumptions (Updated)")
d.set_text("The test sets are small and I did not compute",
    f"The test sets are small: the best heart model's interval runs from {cl['ci'][0]:.3f} to {cl['ci'][1]:.3f}. "
    "Both clinical datasets are decades old and come from single hospitals, so the numbers need local validation. "
    "I did not rerun the registry analysis. Its outcome is missing for most records, the model ignores follow-up "
    "time, and its boosting settings were chosen on the test set (the nine settings differed by only 0.0016 in AUC).")
d.set_text("6.5 Business Implications", "6.5 Business Implications (Updated)")
d.set_text("For the client, the malignancy flag is ready",
    "For the client, the malignancy flag is ready for local testing with a high-sensitivity cutoff. The heart disease flag meets its target but rests on 76 test patients, so it should be piloted, "
    "and the cholesterol tool should not be built. The registry model's original score would have passed standard "
    "validation despite the recording artifact, so the data should be checked before any model is trusted.")

# ================================================================= 7. RECOMMENDATIONS
d.set_text("7.1 Business Actions", "7.1 Business Actions (Updated)")
d.set_text("Validate the logistic regression malignancy model",
    "**Validate the logistic regression malignancy model on local data.** It matched the best models on AUC "
    f"({f3(B['Logistic regression']['test_auc'])}) and is the simplest to explain. At a "
    f"cutoff chosen on training data, it caught {lr_t['tp']} of 53 cancers in the test set while moving "
    f"{lr_t['fp']} of 90 benign cases to early review. It should order the pathology review queue rather than "
    "replace review, with the cutoff chosen again on the client's own validation data to catch at least 98% of cancers.")
d.set_text("Pilot the heart disease flag only after correcting",
    "**Pilot the heart disease flag on the client's own angiography patients.** With corrected labels and cleaned "
    f"data, logistic regression reached ROC-AUC {f3(cl['test_auc'])} (95% CI {ci(cl)}). Before go-live, confirm how disease is "
    "coded in local records, require the lower confidence limit to clear 0.85, and set the cutoff for at least 90% "
    "sensitivity.")
d.replace_in("Do not build the cholesterol estimator.",
    "Lipid tests remain necessary and in multiple ways the most reliable method of discovering cholesterol levels.",
    "Lipid tests remain necessary.")
d.replace_in("The malignancy model depends on the same nuclear",
    " Fundamentally, this phase has an analogous goal to the validation phase of a model.", "")
d.replace_in("Check every model before deployment", "whether built in-house or purchased with at least the following tests:",
             "whether built in-house or purchased, with at least the following tests:")
d.replace_in("Check every model before deployment", "report calibration as well as AUC, choose cutoffs",
             "report calibration as well as AUC, and choose cutoffs")
d.set_text("7.3 Further Analysis and Data Collection", "7.3 Further Analysis and Data Collection (Updated)")
d.set_text("7.2 Implementation Considerations", "7.2 Implementation Considerations (Updated)")
d.set_text("5.4 Evaluation Metrics and Hyperparameter Tuning", "5.4 Evaluation Metrics and Hyperparameter Tuning (Updated)")
d.set_text("For the final report, I plan to add bootstrap",
    "The registry is the main remaining work: its boosting settings should be chosen on a validation split, and a survival model "
    "such as Cox regression would handle follow-up time directly instead of treating vital status as a yes-or-no "
    "outcome. Clustering methods built for categorical data, such as k-prototypes, may suit the registry better "
    "than K-Means. The most useful new data would be links to Brazil's national death records, to fill in vital "
    "status for the 88% of records that lack it, and a recent, multi-site sample of FNA and angiography patients "
    "to test whether these results hold outside the original hospitals.")

# ================================================================= REFERENCES (technical)
refs_new = {
    "Brier, G. W.": "Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review, 78*(1), 1–3.",
    "Burleigh, T.": "Burleigh, T. (2020, March 20). *Using a logistic regression model to predict heart disease*. https://tylerburleigh.com/blog/2020/03/20",
    "Efron, B.": "Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.",
    "Varma, S.": "Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics, 7*, Article 91.",
}
ref_head = d.find("References")
refs = []
e = ref_head._p.getnext()
while e is not None and not (e.tag.endswith("}p") and "Appendix A" in "".join(e.itertext())):
    refs.append(e); e = e.getnext()
def key(el): return "".join(el.itertext()).strip()
existing = [(key(r), r) for r in refs if key(r)]
existing = [(k, el) for k, el in existing if not k.startswith("Hanley, J. A.")]
for k, txt in refs_new.items():
    existing.append((txt.replace("*", ""), REF(txt)))
existing.sort(key=lambda kv: kv[0].lower())
for r in refs: r.getparent().remove(r)
fixed = []
for k, el in existing:
    ppr = el.find(f"{{{el.nsmap['w']}}}pPr")
    for ind in ppr.findall(f"{{{el.nsmap['w']}}}ind"): ppr.remove(ind)
    ind = parse_xml(f'<w:ind {W} w:left="720" w:hanging="720"/>')
    rpr = ppr.find(f"{{{el.nsmap['w']}}}rPr")
    if rpr is not None: rpr.addprevious(ind)
    else: ppr.append(ind)
    fixed.append(el)
d.insert_after(ref_head, fixed)
d.set_text("References", "References (Technical Report)")

import re as _re
# note: text above is written with pre-renumbering figure numbers
_MAP = {"5": "6", "6": "7", "7": "8", "8": "5"}
_wns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_stop = d.find("References (Technical Report)")._p
for _el in list(d.body.iterchildren()):
    if _el is _stop: break
    for _t in _el.iter(_wns + "t"):
        if _t.text and "Figure" in _t.text:
            _t.text = _re.sub(r"(Figures? )([5-8])(?=\b|[a-d])", lambda m: m.group(1) + _MAP[m.group(2)], _t.text)
doc.d.save("stage_tech.docx")
print("tech ok")
