"""Non-technical Report and appendix updates, appended to the staged technical document."""
import copy, json
from dx import Doc, P, H1, H2, NUM, REF, label, title, note, W
from docx.oxml import parse_xml
import build_final as T          # runs the technical build and exposes its numbers

d, R, B, H = T.d, T.R, T.B, T.H

def new_num(abstract_id=2):
    numb = d.d.part.numbering_part.element
    w = numb.nsmap["w"]
    ids = [int(n.get(f"{{{w}}}numId")) for n in numb.findall(f"{{{w}}}num")]
    nid = max(ids) + 1
    numb.append(parse_xml(f'<w:num {W} w:numId="{nid}"><w:abstractNumId w:val="{abstract_id}"/>'
                          f'<w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num>'))
    return nid
NID_CRIT, NID_RECS = new_num(), new_num()
lr_t, lr_d, hl_t = T.lr_t, T.lr_d, T.hl_t
cl = H["Logistic regression"]

nt = [
    H1("Non-technical Report", page_break=True),
    P("*Which Clinical Prediction Tools Should the Health System Build? Findings for Leadership*", indent=False, align="center"),

    # ---------------------------------------------------------------- 1
    H1("1. Executive Summary"),
    P("Your clinical analytics team asked which of four proposed prediction tools deserve funding: a flag that "
      "moves likely breast cancers to the front of the pathology queue, a heart disease risk flag to help decide who "
      "is referred for angiography first, an estimate of cholesterol meant to cut down on repeat blood tests, and a "
      "model that predicts cancer deaths for comparing outcomes. To answer this without involving any of your "
      "patients, I tested each idea on public records of past patients: breast biopsies from the University of "
      "Wisconsin, heart patients from the Cleveland Clinic, and about 1.8 million cancer records from Brazil's "
      "regional cancer registries. For each tool I built several computer models that learn from past cases, then "
      "judged them only on patients they had never seen."),
    P(f"The results were mixed. The breast biopsy flag worked very well: in a test group of 143 biopsies it caught "
      f"{lr_t['tp']} of 53 cancers and sent only {lr_t['fp']} benign cases to early review. The heart disease flag "
      "worked reasonably well once an error in the public data was fixed, but it was tested on only 76 patients. "
      "The cholesterol estimate did not work. The cancer death model looked excellent at first, but part of its "
      "accuracy came from the way deaths were recorded rather than from anything about the patients."),
    P("I recommend testing the breast biopsy flag on your own patients, piloting the heart flag with a local group "
      "of angiography patients, dropping the cholesterol tool, and rebuilding the cancer death model before using "
      "it. The broader lesson is that a model can look accurate because of how its data were recorded. A short set "
      "of data checks before any model is put into use, whether it is built in-house or bought, would protect "
      "patients and avoid paying for tools that do not work."),

    # ---------------------------------------------------------------- 2
    H1("2. Introduction and Problem Definitions"),
    P("Heart disease and cancer are the two leading causes of death in the United States (Centers for Disease "
      "Control and Prevention [CDC], n.d.), and about 321,910 women are expected to be diagnosed with breast cancer "
      "in 2026 (National Cancer Institute, n.d.). Prediction tools promise to help staff focus their attention on the "
      "patients who need it most, but a tool is only worth its cost if it works on the patients it will be used on. "
      "Each tool would take staff time and money to build, validate, and maintain, so the aim of this project was "
      "to separate the ideas with real evidence behind them from those that should be dropped before any money is "
      "spent."),
    P("Each of the four proposed tools was judged against a target. To judge the three "
      "tools that sort patients into yes or no, I used a single score. If you pick one patient who has the "
      "condition and one who does not, the score is the chance that the tool rates the sick patient as higher risk. "
      "A score of 0.5 is no better than a coin toss, and 1.0 is perfect. The targets were:"),
    NUM("**Breast biopsy flag:** a score of at least 0.95, and at least 95 of every 100 cancers caught.", NID_CRIT),
    NUM("**Heart disease flag:** a score of at least 0.85 that holds up on new patients.", NID_CRIT),
    NUM("**Cholesterol estimate:** explain at least 30% of the differences in cholesterol between patients; "
        "anything less would not replace a blood test.", NID_CRIT),
    NUM("**Cancer death model:** a score of at least 0.80, with predictions that rely on medically sensible "
        "information.", NID_CRIT),
    P("I also checked whether a computer could find natural groups of patients without being told the answers, "
      "which matters for any future project that relies on that kind of grouping."),

    # ---------------------------------------------------------------- 3
    H1("3. Data Overview"),
    P("All three datasets are public and stripped of names and other direct identifiers. The breast cancer data "
      "describe 569 biopsies taken with a thin needle at the University of Wisconsin Hospitals; a computer measured "
      "the size and shape of the cell nuclei in each sample, and each biopsy was later confirmed as cancer (212) or not "
      "(357) (Street et al., 1993; Wolberg et al., 1995). The heart data cover 303 Cleveland Clinic patients who were "
      "referred for angiography, with 13 routine measurements such as age, blood pressure, cholesterol, chest pain "
      "type, and exercise test results (Janosi et al., 1988). The registry data hold 1.78 million cancer cases "
      "diagnosed in Brazil between 2000 and 2019, with the patient's age and sex, the cancer's location and type, "
      "and whether the patient was alive or dead at last contact (Medeiros, n.d.)."),
    P("The three sources differ a great deal in size and completeness. The two clinical datasets are small, a few "
      "hundred patients each, with almost every measurement filled in. The registry is large but uneven: many of "
      "its descriptive fields, such as education and marital status, are blank for a large share of patients, and "
      "only some of the regional registries record whether patients survived. That matters later, because the "
      "patients with a recorded outcome are not a random sample of everyone in the registry."),
    P("The data have real limits. The breast and heart data are decades old, come from single hospitals, and the "
      "heart patients are 68% men, so results may not carry over to your patients. In the registry, survival status "
      "is missing for 88% of cases, and some ages are impossible (up to 1,067 years). The registry also records race "
      "and education, which can reflect unequal access to care rather than biology, so any tool that uses them "
      "would need to be checked for fairness across groups before use."),

    # ---------------------------------------------------------------- 4
    H1("4. Data Cleaning, Preparation, and Exploration"),
    P("Before building anything, I checked each dataset for problems that a computer model would not notice on its "
      "own. Three mattered."),
    P("**The heart data were labeled backwards.** In the public copy, the patients marked as having heart disease "
      "had the test results of healthy people: higher heart rates during exercise, less chest pain on exertion, and "
      "fewer blocked vessels. Their number also matched the original study's count of healthy patients, and other "
      "analysts have reported the same reversal in this widely shared copy (Burleigh, 2020). I reversed "
      "the labels. Getting this wrong would have turned the tool upside down, flagging the healthiest patients as "
      "the most at risk. I also removed one patient who appeared twice and treated six impossible entries as missing."),
    P("**The registry has impossible and missing values.** I set ages above 120 to missing, kept only the 209,442 "
      "cases with a usable survival status, age, and diagnosis year, and removed four fields that are filled in only after a patient "
      "dies, since they would give the answer away."),
    P("**Some registry deaths are an artifact of record keeping.** About 31% of the cases with a known status "
      "entered the registry only through a death certificate. These patients are always recorded as dead, so a "
      "model can learn the answer from how the case was recorded rather than from the patient. Nineteen registries "
      "also recorded only one outcome for everyone. I removed both groups, leaving 141,452 cases (shown in Section 6)."),
    P("Exploring the data also showed what to expect. Benign and cancerous biopsies look very different, so a "
      "strong breast cancer result was likely. Heart patients with and without disease overlap much more. "
      "Cholesterol was only weakly related to anything else in the heart data, an early sign it would be hard to predict."),

    # ---------------------------------------------------------------- 5
    H1("5. Modeling and Analysis"),
    P("A prediction model is a set of rules a computer learns from past cases, such as how much each test result "
      "raises or lowers the chance of disease. I tried several kinds, from a simple weighted checklist (a method "
      "called logistic regression) to combinations of hundreds of small decision trees, because different methods "
      "suit different data and a simple method is easier to explain and maintain if it works as well. For the "
      "cholesterol estimate, which predicts a number rather than a yes or no, I judged models by how much of the "
      "variation in cholesterol they explained and by their typical error. I also tried methods that sort patients "
      "into groups without being told the diagnosis, to see whether the data fall into natural groups on their own."),
    P("To keep the testing fair, I set aside a quarter of the patients in each dataset before building anything and "
      "used them only once, for the final score. Because a single test group can be lucky or unlucky, I also "
      "repeated the whole process many times with different patients held out, and calculated a likely range for "
      "each score. The narrower the range, the more the score can be trusted."),
    P("A model gives each patient a percentage chance, and someone has to decide where to draw the line between "
      "“flag” and “do not flag.” The usual line is 50%, but a missed cancer is far more costly "
      "than an extra early review, so for the breast biopsy flag I set the line, using only the training patients, "
      "so that it would catch at least 98% of cancers. For the heart flag, I aimed to catch 90% of patients with "
      "disease. Finally, I checked whether the percentages themselves can be taken at face value: when the model "
      "says 30%, about 30 of 100 such patients should actually have the condition."),

    # ---------------------------------------------------------------- 6
    H1("6. Results"),
    P("Figure 1 summarizes how each tool did against its target. The rest of this section explains each result "
      "and what it means for the health system."),
    *d.figure(1, "How Each Proposed Tool Performed Against Its Target", "figs/nt1_scorecard.png",
              "Scores are on patients held out from training: logistic regression for the breast and heart flags, "
              "gradient boosting for the registry model after the recording problem was removed. Black whiskers show "
              "the likely range of the score."),
    H2("6.1 Breast Biopsy Flag"),
    P(f"The breast biopsy flag scored {T.f3(B['Logistic regression']['test_auc'])}, close to perfect. Six of the "
      "seven methods I tried scored above 0.99, and the differences between them were smaller than the uncertainty "
      "in the test, so the simplest method, logistic regression, is the sensible choice. Its percentages were "
      "also among the most trustworthy of the methods tested."),
    P(f"Where the line is drawn matters more than which method is used (Figure 2). At the usual 50% line, the model "
      f"missed {lr_d['fn']} of 53 cancers. With the line set for safety, it missed {lr_t['fn']} and flagged "
      f"{lr_t['fp']} benign biopsies for early review. In practice, that means about "
      f"{round(100 * (lr_t['tp'] + lr_t['fp']) / 143)} of every 100 biopsies would move to the front of the queue, "
      "and nearly every cancer would be among them. The models rely on what pathologists already look for: larger "
      "and more irregular cell nuclei."),
    *d.figure(2, "Outcomes for 143 Test Biopsies at Two Cutoffs", "figs/nt3_biopsies.png",
              "Each square is one biopsy. The safety cutoff was chosen using training patients only, before these "
              "143 biopsies were scored."),
    H2("6.2 Heart Disease Flag"),
    P(f"After the labels were corrected, the heart flag scored {T.f2(cl['test_auc'])}, above the 0.85 target. The "
      f"likely range was {cl['ci'][0]:.2f} to {cl['ci'][1]:.2f}, however, so with only 76 test patients it is not "
      f"certain the tool would clear the target on your patients. Set to catch most disease, it found {hl_t['tp']} of "
      f"{hl_t['tp'] + hl_t['fn']} patients with heart disease and also flagged {hl_t['fp']} of "
      f"{hl_t['fp'] + hl_t['tn']} without it. The strongest warning signs were more blocked vessels on imaging, an "
      "abnormal heart scan, chest pain during exercise, a larger change on the exercise ECG, and male sex, which are "
      "the same signs cardiologists already use."),
    *d.figure(3, "What Raises and Lowers the Heart Disease Flag", "figs/nt4_heart_factors.png",
              "Bar length shows how strongly each finding moved the flag's estimate in the simple model chosen for "
              "the heart flag. Only the eight strongest findings are shown."),
    H2("6.3 Cholesterol Estimate"),
    P("No method could estimate cholesterol from the other information. The best explained only about 4% of the "
      "differences between patients, against a target of 30%, and its typical error was barely smaller than simply "
      "guessing the average for everyone (45 versus 46 mg/dL). A blood test remains necessary."),
    H2("6.4 Cancer Death Model"),
    P("On all registry records, the death model scored 0.969, which looks excellent. Part of that came from the "
      "recording problem described in Section 4: patients known only from a death certificate are always recorded "
      "as dead, so the model had simply learned to spot them (Figure 4a). Once they were removed, the score fell to "
      "0.931 (Figure 4b). That is still above target, but the model's most important input was the year of "
      "diagnosis, which mostly reflects how long patients had been followed, and its third most important was which "
      "registry sent the record. Neither says anything about the patient's cancer, so the model is not ready for use."),
    *d.figure(4, "The Registry Recording Problem", "figs/nt2_registry.png",
              "(a) Number of cases in parentheses; 209,442 cases with a known status. (b) Model score on all "
              "records and after removing death-certificate-only cases and single-outcome registries."),
    H2("6.5 Finding Natural Groups"),
    P("Without being told the diagnoses, a grouping method split the breast biopsies into two groups that matched "
      "the true diagnosis 91% of the time. The heart and registry data showed much weaker natural groups. A warning "
      "came out of this work too: the standard automatic scores used to judge such groupings preferred worse "
      "groupings twice, including one that put nearly every patient in a single group. Groupings should be checked "
      "against known answers before anyone relies on them."),
    H2("6.6 What These Results Mean"),
    P("These results come from public data that are old and from other hospitals, and the test groups were small. "
      "They are good evidence about which ideas are promising, but not proof that any tool will work on your "
      "patients. The breast biopsy flag is promising, the heart flag needs a local trial, the cholesterol tool should "
      "stop, and the death model needs to be rebuilt. The registry result also shows how a tool can pass normal "
      "testing and still be wrong for reasons that only a careful look at the data reveals."),

    # ---------------------------------------------------------------- 7
    H1("7. Recommendations"),
    P("Table 1 summarizes the decision for each tool, followed by the main actions and what it would take to carry them out."),
    label("Table", 1), title("Recommended Decision for Each Tool"),
    "TABLE",
    P("*Note.* Scores range from 0.5 (no better than chance) to 1.0 (perfect).", indent=False),
    H2("7.1 Actions"),
    NUM("**Test the breast biopsy flag on your own patients.** Run it on past biopsies from your pathology "
        "department, reset the cutoff so it catches at least 98% of cancers, and use it only to order the review "
        "queue. Every biopsy would still be reviewed by a pathologist.", NID_RECS),
    NUM("**Pilot the heart disease flag.** Try it on a recent group of your angiography patients, confirm that "
        "disease is recorded the right way round, and proceed only if its score stays clearly above 0.85.", NID_RECS),
    NUM("**Stop work on the cholesterol estimate.** The information needed to replace a blood test is not in "
        "routine records.", NID_RECS),
    NUM("**Rebuild the cancer death model before use.** It should measure how long each patient was followed and "
        "account for differences between registries.", NID_RECS),
    NUM("**Adopt a data check for every model, built or bought.** Before go-live, confirm that the outcome is "
        "recorded correctly, look for fields that give the answer away, check that the percentages can be taken at "
        "face value, and choose the cutoff based on the cost of each kind of mistake.", NID_RECS),
    H2("7.2 Putting This Into Practice"),
    P("The breast biopsy flag depends on computer measurements of cell images, which pathology laboratories do not "
      "routinely produce. The main cost would be a validated image-analysis system, not the model itself. Any tool "
      "should first run silently in the background, scoring cases without affecting care, so its real accuracy can "
      "be measured before anyone acts on it. Pathologists and cardiologists should help set the cutoffs, since they "
      "bear the cost of misses and false alarms. Any model that uses race or education needs a fairness review, and "
      "someone should own each tool after launch, checking regularly that its accuracy has not drifted."),
    H2("7.3 Next Steps"),
    P("The most useful next step is to gather a recent sample of your own breast biopsies and angiography patients, "
      "with outcomes confirmed, to test the two promising tools. For the cancer death model, linking registry "
      "records to national death records would fill in the missing survival status, and a model built around "
      "follow-up time would give a fairer picture of outcomes."),

    H1("References (Non-technical Report)", page_break=True),
]
NT_REFS = [
    "Burleigh, T. (2020, March 20). *Using a logistic regression model to predict heart disease*. https://tylerburleigh.com/blog/2020/03/20",
    "Centers for Disease Control and Prevention. (n.d.). *FastStats: Leading causes of death*. National Center for Health Statistics. Retrieved October 18, 2026, from https://www.cdc.gov/nchs/fastats/leading-causes-of-death.htm",
    "Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart disease* [Data set]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/45/heart+disease",
    "Medeiros, J. P. (n.d.). *Cancer data Brazil* [Data set]. Kaggle. https://www.kaggle.com/datasets/joaopedromedeiros/cancer-data-brazil",
    "National Cancer Institute. (n.d.). *Cancer stat facts: Female breast cancer*. Surveillance, Epidemiology, and End Results Program. Retrieved October 18, 2026, from https://seer.cancer.gov/statfacts/html/breast.html",
    "Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. In *Biomedical Image Processing and Biomedical Visualization* (Proceedings of SPIE Vol. 1905, pp. 861–870). SPIE.",
    "Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1995). *Breast cancer Wisconsin (diagnostic)* [Data set]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
]
nt += [REF(r) for r in NT_REFS]

# ---- decision table: copy of Table 4's XML, rebuilt with 4 columns
tbl4 = [e for e in d.body.iterchildren() if e.tag.endswith("}tbl")][3]
nt_tbl = T.build_table(copy.deepcopy(tbl4), [2100, 1500, 3060, 2700], ["Tool", "Decision", "Why", "Next step"], [
    ["Breast biopsy flag", "Test locally", f"Score {T.f3(B['Logistic regression']['test_auc'])}; caught {lr_t['tp']} of 53 cancers", "Run on past local biopsies"],
    ["Heart disease flag", "Pilot", f"Score {T.f2(cl['test_auc'])}, but small test group", "Trial with local angiography patients"],
    ["Cholesterol estimate", "Stop", "Explained about 4% of variation", "Keep blood tests"],
    ["Cancer death model", "Rebuild", "Score inflated by record keeping", "Add follow-up time"],
])
# keep the small decision table on one page
_w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_rows = nt_tbl.findall(_w + "tr")
for _tr in _rows[:-1]:
    for _p in _tr.iter(_w + "p"):
        _ppr = _p.find(_w + "pPr")
        if _ppr is None:
            _ppr = parse_xml(f'<w:pPr {W}/>'); _p.insert(0, _ppr)
        _ppr.insert(0, parse_xml(f'<w:keepNext {W}/>'))
nt = [nt_tbl if e == "TABLE" else e for e in nt]

ref_head_tech = d.find("References (Technical Report)")
# technical references end where Appendix A starts
appA = d.find("Appendix A: Use of AI")
d.insert_after(appA._p.getprevious(), nt)

# ---------------------------------------------------------------- appendices
d.set_text("Appendix A: Use of AI", "Appendix A: Use of AI (Both Reports)")
last_ai = d.find("I checked any text suggestion")
d.insert_after(last_ai, [
    P("For this final submission I used Claude again. My main prompt was: “alright read the guidelines and "
      "rubric and start working on the final document,” with my Milestone Three submission and the Integrated "
      "Capstone rubric in my folder, followed by a request to audit the finished draft and keep the writing natural. "
      "It proposed and ran the new analyses in Sections 5.5 and 5.6 (rescoring on one split, bootstrap intervals, "
      "nested cross-validation, cleaned heart data, and cutoff selection), made Figure 5 and rebuilt Figure 6 from "
      "those results, re-rendered Figures 2, 3, 4, and 8 at a smaller height from the same code and data, made the "
      "Non-technical Report figures, drafted the new and updated text in both reports, and checked every number "
      "against the output of the code. [[Add a link to the AI conversation here.]] [[Describe how you reviewed "
      "and revised the final version.]]"),
])
d.replace_in("The notebooks for Milestones One and Two",
    "which has been added to the repository with the Milestone Two source code.",
    "which has been added to the repository with the Milestone Two source code. The new analyses and figures "
    "for this final report come from analysis.py, nested.py, figs.py, and figs_nt.py, which I am adding to the "
    "repository with this submission, along with the version of make_m3_figures.py that draws Figures 2–4 and 8 "
    "at their new heights.")

# ---- make sure the body font is Times New Roman even where no run sets it
st = d.d.styles.element
dd = st.find(f"{{{st.nsmap['w']}}}docDefaults")
rpr = dd.find(f".//{{{st.nsmap['w']}}}rPr")
if rpr.find(f"{{{st.nsmap['w']}}}rFonts") is None:
    rpr.insert(0, parse_xml(f'<w:rFonts {W} w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="Times New Roman" w:cs="Times New Roman"/>'))


# ---------------------------------------------------------------- audit fixes (applied to the built text)
R_ = d.replace_in
d.set_text("Without being told the diagnoses",
    "Without being told the diagnoses, a grouping method sorted the breast biopsies into two groups that matched the "
    "true diagnosis 91% of the time; the heart and registry data showed much weaker groups. The automatic scores "
    "normally used to judge such groupings twice preferred a worse grouping, so groupings need checking against known "
    "answers.")
d.set_text("These results come from public data",
    "These results come from old public data and small test groups, so they show which ideas are promising rather "
    "than proving that any tool will work on your patients. The registry result shows that a tool can pass normal "
    "testing and still be wrong.")

R_("Your clinical analytics team asked", "then judged them only on patients they had never seen.", "then judged them on patients set aside from training.")
d.set_text("To keep the testing fair",
    "To keep the testing fair, I set aside a quarter of the patients in each dataset before building anything and "
    "judged each model on those held-out patients. For the breast and heart tools, I also calculated a likely range "
    "for each score (the narrower the range, the more the score can be trusted) and repeated the whole process many "
    "times with different patients held out, to check that the results did not depend on one particular split.")
R_("A model gives each patient a percentage chance", "Finally, I checked whether the percentages themselves can be taken at face value: when the model says 30%, about 30 of 100 such patients should actually have the condition.",
   "Finally, I checked how accurate the percentages themselves are: ideally, when the model says 30%, about 30 of 100 such patients have the condition.")
R_("The registry has impossible and missing values.", "removed four fields that are filled in only after a patient dies,", "removed four fields that are filled in mostly after a patient dies,")
R_("The three sources differ a great deal", "many of its descriptive fields, such as education and marital status, are blank for a large share of patients,", "many of its descriptive fields are mostly empty,")
R_("The breast biopsy flag scored", "Its percentages were also among the most trustworthy of the methods tested.", "Its percentages were also among the most accurate of the methods tested.")
R_("Your clinical analytics team asked", "who is referred for angiography first,", "who is referred first for angiography (an X-ray test of the heart's arteries),")
R_("Heart disease and cancer are the two leading causes of death in the United States (Centers",
   "Prediction tools promise to help staff focus their attention on the patients who need it most, but",
   "Prediction tools could help staff decide which patients to see first, but")
R_("I also checked whether a computer could find natural groups", ", which matters for any future project that relies on that kind of grouping.", ".")
R_("The data have real limits.", "The data have real limits.", "The data also have limits.")
R_("Some registry deaths are an artifact", "leaving 141,452 cases (shown in Section 6).", "leaving 141,452 cases.")
R_("A prediction model is a set of rules", "hundreds of small decision trees,", "hundreds of small decision trees (simple yes-or-no rule sets),")
d.set_text("To keep the testing fair",
    "To keep the testing fair, I set aside a quarter of the patients in each dataset before building anything and "
    "used them only once, for the final score. From that test group I also calculated a likely range for each score; "
    "the narrower the range, the more the score can be trusted. Because a single test group can be lucky or unlucky, "
    "I then repeated the whole process many times with different patients held out, to check that the results did "
    "not depend on one particular split.")
R_("A model gives each patient a percentage chance", "where to draw the line between", "where to draw the line, or cutoff, between")
d.set_text("Note. Scores are on patients held out",
    "*Note.* Scores are on patients held out from training: logistic regression for the breast and heart flags, "
    "gradient boosting for the registry model after the recording problem was removed. Black whiskers show the "
    "likely range of the score (none was computed for the registry model).")
R_("Where the line is drawn matters more", "In practice, that means about", "In a group with a similar share of cancers, that means about")
R_("After the labels were corrected, the heart flag", "After the labels were corrected, the heart flag",
   "After the labels were corrected and the data cleaned, the heart flag")
R_("After the labels were corrected and the data cleaned",
   "The strongest warning signs were more blocked vessels on imaging, an abnormal heart scan, chest pain during exercise, a larger change on the exercise ECG, and male sex, which are the same signs cardiologists already use.",
   "Figure 3 shows what moved its estimate most. More blocked vessels on imaging, an abnormal heart scan, chest pain during exercise, and male sex raised the estimated risk, while a higher heart rate during the exercise test lowered it. These are familiar risk factors and test findings for coronary artery disease.")
R_("On all registry records, the death model", "Once they were removed, the score fell", "Once these cases and the single-outcome registries were removed, the score fell")
R_("Adopt a data check for every model", "Before go-live,", "Before launch,")
R_("The breast biopsy flag depends on computer measurements",
   "The breast biopsy flag depends on computer measurements of cell images, which pathology laboratories do not routinely produce. The main cost would be a validated image-analysis system, not the model itself.",
   "The breast biopsy flag depends on computer measurements of cell nuclei taken from digitized slide images, so the main cost would be a validated image-analysis system to produce them, not the model itself.")
R_("After the labels were corrected and the data cleaned", "The likely range was", "The likely range was about")
d.replace_in("Pilot the heart disease flag on the client's own angiography patients.", "Before go-live,", "Before launch,")
d.set_text("Requests to check the draft, confirm all references",
    "Requests to check the draft and confirm all references and claims against the code notebooks.")
R_("A few critical ways the AI tool helped me",
   "A few critical ways the AI tool helped me were flagging the reversed heart labels in the heart disease dataset, flagging the different breast cancer test splits.",
   "The AI tool flagged the reversed heart labels and the two different breast cancer test splits.")
d.set_text("I checked any text suggestion",
    "I checked every text suggestion, piece of code, and graph it provided, and implemented them in this project myself.")
R_("The notebooks for Milestones One and Two", "The figures in this report were produced by make_m3_figures.py,",
   "Figures 1–4, 7, and 8 of the Technical Report were produced by make_m3_figures.py,")
# ---- run-level wording fixes (exact substrings inside a single run; each must apply exactly once)
_RUNFIX = {
 "Both datasets are moderately imbalanced (Figure 2c),": "Breast cancer is moderately imbalanced and heart disease close to balanced (Figure 2c),",
 "since a model explaining less than a third of the variation would not replace a lab test": "since a model explaining less than 30% of the variation would not replace a lab test",
 "The Brier score measures whether predicted probabilities are well calibrated.": "The Brier score measures how accurate the predicted probabilities are, which depends on both ranking and calibration.",
 "It also helped me write code to compute values that were not in my earlier milestones:": "For Milestone Three, it also helped me write code to compute values that were not in my earlier milestones:",
 "age, sex, cp, trestbps, chol": "age, sex, cp, trestbps, chol, fbs",
 "Age, sex, chest pain type, blood pressure, cholesterol": "Age, sex, chest pain type, blood pressure, cholesterol, fasting blood sugar",
 "thalach, exang, oldpeak, ca, thal": "restecg, thalach, exang, oldpeak, slope, ca, thal",
 "Exercise test results, vessels on fluoroscopy, thallium scan": "Resting ECG, exercise test results, vessels on fluoroscopy, thallium scan",
}
_hits = {k: 0 for k in _RUNFIX}
for _t in d.body.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"):
    if _t.text:
        for _a, _b in _RUNFIX.items():
            if _a in _t.text and _b not in _t.text:
                _t.text = _t.text.replace(_a, _b); _hits[_a] += 1
assert all(v == 1 for v in _hits.values()), _hits
_YEAR = {"Janosi et al., 1988": "Janosi et al., 1989", "Wolberg et al., 1995": "Wolberg et al., 1993",
         "Detrano, R. (1988)": "Detrano, R. (1989)", "Street, W. (1995)": "Street, W. (1993)"}
for _t in d.body.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"):
    if _t.text:
        for _a, _b in _YEAR.items(): _t.text = _t.text.replace(_a, _b)
# ---- place Figure 4 right after the 5.4 metrics paragraph and Figure 6 right after the first 6.1 paragraph
#      (both still follow their first mention); this removes two large page-break gaps
def _move_fig(label_text, anchor_start):
    lab = [p for p in d.paras() if p.text == label_text][0]._p      # first match = Technical Report figure
    els = [lab]
    while len(els) < 4: els.append(els[-1].getnext())
    anc = d.find(anchor_start)._p
    for e in els: e.getparent().remove(e)
    for e in els: anc.addnext(e); anc = e
_move_fig("Figure 4", "ROC-AUC was the main metric")
_move_fig("Figure 6", "On breast cancer (Table 4; Figure 6a)")
# ---- show Technical Report figures slightly narrower (6.0 in) to cut page-break gaps
_WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_TECH_W = int(6.0 * 914400)
_stop_nt = [p for p in d.paras() if p.text == "Non-technical Report"][0]._p
for _el in list(d.body.iterchildren()):
    if _el is _stop_nt: break
    for _inl in _el.iter(_WP + "inline"):
        _ext = _inl.find(_WP + "extent"); cx, cy = int(_ext.get("cx")), int(_ext.get("cy"))
        if cx > _TECH_W:
            f = _TECH_W / cx
            for _e in [_ext] + list(_inl.iter(_A + "ext")):
                _e.set("cx", str(int(int(_e.get("cx")) * f))); _e.set("cy", str(int(int(_e.get("cy")) * f)))
# ---- highlight everything new or revised in the Technical Report (the clarifier asks for this)
import highlight as HL
from docx import Document as _Doc
_old = HL.old_texts("m3_submitted.docx")
_oldrows = set()
for _tb in _Doc("m3_submitted.docx").element.body.iter(HL.W + "tbl"):
    for _tr in _tb.iter(HL.W + "tr"):
        _oldrows.add(HL.norm(" | ".join(HL.para_text(c) for c in _tr.iter(HL.W + "tc"))))
_stop = [p for p in d.paras() if p.text == "Non-technical Report"][0]._p
_paras, _rows = [], 0
for _el in list(d.body.iterchildren()):
    if _el is _stop: break
    if _el.tag == HL.W + "p": _paras.append(_el)
    elif _el.tag == HL.W + "tbl":
        for _tr in _el.iter(HL.W + "tr"):
            _rt = HL.norm(" | ".join(HL.para_text(c) for c in _tr.iter(HL.W + "tc")))
            if _rt not in _oldrows:
                _rows += 1
                for _p in _tr.iter(HL.W + "p"):
                    HL.highlight_ranges(_p, [(0, len(HL.para_text(_p)))])
_counts = HL.mark_changes(_paras, _old)
print("highlighted paragraphs (whole, partial):", _counts, "table rows:", _rows)
for pm in d.body.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pgMar"):
    pm.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}gutter", "0")
d.d.core_properties.title = "Integrated Capstone Project: Technical and Non-technical Reports"
d.d.core_properties.author = "Sean Amisano"
d.d.save("final.docx")
print("final ok")
