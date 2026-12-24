"""
Generates the supplementary material of the manuscript from the audited artefacts.

S1  Exclusion protocol: every variable removed from the predictor matrix, with its rationale.
S2  Complete inventory of the 35 active predictors, with beta, OR [95% CI], significance
    and bootstrap selection frequency.
S4  Subset size, cross-validated inside training; S5 calibration and S6 triage tiers of the
    108-feature model; S7 sensitivity of the short-form cut-points; S8 all paired differences;
    S9 coding of the answer "don't know" in the question on death by suicide in the family.

English renderings of the item content are kept in this file so that any
revision of the wording is versioned alongside the code that produces the table.

Usage (from the repository root):  python src/make_supplementary.py
"""

import os

import pandas as pd
from _audit import Run

# Writes into the manuscript tree when it is present, which is how it is run by the
# authors; a clone of this repository alone has no ../paper, so it falls back to results/.
PAPER = "../paper/psych-assessment"
OUT = f"{PAPER}/supplementary.tex" if os.path.isdir(PAPER) else "results/supplementary.tex"

# ------------------------------------------------------------ English renderings
EN = {
    "PHQ8_Item_1": "Feeling down, depressed, irritable or hopeless",
    "PHQ8_Item_2": "Little interest or pleasure in doing things",
    "PHQ8_Item_5": "Poor appetite, weight loss, or overeating",
    "PHQ8_Item_6": "Feeling bad about oneself; feeling like a failure or having let others down",
    "PHQ8_Item_8": "Psychomotor retardation or agitation noticeable to others",
    "GAD7_Item_2": "Not being able to stop or control worrying",
    "CAPE15_Item_2": "Feeling that some people are not what they seem to be",
    "CAPE15_Item_3": "Feeling as if one is being persecuted in some way",
    "CAPE15_Item_5": "Feeling that people look at one oddly because of one's appearance",
    "CAPE15_Item_8": "Feeling as if one's thoughts were not one's own",
    "CAPE15_Item_9": "Thoughts so intense that others might overhear them",
    "CAPE15_Item_10": "Thoughts echoing or repeating in one's mind",
    "CAPE15_Item_11": "Feeling under the control of an external force or power",
    "CAPE15_Item_12": "Feeling that a double has replaced a family member, friend or acquaintance",
    "CAPE15_Item_15": "Seeing objects, people or animals that others cannot see",
    "SPSIR_Item_5": "Belief that one's problems can be solved",
    "SPSIR_Item_6": "Waiting for problems to resolve themselves before acting",
    "BHS_Item_2": "Might as well give up, since nothing can be improved on one's own",
    "BHS_Item_3": "When things go badly, it helps to know they cannot stay that way forever",
    "BHS_Item_6": "Expecting to obtain what one cares about in the future",
    "BHS_Item_7": "The future appears dark",
    "BHS_Item_9": "Unable to make things change, with no reason to believe one ever will",
    "BHS_Item_11": "Everything ahead looks more unpleasant than pleasant",
    "BHS_Item_14": "Things do not work out the way one would want",
    "BHS_Item_16": "Never getting what one wants, so wanting anything is pointless",
    "BHS_Item_18": "The future seems vague and uncertain",
    "ERQ_Item_3": "Thinking about something else in order to feel less bad",
    "ERQ_Item_8": "Controlling emotions about things by changing how one thinks about them",
    "CBTSQ_Item_4": "Motivating oneself by doing things",
    "CBTSQ_Item_7": "Communicating one's needs effectively",
    "CBTSQ_Item_14": "Noticing negative thought patterns as they occur",
    "BIO_Patient_Prior_Treatment": "Personal history of psychiatric or psychological treatment",
    "BIO_Family_Prior_Treatment": "Family history of psychiatric or psychological treatment",
    "BIO_Family_Attempt": "Family history of suicide attempt",
    "BIO_Family_Death": "Death by suicide in the family (no, yes, don't know)",
}
INSTRUMENT = {"PHQ8": "PHQ-8", "GAD7": "GAD-7", "CAPE15": "CAPE-P15", "SPSIR": "SPSI-R",
              "BHS": "BHS", "ERQ": "ERQ-CA", "CBTSQ": "CBT-SQ", "BIO": "Contextual"}

# Fixes two labels that the source file left as raw column names.
# The third entry corrects an item number: the results file labels the column
# "cape-p15_1_2" as CAPE-P15 item 1 because its name carries a typo, but the column
# holds item 2. Applied before the joins, so the tables downstream use the right number.
RELABEL = {"cape-p15_15_0": "CAPE15_Item_15", "cbt_14_0": "CBTSQ_Item_14",
           "CAPE15_Item_1": "CAPE15_Item_2"}
# Label -> raw column map, needed to join with selection stability.
RAW = {"PHQ8_Item_%d" % i: "phq9_%d_0" % i for i in range(1, 9)}
RAW |= {"GAD7_Item_%d" % i: "gad7_%d_0" % i for i in range(1, 8)}
RAW |= {"CAPE15_Item_%d" % i: "cape-p15_%d_0" % i for i in range(1, 16)}
RAW |= {"SPSIR_Item_%d" % i: "rps_%d_0" % i for i in range(1, 26)}
RAW |= {"BHS_Item_%d" % i: "beck_%d_0" % i for i in range(1, 21)}
RAW |= {"ERQ_Item_%d" % i: "erq_%d_0" % i for i in range(1, 11)}
RAW |= {"CBTSQ_Item_%d" % i: "cbt_%d_0" % i for i in range(1, 17)}
# The source file names CAPE-P15 item 2 "cape-p15_1_2" and item 13 "cape-pe15_13_0";
# both are typos in the column header, not in the data. An earlier version read the
# first digit of "cape-p15_1_2" as the item number and labelled it item 1, which is the
# item about hints and double meanings. The column holds item 2, about people not being
# what they seem, so it is labelled accordingly here.
RAW |= {"CAPE15_Item_2": "cape-p15_1_2", "CAPE15_Item_13": "cape-pe15_13_0",
        "CBTSQ_Item_14": "cbt_14_0",
        "BIO_Patient_Prior_Treatment": "tto_previo",
        "BIO_Family_Prior_Treatment": "tto_familiar_previo",
        "BIO_Family_Attempt": "sui_familia", "BIO_Family_Death": "suicidio_familiar"}

# ----------------------------------------------------------------- S1 source data
SIQ_ITEMS = [
    "I thought it would be better if I were not alive",
    "I thought about killing myself",
    "I thought about how I would kill myself",
    "I thought about when I would kill myself",
    "I thought about people dying",
    "I thought about death",
    "I thought about what to write in a suicide note",
    "I thought about writing a will",
    "I thought about telling people I plan to kill myself",
    "I thought about how people would feel if I killed myself",
    "I wished I were dead",
    "I thought that killing myself would solve my problems",
    "I thought others would be happier if I were dead",
    "I wished I had never been born",
    "I thought no one cared whether I lived or died",
]
AGGREGATES = [
    ("phq9\\_total\\_0", "PHQ-8 total score (items 1--8)", "Aggregate of constituent items"),
    ("gad7\\_total\\_0", "GAD-7 total score", "Aggregate of constituent items"),
    ("cape-p15\\_total\\_0", "CAPE-P15 total score", "Aggregate of constituent items"),
    ("rps\\_total\\_0", "SPSI-R total score", "Aggregate of constituent items"),
    ("beck\\_total\\_0", "BHS total score", "Aggregate of constituent items"),
    ("cape-p15\\_pi\\_0", "CAPE-P15 paranoid ideation subscale", "Aggregate of constituent items"),
    ("cape-p15\\_be\\_0", "CAPE-P15 bizarre experiences subscale", "Aggregate of constituent items"),
    ("cape-p15\\_pa\\_0", "CAPE-P15 perceptual anomalies subscale", "Aggregate of constituent items"),
    ("cbt\\_ac\\_0", "CBT-SQ behavioural activation subscale", "Aggregate of constituent items"),
    ("cbt\\_rc\\_0", "CBT-SQ cognitive restructuring subscale", "Aggregate of constituent items"),
    ("erc\\_rc\\_0", "ERQ-CA cognitive reappraisal subscale", "Aggregate of constituent items"),
    ("er\\_es\\_0", "ERQ-CA expressive suppression subscale", "Aggregate of constituent items"),
]
ADMIN = [
    ("id", "Participant identifier", "Administrative; no clinical content"),
    ("fecha\\_0", "Assessment date", "Administrative; no clinical content"),
    ("curso", "Class group", "Administrative; no clinical content"),
    ("establecimiento", "School identifier",
     "Excluded from the predictor matrix; retained solely as the grouping variable for leave-one-school-out validation"),
    ("grupo", "Trial allocation arm",
     "Excluded to prevent the model from encoding trial design rather than clinical state"),
    ("gad7\\_8\\_0", "Eighth GAD-7 column",
     "Not part of the validated seven-item GAD-7 scoring; excluded"),
]


def esc(s):
    return str(s).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")


def _n(v, d=3):
    t = f"{v:.{d}f}"
    return f"$-{t[1:]}$" if t.startswith("-") else t


def _section(title, intro, spec, header, rows, note=""):
    return "\n".join([rf"\newpage\section*{{{title}}}", intro,
                      rf"\begin{{center}}\footnotesize\setlength{{\tabcolsep}}{{3pt}}\begin{{tabular}}{{@{{}}{spec}@{{}}}}\toprule",
                      header + r" \\ \midrule", *[r + r" \\" for r in rows],
                      r"\bottomrule\end{tabular}\end{center}", note])


def size_table():
    t = pd.read_csv("results/S4_size_cross_validation.csv")
    rows = []
    for _, r in t.iloc[[*range(1, len(t)), 0]].iterrows():
        delta = "---" if r["Items"] == "20" else (
            f"{_n(r['Minus 20 items'], 4)} [{_n(r['CI95 low'], 4)}, {_n(r['CI95 high'], 4)}]")
        rows.append(f"{r['Items']} & {r['AUC']:.3f} & {r['PR AUC']:.3f} & {delta} & "
                    f"{100*r['Folds with six dimensions']:.0f} & "
                    f"{100*r['Folds with both history items']:.0f}")
    return _section("Supplementary Table S4: Number of items, cross-validated within training",
                    r"Ten-fold cross-validation repeated 10 times within the training partition; items were "
                    r"ranked anew in every fold and the hold-out was not used. Difference in AUC with "
                    r"respect to 20 items, with 95\% confidence interval corrected for overlapping folds.",
                    "lccccc", r"\textbf{Items} & \textbf{AUC} & \textbf{PR AUC} & \textbf{Difference [95\% CI]}"
                    r" & \textbf{Six dimensions (\% folds)} & \textbf{Both history items (\% folds)}", rows,
                    r"\noindent\footnotesize In a few folds the model retained fewer variables than the size "
                    r"requested (26 to 30 items: " + ", ".join(
                        str(v) for v in t.set_index("Items").loc[["26", "27", "28", "29", "30"],
                                                                 "Folds with fewer items"]) +
                    r" of 100 folds); all retained variables were then used. \normalsize")


def calibration_table():
    full = pd.read_csv("results/P1E7_calibration_advanced.csv")
    short = pd.read_csv("results/S1_short_form_calibration.csv").set_index(["Model", "Metric"])
    rows = []
    for name, old, new, d in [("Calibration intercept", "Intercept (calibration-in-the-large)", "Intercept", 3),
                              ("Calibration slope", "Calibration slope", "Slope", 3),
                              ("Integrated calibration index", "ICI", "ICI", 3),
                              ("Brier score", "Brier", "Brier", 4)]:
        cells = [_n(full.loc[i, old], d) for i in (0, 1)]
        for model in ("Uncalibrated", "Isotonic"):
            r = short.loc[(model, new)]
            cells.append(f"{_n(r['Estimate'], d)} [{_n(r['CI95 low'], d)}, {_n(r['CI95 high'], d)}]")
        rows.append(" & ".join([name, *cells]))
    return _section("Supplementary Table S5: Calibration metrics",
                    r"Hold-out calibration before and after isotonic regression, for the 108-variable model "
                    r"and the short form. The intercept is estimated jointly with the slope; 0 and 1, "
                    r"respectively, denote perfect calibration. Brackets: 95\% bootstrap confidence interval.",
                    "lcccc", r"& \textbf{108, uncal.} & \textbf{108, isotonic} & "
                    r"\textbf{Short form, uncal.} & \textbf{Short form, isotonic}", rows)


def full_model_tiers():
    t = pd.read_csv("results/P1E10_triage_thresholds.csv")
    rows = []
    for _, r in t.iterrows():
        last = "--- & ---" if pd.isna(r["Cumulative recall"]) else (
            f"{r['Cumulative recall']:.3f} & {r['Cumulative NNS']:.2f}")
        rows.append(f"{r['Tier']} & {r['n']} & {r['True cases']} & {r['Tier precision']:.3f} & {last}")
    return _section("Supplementary Table S6: Three-tier protocol of the 108-variable model",
                    r"Same criteria and procedure as for the short form; $N=462$, 88 at high risk.",
                    "lccccc", r"\textbf{Tier} & \textbf{$n$} & \textbf{Cases} & \textbf{Precision} & "
                    r"\textbf{Cumulative recall} & \textbf{NNS}", rows)


def nested_cut_table():
    cuts = pd.read_csv("results/S3_nested_cutpoints.csv").set_index("Item selection")
    tiers = pd.read_csv("results/S3_nested_triage_tiers.csv")
    names = {"Whole training (S1)": "Whole training partition (main analysis)",
             "Inside each fold": "Within each training fold"}
    rows = []
    for key, name in names.items():
        c, t = cuts.loc[key], tiers[tiers["Item selection"] == key].set_index("Metric")
        r = t.loc["Tiers 1+2 recall"]
        rows.append(f"{name} & {c['Cut tier 1']:.2f} & {c['Cut tier 2']:.2f} & "
                    f"{c['Training recall at the S1 cut']:.3f} & "
                    f"{r['Estimate']:.3f} [{r['CI95 low']:.3f}, {r['CI95 high']:.3f}] & "
                    f"{int(r['Cases tier 3'])} & {100*t.loc['Tiers 1+2 share flagged', 'Estimate']:.1f}")
    shared = cuts.loc["Inside each fold", "Items shared with the final form, by fold"]
    return _section("Supplementary Table S7: Sensitivity of the short-form cut-points",
                    r"Cut-points derived with the 20 items chosen on the whole training partition or anew "
                    r"within each of the five folds. The model evaluated in the hold-out is the same.",
                    "p{3.6cm}cccccc", r"\textbf{Items chosen in} & \textbf{Tier 1} & \textbf{Tier 2} & "
                    r"\textbf{Training recall$^{a}$} & \textbf{Hold-out recall [95\% CI]} & "
                    r"\textbf{Missed} & \textbf{Referred (\%)}", rows,
                    r"\noindent\footnotesize $^{a}$ Recall in training, out of fold, at the main tier 2 "
                    rf"cut-point. Items shared with the final short form in each fold: {', '.join(shared.split())}."
                    r" \normalsize")


def differences_table():
    d = pd.read_csv("results/S2_comparison_differences.csv")
    rows, last = [], None
    for _, r in d.iterrows():
        name = r["Short form minus"]
        rows.append(f"{name if name != last else ''} & {r['Role'] if name != last else ''} & {r['Metric']} & "
                    f"{_n(r['Difference'], 4)} & [{_n(r['CI95 low'], 4)}, {_n(r['CI95 high'], 4)}]")
        last = name
    return _section("Supplementary Table S8: Differences between the short form and existing scales",
                    r"Short form minus alternative in the hold-out, with paired bootstrap 95\% confidence "
                    r"intervals (2,000 resamples). Intervals are not adjusted for multiple comparisons.",
                    "lllcc", r"\textbf{Alternative} & \textbf{Contrast} & \textbf{Metric} & "
                    r"\textbf{Difference} & \textbf{95\% CI}", rows)


def unknown_answer_table():
    answers = pd.read_csv("results/S5_family_death_answers.csv").set_index("Answer")
    coding = pd.read_csv("results/S5_family_death_coding.csv")
    selection = pd.read_csv("results/S5_selection_with_indicators.csv")
    names = {"As published": "One code: no 0, yes 1, don't know 2 (main analysis)",
             "Separate indicators": "One indicator each for yes and don't know",
             "Without the question": "Question left out (19 items)"}
    coef = lambda v: "---" if pd.isna(v) else _n(v, 3)
    rows = []
    for _, r in coding.iterrows():
        betas = " & ".join(coef(r[f"Coefficient, {k}"]) for k in ("single code", "yes", "don't know"))
        diff = "---" if r["Coding"] == "As published" else (
            f"{_n(r['Minus published'], 4)} [{_n(r['CI95 low'], 4)}, {_n(r['CI95 high'], 4)}]")
        rows.append(f"{names[r['Coding']]} & {r['AUC']:.4f} & {diff} & {betas}")
    share = "; ".join(f"{a.lower()}, {r['High risk']:.0f} of {r['n']:,.0f} ({100*r['Share']:.1f}\\%)"
                      for a, r in answers.iterrows())
    kept = int(selection.notna().all(axis=1).sum())
    return _section("Supplementary Table S9: Coding of the question on death by suicide in the family",
                    r"The short form fitted under three codings of this question. Ten-fold cross-validation repeated "
                    r"10 times within the training partition; the hold-out was not used. The 20 items were chosen on "
                    r"the whole training partition, so the AUC values are optimistic and only their differences are "
                    r"of interest. Confidence intervals are corrected for overlapping folds.",
                    "p{4.4cm}ccccc", r"\textbf{Coding} & \textbf{AUC} & \textbf{Difference [95\% CI]} & "
                    r"\textbf{$\beta$, one code} & \textbf{$\beta$, yes} & \textbf{$\beta$, don't know}", rows,
                    rf"\noindent\footnotesize Adolescents at high risk by answer, whole sample: {share}. When the three "
                    rf"questions on family history entered the 108-variable model as separate indicators, {kept} of the "
                    r"20 items were selected again. \normalsize")


def build():
    orr = pd.read_csv("results/selected_features_with_odds_ratios.csv")
    orr["Variable"] = orr["Variable"].replace(RELABEL)
    stab = pd.read_csv("results/P1E4_selection_stability.csv").set_index("Variable")

    L = []
    A = L.append
    A(r"\documentclass[11pt,a4paper]{article}")
    A(r"\usepackage[margin=2.2cm]{geometry}")
    A(r"\usepackage{booktabs}\usepackage{longtable}\usepackage{array}\usepackage{amsmath}\usepackage{amsbsy}\usepackage{graphicx}")
    A(r"\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}")
    A(r"\renewcommand{\arraystretch}{1.12}")
    A(r"\title{Supplementary Material\\[4pt]\large Detecting high suicidal risk in adolescents"
      r" without asking about suicide: initial development and internal validation of a brief indirect screener}")
    A(r"\author{}\date{}")   # masked review
    A(r"\begin{document}\maketitle")

    # ---------------------------------------------------------------- Tabla S1
    A(r"\section*{Supplementary Table S1: Variable exclusion protocol}")
    A(r"Every variable removed from the predictor matrix, with the rationale for its removal. "
      r"Block A enforces the strictly indirect design; Block B removes derived scores that would "
      r"reintroduce collinearity with their constituent items; Block C removes administrative "
      r"fields. The analytical matrix retained after this protocol contains \textbf{108 atomic "
      r"features} (99 psychometric items and 9 contextual indicators).")
    A(r"\begin{longtable}{@{}p{3.1cm}p{7.4cm}p{5.6cm}@{}}")
    A(r"\toprule \textbf{Variable} & \textbf{Content} & \textbf{Rationale for exclusion} \\ \midrule")
    A(r"\endfirsthead \toprule \textbf{Variable} & \textbf{Content} & \textbf{Rationale} \\ \midrule \endhead")
    A(r"\multicolumn{3}{@{}l}{\textbf{Block A. Direct markers of suicidal ideation}} \\[2pt]")
    for i, txt in enumerate(SIQ_ITEMS, 1):
        A(f"\\texttt{{siq\\_{i}\\_0}} & ``{esc(txt)}'' & Direct suicidality item; constitutes the outcome \\\\")
    A(r"\texttt{siq\_total\_0} & SIQ-JR total score & Defines the outcome ($\ge 31$); never a predictor \\")
    A(r"\texttt{(not collected)} & PHQ-9 Item 9 (thoughts of being better off dead or of self-harm) & "
      r"Never administered: the battery applied the eight-item PHQ-8, which omits this item by "
      r"design. No direct suicidality response exists in the source data \\[3pt]")
    A(r"\multicolumn{3}{@{}l}{\textbf{Block B. Aggregate and subscale scores}} \\[2pt]")
    for v, c, r_ in AGGREGATES:
        A(f"\\texttt{{{v}}} & {c} & {r_}; retained at item level instead \\\\")
    A(r"\\[3pt]\multicolumn{3}{@{}l}{\textbf{Block C. Administrative and design variables}} \\[2pt]")
    for v, c, r_ in ADMIN:
        A(f"\\texttt{{{v}}} & {c} & {r_} \\\\")
    A(r"\bottomrule \end{longtable}")
    A(r"\noindent\footnotesize \textbf{Notes.} The administered CBT-SQ omits items 13 and 15 of the "
      r"original 16-item instrument; the remaining 14 items were renumbered to preserve "
      r"correspondence with the source instrument, so administered items 13 and 14 are reported "
      r"here as original items 14 and 16. The depression module applied was the PHQ-8; the "
      r"\texttt{phq9} column prefix in the source data reflects local naming convention rather "
      r"than administration of the ninth item. \normalsize")

    # ---------------------------------------------------------------- Tabla S2
    A(r"\newpage\section*{Supplementary Table S2: Complete inventory of active predictors}")
    A(r"All 35 predictors retained by the $L_1$ penalty, ranked by absolute standardized "
      r"coefficient. Odds ratios and 95\% confidence intervals derive from a 1{,}000-iteration "
      r"non-parametric bootstrap over the selected feature space. \textbf{Selection frequency} is "
      r"the proportion of 1{,}000 independent bootstrap refits of the complete pipeline in which "
      r"the feature received a non-zero coefficient; sign consistency was 100\% for every feature "
      r"with a frequency above 0.50. Features below the 0.50 threshold are reported for "
      r"completeness but should not be interpreted as reproducible findings.")
    A(r"\footnotesize\setlength{\tabcolsep}{3pt}\begin{longtable}{@{}p{4.2cm}p{3.9cm}rlcrl@{}}")
    hdr = (r"\toprule \textbf{Variable} & \textbf{Item content} & $\boldsymbol{\beta}$ & "
           r"\textbf{OR [95\% CI]} & $\boldsymbol{p<.05}$ & \textbf{Sel.\ freq.} & \textbf{Source} \\ \midrule")
    A(hdr + r" \endfirsthead " + hdr + r" \endhead")
    miss = []
    for _, r_ in orr.iterrows():
        v = r_["Variable"]
        raw = RAW.get(v)
        f = stab.loc[raw, "Selection frequency"] if raw in stab.index else None
        if f is None:
            miss.append(v)
        content = EN.get(v)
        if content is None:
            miss.append(v + " (sin traduccion)")
            content = str(r_["Description"])[:70]
        star = "" if (f is not None and f >= 0.50) else r"$^{\dagger}$"
        A(f"{{\\scriptsize\\texttt{{{esc(v)}}}}}{star} & {esc(content)} & {r_['Coefficient']:.3f} & "
          f"{r_['Odds_Ratio']:.2f} [{r_['OR_CI_95_low']:.2f}--{r_['OR_CI_95_high']:.2f}] & "
          f"{'Yes' if r_['Significativo_95']=='Sí' else 'No'} & "
          f"{f:.3f} & {INSTRUMENT[v.split('_')[0]]} \\\\")
    A(r"\bottomrule \end{longtable}")
    A(r"\noindent\footnotesize $^{\dagger}$ Selected in fewer than 50\% of bootstrap resamples. "
      r"\normalsize")

    # ------------------------------------------------- Tables and figures S3-S6
    A(r"\newpage\section*{Supplementary Table S3: Cross-validation on the training partition}")
    A(r"Five-fold stratified cross-validation, reported for completeness alongside the three "
      r"validation procedures in the main text. Values are mean $\pm$ SD across folds.")
    A(r"\begin{center}\small\begin{tabular}{@{}lccc@{}}\toprule")
    A(r"\textbf{Model} & \textbf{Recall} & \textbf{$F_2$-Score} & \textbf{PR AUC} \\ \midrule")
    for _, r_ in pd.read_csv("results/M1_cross_validation.csv").iterrows():
        name = r_["Model"]
        if name == "Logistic Regression":
            name = r"\textbf{Logistic Regression ($L_1$)}"
        A(f"{name} & " + " & ".join(f"${r_[f'{m} Mean']:.3f} \\pm {r_[f'{m} Std']:.3f}$"
                                    for m in ("Recall", "F2", "PR AUC")) + r" \\")
    A(r"\bottomrule\end{tabular}\end{center}")

    A(r"\newpage\section*{Supplementary Figure S1: Robustness to label noise}")
    A(r"\begin{center}\includegraphics[width=\linewidth]{resources/label_noise_robustness.pdf}\end{center}")
    A(r"Positive training labels were flipped to negative at increasing rates under two mechanisms, "
      r"with 100 replicates per level; evaluation was always against the uncorrupted hold-out. The "
      r"shaded band marks the 39\% inconsistency rate reported for retrospective self-report. "
      r"Discrimination (left) is invariant; the operating point (right) degrades by less than four percent.")

    A(r"\section*{Supplementary Figure S2: Reliability diagrams}")
    A(r"\begin{center}\includegraphics[width=\linewidth]{resources/calibration_comparison_all_models.pdf}\end{center}")
    A(r"Uncalibrated (top row) versus isotonic-calibrated (bottom row) risk distributions across the "
      r"three primary supervised classifiers. The dashed diagonal denotes perfect calibration. "
      r"Numerical calibration metrics are reported in the main text.")


    A(size_table())
    A(calibration_table())
    A(full_model_tiers())
    A(nested_cut_table())
    A(differences_table())
    A(unknown_answer_table())

    A(r"\section*{Supplementary Figure S3: Leave-one-school-out validation}")
    A(r"\begin{center}\includegraphics[width=0.85\linewidth]{resources/loso_validation_by_school.pdf}\end{center}")
    A(r"Cross-validation across 21 educational institutions. Each point is the AUC obtained on a "
      r"school entirely excluded from training; point size is proportional to the number of "
      r"participants in that school. The size-weighted mean (0.910) closely matches the "
      r"individual-level hold-out estimate (0.915).")

    A(r"\newpage\section*{Supplementary Figure S4: Clinical decision curve analysis}")
    A(r"\begin{center}\includegraphics[width=0.9\linewidth]{resources/decision_curve_analysis.pdf}\end{center}")
    A(r"Net benefit on the hold-out set. The calibrated item-level model dominates both default "
      r"strategies across the full range of clinically plausible thresholds. Screening on distal "
      r"risk factors alone provides essentially no net benefit relative to treating all.")

    A(r"\end{document}")

    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    return miss, len(orr)


if __name__ == "__main__":
    r = Run("SUPPL", "Generation of the supplementary tables",
            "src/make_supplementary.py", 42,
            ["results/selected_features_with_odds_ratios.csv",
             "results/P1E4_selection_stability.csv", "results/P1E7_calibration_advanced.csv",
             "results/P1E10_triage_thresholds.csv", "results/S1_short_form_calibration.csv",
             "results/S2_comparison_differences.csv", "results/S3_nested_cutpoints.csv",
             "results/S3_nested_triage_tiers.csv", "results/S4_size_cross_validation.csv",
             "results/M1_cross_validation.csv", "results/S5_family_death_answers.csv",
             "results/S5_family_death_coding.csv", "results/S5_selection_with_indicators.csv",
             "src/questionnaire.py"],
            "S1 documents the exclusion protocol; S2 the complete inventory of 35 predictors "
            "with bootstrap selection frequency added.")
    miss, n = build()
    print(f"Wrote {OUT} with {n} predictors in S2.")
    print("Variables without a join or rendering:", miss or "none ✓")
    r.finding("n_predictores_S2", n)
    r.finding("variables_sin_cruce", miss or "none")
    r.output(OUT, "Supplementary tables")
    r.close()
