"""
Writes the tables of the index in the manuscript from the audited results.

Usage (from the repository root):  python src/make_paper_tables.py [output directory]

By default it writes into the manuscript tree next to this repository; a clone on its
own has to name an output directory.
"""

import sys
from pathlib import Path

import pandas as pd

from make_supplementary import EN, INSTRUMENT, RAW, RELABEL, esc

DEFAULT_OUT = Path("../paper/psych-assessment/tables")
LABEL = {raw: label for label, raw in RAW.items()}
DIMENSION = {"PHQ8": "Depression", "GAD7": "Anxiety", "BHS": "Hopelessness",
             "CAPE15": "Psychotic-like experiences", "SPSIR": "Problem solving",
             "ERQ": "Emotion regulation", "BIO": "History"}
ALTERNATIVE = {"Short form (20 items)": "Index",
               "PHQ-8 + GAD-7, items": "PHQ-8 + GAD-7, item level",
               "PHQ-8 + GAD-7 + BHS, totals": "PHQ-8 + GAD-7 + BHS, totals",
               "PHQ-8 + GAD-7, totals": "PHQ-8 + GAD-7, totals",
               "BHS, total": "BHS, total", "Seven scales, totals": "All seven scales, totals"}


def num(v, d=3):
    s = f"{v:.{d}f}"
    return f"$-{s[1:]}$" if s.startswith("-") else s


def ci(row, d=3):
    return f"{num(row['Estimate'], d)} [{num(row['CI95 low'], d)}, {num(row['CI95 high'], d)}]"


def wrap(caption, label, spec, header, rows, note, landscape=False, size=""):
    lines = [r"\begin{landscape}"] if landscape else []
    lines += [r"\begin{table}[htbp]" + size, r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
              rf"\begin{{tabular}}{{@{{}}{spec}@{{}}}}", r"\toprule", header + r" \\", r"\midrule",
              *[r + r" \\" for r in rows], r"\bottomrule", r"\end{tabular}", "", r"\par\medskip",
              rf"{{{size or chr(92) + 'small'}\textit{{Note.}} {note}}}", "", r"\end{table}"]
    return "\n".join(lines + ([r"\end{landscape}"] if landscape else [])) + "\n"


def schools():
    """Results of the validation by school: performance, differences and subgroups."""
    index = lambda name, keys: pd.read_csv(f"results/S7_{name}.csv").set_index(keys)
    return (index("performance", ["Alternative", "Metric"]), index("differences", ["Form minus", "Metric"]),
            index("subgroups", ["Group", "Metric"]))


def items_table():
    items = pd.read_csv("results/S6_final_form_items.csv")
    odds = pd.read_csv("results/selected_features_with_odds_ratios.csv")
    odds["Variable"] = odds["Variable"].replace(RELABEL)
    odds = odds.set_index("Variable")
    freq = pd.read_csv("results/P1E4_selection_stability.csv").set_index("Variable")
    rows = []
    for _, r in items.iterrows():
        label = LABEL[r["Column"]]
        prefix, o = label.split("_")[0], odds.loc[label]
        source = "---" if prefix == "BIO" else f"{INSTRUMENT[prefix]}, {label.rsplit('_', 1)[1]}"
        rows.append(f"{r['Rank']} & {DIMENSION[prefix]} & {source} & {esc(EN[label])} & "
                    f"{num(o['Coefficient'])} & {o['Odds_Ratio']:.2f} "
                    f"[{o['OR_CI_95_low']:.2f}, {o['OR_CI_95_high']:.2f}] & "
                    f"{freq.loc[r['Column'], 'Selection frequency']:.3f}")
    note = (r"Items are ordered by the absolute value of $\beta$, the standardised coefficient in the "
            r"$L_1$-penalised model fitted to all 108 candidate variables in the training partition. "
            r"The question on death by suicide in the family, 14th in that order, was left out. "
            r"Negative coefficients belong to items worded in the adaptive direction. OR = odds ratio "
            r"with bootstrap 95\% confidence interval from an unpenalised regression restricted to the "
            r"35 variables that model retained. Sel.\ freq.\ = proportion of 1,000 bootstrap refits in "
            r"which the variable had a non-zero coefficient. The weights used to score the index are in "
            r"Supplementary Table~S8. Item content is paraphrased in English; items were administered in Spanish.")
    return wrap("The 20 items of the index, in order of importance", "tab:short_form_items",
                "rllp{9.8cm}ccc", r"& \textbf{Dimension} & \textbf{Source, item} & \textbf{Content} & "
                r"\textbf{$\beta$} & \textbf{OR [95\% CI]} & \textbf{Sel.\ freq.}", rows, note, True, r"\scriptsize")


def holdout_levels(scoring="Exact model"):
    """(row with cut-points and counts, statistics by metric) of the hold-out."""
    t = pd.read_csv("results/S6_final_form_triage_tiers.csv")
    t = t[t["Scoring"] == scoring]
    r = t.iloc[0]
    return r, [(int(r[f"n tier {i}"]), int(r[f"Cases tier {i}"])) for i in (1, 2, 3)], t.set_index("Metric")


def school_levels(name="Form (20 items)", n=1539, cases=293):
    """[(n, cases)] of the three levels, recovered from the published proportions."""
    e = schools()[0].loc[name, "Estimate"]
    high, referred = round(e["High level: share"] * n), round(e["Share referred"] * n)
    found, high_cases = round(e["Sensitivity"] * cases), round(e["High level: precision"] * high)
    out = [(high, high_cases), (referred - high, found - high_cases), (n - referred, cases - found)]
    if abs(out[1][1] / out[1][0] - e["Intermediate level: precision"]) > 1e-9:
        raise ValueError("The counts do not reproduce the published precision.")
    return out


def level_rows(counts, rules):
    total = sum(n for n, _ in counts)
    return [f"\\quad {name} & {rule} & {n:,} & {100*n/total:.1f} & {c} & {100*c/n:.1f}"
            for name, rule, (n, c) in zip(("High", "Intermediate", "Low"), rules, counts)]


def levels_table():
    r, counts, m = holdout_levels()
    c1, c2 = r["Cut tier 1"], r["Cut tier 2"]
    span = lambda s: rf"\textit{{{s}}} & & & & &"
    fold = "Set in each fold"
    rows = [span("Hold-out"), *level_rows(counts, (rf"$\ge {c1:.2f}$", f"{c2:.2f}--{c1:.2f}", f"$< {c2:.2f}$")),
            span("Schools left out"), *level_rows(school_levels(), (fold, fold, fold))]
    sens, s = m.loc["Tiers 1+2 recall"], schools()[0].loc[("Form (20 items)", "Sensitivity")]
    note = (r"Hold-out: $N=462$, 88 with elevated ideation. Schools left out: $N=1{,}539$, 293 with elevated "
            r"ideation; each school was assessed with an index developed without it. The high and intermediate "
            rf"levels together identified {100*sens['Estimate']:.1f}\% of cases in the hold-out (95\% CI "
            rf"[{100*sens['CI95 low']:.1f}, {100*sens['CI95 high']:.1f}]) and {100*s['Estimate']:.1f}\% in the "
            rf"schools left out (95\% CI [{100*s['CI95 low']:.1f}, {100*s['CI95 high']:.1f}]). "
            r"Cases = adolescents with elevated suicidal ideation.")
    return wrap("Preliminary alert levels of the index", "tab:tiers", "llcccc",
                r"\textbf{Level} & \textbf{Calibrated probability} & \textbf{$n$} & \textbf{\% of sample} & "
                r"\textbf{Cases} & \textbf{\% cases in level}", rows, note)


METRICS = {"AUC": "AUC", "PR AUC": "PR AUC", "Sensitivity": "Sensitivity", "Specificity": "Specificity",
           "PPV": "Positive predictive value", "NPV": "Negative predictive value", "Share referred": "Proportion referred",
           "High level: precision": "Proportion of cases, high level", "Calibration intercept": "Calibration intercept",
           "Calibration slope": "Calibration slope", "Observed/expected": "Observed/expected", "Brier": "Brier score"}


def group_rows(groups, whole=True):
    perf, _, sub = schools()
    rows = []
    for key, name in METRICS.items():
        cells = [ci(perf.loc[("Form (20 items)", key)])] if whole else []
        rows.append(" & ".join([name, *cells, *[ci(sub.loc[(g, key)]) for g in groups]]))
    return rows


def performance_table():
    note = (r"Each school was assessed with an index developed again without it. Brackets: 95\% confidence "
            r"interval from 2,000 resamples of schools. Female: 805 adolescents, 204 with elevated ideation. "
            r"Male: 734 and 89. The comparison by sex was exploratory. AUC = area under the receiver operating "
            r"characteristic curve; PR AUC = area under the precision-recall curve.")
    return wrap("Performance of the index in schools left out of its development, overall and by sex",
                "tab:performance", "lcccc", r"\textbf{Metric} & \textbf{Whole sample} & \textbf{Female} & "
                r"\textbf{Male} & \textbf{Female minus male}",
                group_rows(["Female", "Male", "Female minus Male"]), note, True)


def comparison_table():
    perf, diff, _ = schools()
    questions = pd.read_csv("results/S6_comparison_performance.csv").groupby("Alternative")["Questions"].first()
    spec = "Specificity at sensitivity 0.90"
    rows = []
    for name, shown in ALTERNATIVE.items():
        form = name == "Short form (20 items)"
        e = perf.loc["Form (20 items)" if form else name]
        delta = lambda k: "---" if form else ci(diff.loc[(name, k)].rename({"Difference": "Estimate"}))
        rows.append(f"{shown} & {questions[name]} & {ci(e.loc['AUC'])} & {delta('AUC')} & "
                    f"{num(e.loc[spec, 'Estimate'])} & {delta(spec)} & "
                    f"{round((1 - e.loc['Sensitivity', 'Estimate']) * 293)} & {100*e.loc['Share referred', 'Estimate']:.1f}")
    note = (r"$N=1{,}539$, 293 with elevated ideation. $\Delta$ = index minus alternative, with paired 95\% "
            r"confidence interval from 2,000 resamples of schools. Every alternative was developed again without the "
            r"school assessed. The first two alternatives are the primary contrasts. Spec.\ at 0.90 = specificity "
            r"at the cut-point that identifies 90\% of cases. Missed cases and percentage referred correspond to the cut-point "
            r"set in the other schools. An interval that includes 0 does not establish equivalence.")
    return wrap("The index compared with existing scales in schools left out of the development", "tab:comparison",
                "p{3.3cm}ccccccc", r"\textbf{Alternative} & \textbf{Items} & \textbf{AUC [95\% CI]} & "
                r"\textbf{$\Delta$AUC [95\% CI]} & \textbf{Spec.\ at 0.90} & \textbf{$\Delta$Spec.\ [95\% CI]} & "
                r"\textbf{Missed} & \textbf{Ref.\ (\%)}", rows, note, True)


def benchmark_table():
    t = pd.read_csv("results/M1_model_comparison.csv")
    names = {"SVM": "SVM (Sigmoid)", "Logistic Regression": "Logistic Regression ($L_1$)"}
    rows = []
    for _, r in t.iterrows():
        cells = [names.get(r["Model"], r["Model"]), f"{r['Precision']:.3f}"]
        cells += [f"{r[m]:.3f} [{r[f'{m} CI95 low']:.3f}, {r[f'{m} CI95 high']:.3f}]"
                  for m in ("Recall", "F2", "AUC", "PR AUC")]
        cells += [str(r["TP"]), str(r["FP"])]
        if r["Model"] == "Logistic Regression":
            cells = [rf"\textbf{{{c}}}" for c in cells]
        rows.append(" & ".join(cells))
    note = (r"$N=462$. Brackets contain non-parametric 95\% bootstrap confidence intervals (10,000 "
            r"iterations). The selected model is shown in bold. AUC = area under the receiver operating "
            r"characteristic curve; PR AUC = area under the precision-recall curve; TP = true positives; "
            r"FP = false positives, both at the default classification threshold.")
    return wrap("Supervised classification performance on the hold-out set", "tab:supervised_benchmark",
                "lccccccc", r"\textbf{Model} & \textbf{Precision} & \textbf{Recall [95\% CI]} & "
                r"\textbf{$F_2$ [95\% CI]} & \textbf{AUC [95\% CI]} & \textbf{PR AUC [95\% CI]} & "
                r"\textbf{TP} & \textbf{FP}", rows, note, True)


TABLES = {"benchmark.tex": benchmark_table, "short-form-items.tex": items_table, "triage-tiers.tex": levels_table,
          "performance.tex": performance_table, "comparison.tex": comparison_table}


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    if not out.is_dir():
        raise SystemExit(f"{out} does not exist; name an output directory.")
    for name, build in TABLES.items():
        (out / name).write_text(build(), encoding="utf-8")
        print("Wrote", out / name)


if __name__ == "__main__":
    main()
