"""
Writes the short-form tables of the manuscript from the audited results.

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
ALTERNATIVE = {"Short form (20 items)": "Short form",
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


def items_table():
    items = pd.read_csv("results/S1_short_form_items.csv")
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
                    f"{num(r['Coefficient'])} & {o['Odds_Ratio']:.2f} "
                    f"[{o['OR_CI_95_low']:.2f}, {o['OR_CI_95_high']:.2f}] & "
                    f"{freq.loc[r['Column'], 'Selection frequency']:.3f}")
    note = (r"Items are ordered by the absolute value of $\beta$, the standardised coefficient in the "
            r"$L_1$-penalised model fitted to all 108 candidate variables in the training partition. "
            r"Negative coefficients belong to items worded in the adaptive direction. OR = odds ratio "
            r"with bootstrap 95\% confidence interval from an unpenalised regression restricted to the "
            r"35 variables that model retained. Sel.\ freq.\ = proportion of 1,000 bootstrap refits in "
            r"which the variable had a non-zero coefficient. Item content is paraphrased in English; "
            r"items were administered in Spanish.")
    return wrap("The 20 items of the short form, in order of importance", "tab:short_form_items",
                "rllp{9.8cm}ccc", r"& \textbf{Dimension} & \textbf{Source, item} & \textbf{Content} & "
                r"\textbf{$\beta$} & \textbf{OR [95\% CI]} & \textbf{Sel.\ freq.}", rows, note, True, r"\scriptsize")


def tiers_table(cut1, cut2, counts, n, cases, caption, label, note):
    (n1, c1), (n2, c2), (n3, c3) = counts
    rows = [f"1: High alert & $\\ge {cut1:.2f}$ & {n1} & {c1} & {c1/n1:.3f} & {c1/cases:.3f} & {n1/c1:.2f}",
            f"2: Elevated & {cut2:.2f}--{cut1:.2f} & {n2} & {c2} & {c2/n2:.3f} & "
            f"{(c1+c2)/cases:.3f} & {(n1+n2)/(c1+c2):.2f}",
            f"3: Standard & $< {cut2:.2f}$ & {n3} & {c3} & {c3/n3:.3f} & --- & ---"]
    assert (n1 + n2 + n3, c1 + c2 + c3) == (n, cases)
    return wrap(caption, label, "llccccc",
                r"\textbf{Tier} & \textbf{$p_{\text{cal}}$} & \textbf{$n$} & \textbf{Cases} & "
                r"\textbf{Prec.} & \textbf{Cum.\ rec.} & \textbf{NNS}", rows, note)


def short_form_tiers():
    t = pd.read_csv("results/S1_short_form_triage_tiers.csv")
    r, m = t.iloc[0], t.set_index("Metric")
    note = (r"$N=462$, of whom 88 were at high risk. Boundaries were derived from out-of-fold "
            r"predictions in the training partition and applied unchanged to the hold-out. Cumulative "
            r"recall and NNS accumulate across Tiers 1 and 2, that is, across the adolescents the "
            r"protocol refers. 95\% confidence intervals: Tier 1 precision "
            f"[{m.loc['Tier 1 precision', 'CI95 low']:.3f}, {m.loc['Tier 1 precision', 'CI95 high']:.3f}]; "
            r"recall of Tiers 1 and 2 "
            f"[{m.loc['Tiers 1+2 recall', 'CI95 low']:.3f}, {m.loc['Tiers 1+2 recall', 'CI95 high']:.3f}]. "
            r"$p_{\text{cal}}$ = calibrated probability; Prec.\ = precision; Cum.\ rec.\ = cumulative "
            r"recall; NNS = number needed to screen.")
    counts = [(int(r[f"n tier {i}"]), int(r[f"Cases tier {i}"])) for i in (1, 2, 3)]
    return tiers_table(r["Cut tier 1"], r["Cut tier 2"], counts, 462, 88,
                       "Preliminary three-tier protocol for the short form", "tab:tiers", note)


def comparison_rows(names, perf, diff):
    rows = []
    for name in names:
        p = perf[perf["Alternative"] == name].set_index("Metric")
        delta = "---"
        if name != "Short form (20 items)":
            d = diff[(diff["Short form minus"] == name) & (diff["Metric"] == "AUC")].iloc[0]
            delta = f"{num(d['Difference'])} [{num(d['CI95 low'], 4)}, {num(d['CI95 high'], 4)}]"
        missed = round((1 - p.loc["Sensitivity", "Estimate"]) * 88)
        rows.append(f"{ALTERNATIVE[name]} & {p['Questions'].iloc[0]} & {ci(p.loc['AUC'])} & {delta} & "
                    f"{ci(p.loc['Sensitivity'])} & {num(p.loc['Specificity', 'Estimate'])} & {missed} & "
                    f"{100 * p.loc['Share flagged', 'Estimate']:.1f}")
    return rows


def comparison_table():
    perf = pd.read_csv("results/S2_comparison_performance.csv")
    diff = pd.read_csv("results/S2_comparison_differences.csv")
    note = (r"$N=462$, 88 at high risk. $\Delta$AUC = short form minus alternative, with paired bootstrap "
            r"95\% confidence interval (2,000 resamples; limits to four decimals). The first two "
            r"alternatives are the primary contrasts. Sensitivity (Sens.), specificity (Spec.), missed cases and percentage referred (Ref.) "
            r"correspond to the cut-point at which each alternative reached a sensitivity of 0.90 in the "
            r"training partition. An interval that includes 0 does not establish equivalence.")
    return wrap("Short form compared with existing scales in the hold-out set", "tab:comparison",
                "p{3.3cm}ccccccc", r"\textbf{Alternative} & \textbf{Items} & \textbf{AUC [95\% CI]} & "
                r"\textbf{$\Delta$AUC [95\% CI]} & \textbf{Sens.\ [95\% CI]} & "
                r"\textbf{Spec.} & \textbf{Missed} & \textbf{Ref.\ (\%)}",
                comparison_rows(ALTERNATIVE, perf, diff), note, True)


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


TABLES = {"benchmark.tex": benchmark_table, "short-form-items.tex": items_table, "triage-tiers.tex": short_form_tiers,
          "comparison.tex": comparison_table}


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    if not out.is_dir():
        raise SystemExit(f"{out} does not exist; name an output directory.")
    for name, build in TABLES.items():
        (out / name).write_text(build(), encoding="utf-8")
        print("Wrote", out / name)


if __name__ == "__main__":
    main()
