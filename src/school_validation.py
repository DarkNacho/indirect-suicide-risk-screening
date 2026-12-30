"""
Nested validation by school of the 20-item form, and the analyses built on it (decisions D12 and D14 to D16).

Each of the 21 schools is left out once. With the other 20 the whole development is
repeated: C, ranking, items, weights, calibration, cut-points and points table (D13). The
existing scales go through the same steps. It evaluates the procedure; the form of D11
does not depend on it. Schools are resampled for the confidence intervals.

Individual predictions are never written to disk.

Usage (from the repository root):  python src/school_validation.py
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, brier_score_loss, fbeta_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

import _cohort as C
import final_form as F
import short_form as S
import short_form_comparison as M
from _audit import Run

C_GRID = np.logspace(-2, 0, 13)
INNER_FOLDS = 5
FIXED_SENSITIVITY = (.85, .90, .95)
FIXED_REFERRAL = (.20, .30, .40)
OVERLAP_REFERRAL = .30
NET_BENEFIT_GRID = np.round(np.arange(.05, .501, .01), 2)
NET_BENEFIT_TESTED = (.10, .15, .20, .30)
CLIP = .001
MIN_CASES = 50
SMALL = 15
DIMENSIONS = {"Depression": "phq", "Anxiety": "gad", "Psychotic-like experiences": "cape",
              "Hopelessness": "beck", "Problem solving": "rps", "Emotion regulation": "erq"}
FORM, FORM_15, POINTS = "Form (20 items)", "Form (15 items)", "Form (20 items), points"
PRIMARY = [n for n, (_, _, role) in M.ALTERNATIVES.items() if role == "primary"]
JOBS = 3

SCRIPT = "src/school_validation.py"
INPUTS = ["datos.csv", "src/_cohort.py", "src/short_form.py", "src/short_form_comparison.py",
          "src/final_form.py"]
OUT = "results/S7_{}.csv"


# ------------------------------------------------------------ one school out
def choose_c(X, y, groups, min_kept=0):
    """C with the highest mean F2 in inner folds by school; the smallest one if tied."""
    folds = list(StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
                 .split(X, y, groups))
    best, best_f2 = None, -1
    for c in C_GRID:
        if min_kept and len(F.ranked_items(X, y, c)) < min_kept:
            continue
        f2 = []
        for fit, held in folds:
            scaler = StandardScaler().fit(X.iloc[fit])
            model = F.classifier(c).fit(scaler.transform(X.iloc[fit]), y[fit])
            f2.append(fbeta_score(y[held], model.predict(scaler.transform(X.iloc[held])), beta=2))
        if np.mean(f2) > best_f2 + 1e-12:
            best, best_f2 = float(c), float(np.mean(f2))
    if best is None:
        raise ValueError("No value of C keeps enough variables.")
    return best


def raw_probability(X_fit, y_fit, X_new, items, c):
    scaler = StandardScaler().fit(X_fit[items])
    model = F.classifier(c).fit(scaler.transform(X_fit[items]), y_fit)
    return model.predict_proba(scaler.transform(X_new[items]))[:, 1]


def one_school(X, y, groups, school):
    """({alternative: raw, calibrated, high, flagged}, description of the fold)"""
    inside, held = groups != school, groups == school
    A, y_fit, B = X[inside], y[inside], X[held]
    out = {}

    def add(name, X_fit, X_new, items, classifier, tiers=False):
        p = S.fit_and_predict(X_fit, y_fit, X_new, items, classifier=classifier)
        out[name] = {"raw": p["raw"], "calibrated": p["calibrated"]}
        if tiers:
            t1, t2 = S.derive_cutpoints(y_fit, p["oof_train"])
            out[name]["high"] = p["calibrated"] >= t1
        else:   # existing scales only have the referral cut (D5, D14)
            t2 = S.sensitivity_cut(y_fit, p["oof_train"])
        out[name]["flagged"] = p["calibrated"] >= t2

    c = choose_c(A, y_fit, groups[inside], min_kept=S.N_ITEMS)
    items = F.final_items(A, y_fit, c=c)
    add(FORM, A, B, items, lambda: F.classifier(c), tiers=True)
    add(FORM_15, A, B, items[:SMALL], lambda: F.classifier(c), tiers=True)

    ranges = F.answer_ranges(A)
    table, _ = F.scoring_table(A, y_fit, items, ranges, c)
    points = F.total_points(B, table)
    curve = F.points_to_probability(y_fit, F.total_points(A, table))
    high, middle = F.point_cuts(y_fit, F.out_of_fold_probability(A, y_fit, items, ranges, c),
                                curve)
    p = curve.predict_proba(points.reshape(-1, 1))[:, 1]
    out[POINTS] = {"raw": p, "calibrated": p, "high": points >= high, "flagged": points >= middle}

    for name, (scales, use_totals, _) in M.ALTERNATIVES.items():
        if use_totals:
            add(name, M.scale_totals(A, scales), M.scale_totals(B, scales), scales,
                M.totals_classifier)
        else:
            wanted = {col for s in scales for col in M.scale_columns(A, s)}
            cols = [col for col in A.columns if col in wanted]
            c_scale = choose_c(A[cols], y_fit, groups[inside])
            add(name, A, B, cols, lambda: F.classifier(c_scale))

    for name, prefix in DIMENSIONS.items():
        kept = [i for i in items if not i.startswith(prefix)]
        out[f"Without {name}"] = {"raw": raw_probability(A, y_fit, B, kept, c)}
    return out, {"C": c, "items": items, "Cut points high": high, "Cut points middle": middle}


def validate(X, y, groups, jobs=JOBS):
    """Out-of-school predictions of every alternative, in the order of X."""
    schools = sorted(set(groups))
    parts = Parallel(n_jobs=jobs)(delayed(one_school)(X, y, groups, s) for s in schools)
    pooled = {}
    for name in parts[0][0]:
        pooled[name] = {}
        for key in parts[0][0][name]:
            values = np.empty(len(y), dtype=parts[0][0][name][key].dtype)
            for school, (out, _) in zip(schools, parts):
                values[groups == school] = out[name][key]
            pooled[name][key] = values
    return pooled, [info for _, info in parts]


# --------------------------------------------------------------- statistics
def ratio(a, b):
    return float(a) / float(b) if b else np.nan


def discrimination(y, d):
    return {"AUC": roc_auc_score(y, d["raw"]), "PR AUC": average_precision_score(y, d["raw"])}


def calibration(y, d):
    p = np.clip(d["calibrated"], CLIP, 1 - CLIP)
    fit = sm.Logit(y, sm.add_constant(np.log(p / (1 - p)))).fit(disp=0)
    if not fit.mle_retvals["converged"]:
        raise RuntimeError("The logistic recalibration fit did not converge.")
    return {"Calibration intercept": fit.params[0], "Calibration slope": fit.params[1],
            "Observed/expected": y.mean() / p.mean(), "Brier": brier_score_loss(y, p)}


def calibration_index(y, d):
    """ICI, or a row with status "error" where the smoothed curve is undefined (D15)."""
    try:
        curve = S.smoothed_calibration(y, d["calibrated"])
    except ValueError as error:
        return {"Estimate": np.nan, "status": "error", "Reason": str(error)}
    return {"Estimate": np.mean(np.abs(d["calibrated"] - curve)), "status": "ok"}


def protocol(y, d):
    case, flag = y == 1, d["flagged"]
    out = {"Sensitivity": ratio(flag[case].sum(), case.sum()),
            "Specificity": ratio((~flag[~case]).sum(), (~case).sum()),
            "PPV": ratio(y[flag].sum(), flag.sum()),
            "NPV": ratio((y[~flag] == 0).sum(), (~flag).sum()),
            "Share referred": flag.mean()}
    if "high" in d:
        high, middle = d["high"], flag & ~d["high"]
        out.update({"High level: precision": ratio(y[high].sum(), high.sum()),
                    "High level: share": high.mean(),
                    "Intermediate level: precision": ratio(y[middle].sum(), middle.sum())})
    return out


def specificity_at(y, p, sensitivity):
    """Specificity at the highest cut that reaches the sensitivity."""
    cases = np.sort(p[y == 1])[::-1]
    cut = cases[int(np.ceil(sensitivity * len(cases) - 1e-9)) - 1]
    return float((p[y == 0] < cut).mean())


def refer_share(p, share):
    """The `share` of people with the highest risk. Ties: fractional membership."""
    n = share * len(p)
    cut = np.sort(p)[::-1][int(np.ceil(n - 1e-9)) - 1]
    above, tied = p > cut, p == cut
    return above + tied * (n - above.sum()) / tied.sum()


def sensitivity_at(y, p, share):
    return float(refer_share(p, share)[y == 1].mean())


def net_benefit(y, p, threshold):
    flag = p >= threshold
    return float((flag & (y == 1)).mean()
                 - (flag & (y == 0)).mean() * threshold / (1 - threshold))


def equal_terms(y, d):
    out = {f"Specificity at sensitivity {s:.2f}": specificity_at(y, d["raw"], s)
           for s in FIXED_SENSITIVITY}
    out.update({f"Sensitivity referring {r:.0%}": sensitivity_at(y, d["raw"], r)
                for r in FIXED_REFERRAL})
    out.update({f"Net benefit at {t:.2f}": net_benefit(y, d["calibrated"], t)
                for t in NET_BENEFIT_TESTED})
    return out


def everything(y, d):
    return {**discrimination(y, d), **calibration(y, d), **protocol(y, d), **equal_terms(y, d)}


def removal(y, d):
    share = OVERLAP_REFERRAL
    return {"AUC": roc_auc_score(y, d["raw"]),
            f"Sensitivity referring {share:.0%}": sensitivity_at(y, d["raw"], share)}


# ---------------------------------------------------------------- bootstrap
def school_resamples(groups, n_boot=S.N_BOOT, seed=C.RANDOM_STATE):
    """Row indices of each resample: whole schools, drawn with replacement."""
    rng = np.random.default_rng(seed)
    rows = [np.flatnonzero(groups == s) for s in sorted(set(groups))]
    return [np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
            for _ in range(n_boot)]


def take(d, idx):
    return {k: v[idx] for k, v in d.items()}


def draw(y, predictions, statistic, resamples, jobs=JOBS):
    """{name: DataFrame}; row b uses the same schools for every alternative."""
    def chunk(part):
        return [{n: statistic(y[i], take(d, i)) for n, d in predictions.items()} for i in part]
    size = int(np.ceil(len(resamples) / jobs))
    parts = Parallel(n_jobs=jobs)(delayed(chunk)(resamples[i:i + size])
                                  for i in range(0, len(resamples), size))
    rows = [r for part in parts for r in part]
    return {n: pd.DataFrame([r[n] for r in rows]) for n in predictions}


def interval(values):
    if np.isnan(values).any():
        raise ValueError("A resample gave an undefined value.")
    low, high = np.percentile(values, [2.5, 97.5])
    return {"CI95 low": low, "CI95 high": high}


def summary(y, predictions, statistic, draws, label="Alternative"):
    return pd.DataFrame([{label: n, "Metric": k, "Estimate": v, **interval(draws[n][k])}
                         for n, d in predictions.items() for k, v in statistic(y, d).items()])


def differences(y, predictions, statistic, draws, reference, others, label):
    base, rows = statistic(y, predictions[reference]), []
    for n in others:
        point = statistic(y, predictions[n])
        for k in [k for k in base if k in point]:
            ci = interval(draws[reference][k] - draws[n][k])
            rows.append({label: n, "Metric": k, "Difference": base[k] - point[k], **ci,
                         "Excludes 0": bool(ci["CI95 low"] > 0 or ci["CI95 high"] < 0)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- tables
def overlap(y, predictions):
    """Cases (and referred non-cases) found by both, by one only, or by neither."""
    rows = []
    for other in PRIMARY:
        a, b = predictions[FORM], predictions[other]
        for rule, fa, fb in [("Own cut-points", a["flagged"] * 1., b["flagged"] * 1.),
                             (f"Both referring {OVERLAP_REFERRAL:.0%}",
                              top_share(a["raw"]), top_share(b["raw"]))]:
            for group, m in [("Cases", y == 1), ("Non-cases", y == 0)]:
                x, z = fa[m].astype(bool), fb[m].astype(bool)
                rows.append({"Compared with": other, "Rule": rule, "Group": group,
                             "Both": int((x & z).sum()), "Only the form": int((x & ~z).sum()),
                             "Only the other": int((~x & z).sum()),
                             "Neither": int((~x & ~z).sum())})
    return pd.DataFrame(rows)


def top_share(p, share=OVERLAP_REFERRAL):
    """Exactly the `share` with the highest risk; ties by position in the file."""
    out = np.zeros(len(p))
    out[np.argsort(-p, kind="stable")[:int(round(share * len(p)))]] = 1
    return out


def subgroups(X, y):
    groups = {"Male": X["sexo"] == 1, "Female": X["sexo"] == 2,
              "Up to 15 years": X["edad"] <= 15, "16 years or more": X["edad"] >= 16}
    return {n: m.to_numpy() for n, m in groups.items() if y[m.to_numpy()].sum() >= MIN_CASES}


def subgroup_table(X, y, form, resamples):
    stat = lambda yy, d: {**discrimination(yy, d), **calibration(yy, d), **protocol(yy, d)}
    masks, draws, rows = subgroups(X, y), {}, []
    for name, m in masks.items():
        draws[name] = pd.DataFrame([stat(y[i[m[i]]], take(form, i[m[i]])) for i in resamples])
        for k, v in stat(y[m], take(form, np.flatnonzero(m))).items():
            rows.append({"Group": name, "n": int(m.sum()), "Cases": int(y[m].sum()),
                         "Missed cases": int((~form["flagged"][m & (y == 1)]).sum()),
                         "Metric": k, "Estimate": v, **interval(draws[name][k])})
    out = pd.DataFrame(rows)
    for a, b in [("Female", "Male"), ("16 years or more", "Up to 15 years")]:
        if a in masks and b in masks:
            wide = out.pivot(index="Metric", columns="Group", values="Estimate")
            extra = [{"Group": f"{a} minus {b}", "Metric": k,
                      "Estimate": wide.loc[k, a] - wide.loc[k, b],
                      **interval(draws[a][k] - draws[b][k])} for k in draws[a]]
            out = pd.concat([out, pd.DataFrame(extra)], ignore_index=True)
    return out


def jaccard(lists):
    pairs = [(set(a), set(b)) for i, a in enumerate(lists) for b in lists[i + 1:]]
    return float(np.mean([len(a & b) / len(a | b) for a, b in pairs]))


def stability(folds, final):
    rows = []
    for size, reference in [(S.N_ITEMS, final), (SMALL, final[:SMALL])]:
        lists = [f["items"][:size] for f in folds]
        rows.append({"Items": size, "Mean Jaccard between folds": jaccard(lists),
                     "Mean items shared with the final form":
                         np.mean([len(set(i) & set(reference)) for i in lists]),
                     "Folds with six dimensions":
                         np.mean([all(any(i.startswith(p) for i in items)
                                      for p in DIMENSIONS.values()) for items in lists])})
    return pd.DataFrame(rows)


def main():
    C.verify()
    X, y, siq, clusters = C.load_cohort()
    y, groups = y.astype(int).to_numpy(), clusters.to_numpy()
    Xtr, _, ytr, *_ = C.split(X, pd.Series(y, X.index), siq, clusters)
    final = F.final_items(Xtr, ytr.to_numpy())
    run = Run("S7", "Nested validation by school of the 20-item form", SCRIPT, C.RANDOM_STATE,
              INPUTS, "Decision D12. Evaluates the procedure; the form does not depend on it. "
              "Analyses A5 to A8 are exploratory.")
    pooled, folds = validate(X, y, groups)
    resamples = school_resamples(groups)
    tables = {}

    main_names = [FORM, POINTS, FORM_15, *M.ALTERNATIVES]
    main_set = {n: pooled[n] for n in main_names}
    draws = draw(y, main_set, everything, resamples)
    tables["performance"] = summary(y, main_set, everything, draws)
    ici = pd.DataFrame([{"Alternative": n, "Metric": "ICI", **calibration_index(y, d)}
                        for n, d in main_set.items()])
    tables["performance"]["status"] = "ok"
    tables["performance"] = pd.concat([tables["performance"], ici], ignore_index=True)
    tables["differences"] = differences(y, main_set, everything, draws, FORM, main_names[1:],
                                        "Form minus")
    without = {n: pooled[n] for n in [FORM, *(f"Without {d}" for d in DIMENSIONS)]}
    d_draws = draw(y, without, removal, resamples)
    tables["dimensions"] = differences(y, without, removal, d_draws, FORM, list(without)[1:],
                                       "Form minus")
    tables["net_benefit"] = pd.DataFrame(
        [{"Threshold": t, "Refer everyone": net_benefit(y, np.ones(len(y)), t),
          **{n: net_benefit(y, d["calibrated"], t) for n, d in main_set.items()}}
         for t in NET_BENEFIT_GRID])
    tables["overlap"] = overlap(y, pooled)
    tables["subgroups"] = subgroup_table(X, y, pooled[FORM], resamples)
    tables["stability"] = stability(folds, final)
    counts = pd.Series([i for f in folds for i in f["items"]]).value_counts()
    tables["items"] = pd.DataFrame({"Column": counts.index, "Schools left out": counts.to_numpy(),
                                    "In the final form": counts.index.isin(final)}
                                   ).sort_values(["Schools left out", "Column"],
                                                 ascending=[False, True])
    # schools are numbered by size so that they cannot be identified by name
    rows = []
    for s, f in zip(sorted(set(groups)), folds):
        m = groups == s
        both = 0 < y[m].sum() < m.sum()
        rows.append({"n": int(m.sum()), "Cases": int(y[m].sum()), "C": f["C"],
                     "AUC": roc_auc_score(y[m], pooled[FORM]["raw"][m]) if both else np.nan,
                     "Cut points high": f["Cut points high"],
                     "Cut points middle": f["Cut points middle"]})
    schools = pd.DataFrame(rows).sort_values(["n", "Cases"], ascending=False, ignore_index=True)
    schools.insert(0, "School", range(1, len(schools) + 1))
    tables["schools"] = schools

    for name, table in tables.items():
        table.to_csv(OUT.format(name), index=False)
        run.output(OUT.format(name), f"D12: {name.replace('_', ' ')}")
    perf = tables["performance"]
    for _, r in perf[perf["Alternative"].isin([FORM, POINTS])].iterrows():
        note = "" if pd.isna(r["CI95 low"]) else f"95% CI {r['CI95 low']:.4f} to {r['CI95 high']:.4f}"
        run.finding(f"{r['Alternative']}: {r['Metric']}", round(r["Estimate"], 4), note)
    key = "Specificity at sensitivity 0.90"
    d = tables["differences"]
    for _, r in d[(d["Metric"] == key) & d["Form minus"].isin(PRIMARY)].iterrows():
        run.finding(f"Main contrast, {key}: form minus {r['Form minus']}",
                    round(r["Difference"], 4),
                    f"95% CI {r['CI95 low']:.4f} to {r['CI95 high']:.4f}")
    run.close()


if __name__ == "__main__":
    main()
