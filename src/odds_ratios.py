"""
Odds ratios of the variables retained by the L1 model (decision D8).

An unpenalised logistic regression restricted to those variables is refitted on 1,000
bootstrap resamples of the training partition. The odds ratio is the exponential of the
mean coefficient, with a percentile interval. The published file
(results/selected_features_with_odds_ratios.csv) also carries the Spanish item wording;
this script regenerates its numbers and fails if they differ.

Usage (from the repository root):  python src/odds_ratios.py
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import _cohort as C
from _audit import Run

SCRIPT = "src/odds_ratios.py"
PUBLISHED = "results/selected_features_with_odds_ratios.csv"
OUT = "results/M2_odds_ratios.csv"
N_BOOT = 1000


def bootstrap_coefficients(X, y, n_boot=N_BOOT, seed=C.RANDOM_STATE):
    Z, rng = StandardScaler().fit_transform(X), np.random.RandomState(seed)
    draws = []
    for _ in range(n_boot):
        i = rng.choice(len(Z), size=len(Z), replace=True)
        # C=inf: no penalty
        fit = LogisticRegression(C=np.inf, class_weight="balanced", max_iter=2000).fit(Z[i], y[i])
        draws.append(fit.coef_[0])
    return np.array(draws)


def odds_ratios(Xtr, y_tr, n_boot=N_BOOT):
    l1 = LogisticRegression(**C.L1_PARAMS).fit(StandardScaler().fit_transform(Xtr), y_tr).coef_[0]
    kept = Xtr.columns[l1 != 0]
    draws = bootstrap_coefficients(Xtr[kept], y_tr, n_boot)
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    out = pd.DataFrame({"Column": kept, "Coefficient": l1[l1 != 0],
                        "Odds_Ratio": np.exp(draws.mean(axis=0)),
                        "OR_CI_95_low": np.exp(low), "OR_CI_95_high": np.exp(high)})
    order = out["Coefficient"].abs().sort_values(ascending=False).index
    return out.loc[order].reset_index(drop=True)


def largest_difference(table, published):
    cols = ["Coefficient", "Odds_Ratio", "OR_CI_95_low", "OR_CI_95_high"]
    if len(table) != len(published):
        raise ValueError(f"{len(table)} variables against {len(published)} published")
    return float(np.abs(table[cols].to_numpy() - published[cols].to_numpy()).max())


def main():
    C.verify()
    X, y, siq, clusters = C.load_cohort()
    Xtr, _, ytr, *_ = C.split(X, y, siq, clusters)
    table = odds_ratios(Xtr, ytr.astype(int).to_numpy())
    gap = largest_difference(table, pd.read_csv(PUBLISHED))
    if gap > 1e-6:
        raise SystemExit(f"The published odds ratios are not reproduced (largest difference {gap:.2g}).")
    run = Run("M2", "Odds ratios of the retained variables", SCRIPT, C.RANDOM_STATE,
              ["datos.csv", "src/_cohort.py", PUBLISHED], "Decision D8.")
    table.to_csv(OUT, index=False)
    run.output(OUT, "Odds ratios with 95% CI")
    run.finding("largest difference from the published file", f"{gap:.1e}")
    run.close()
    print(table.round(3).to_string(index=False))
    print(f"\nPublished values reproduced (largest difference {gap:.1e}).")


if __name__ == "__main__":
    main()
