"""
Reliability of the source scales and of the SIQ-JR (decision D18).

Cronbach's alpha and McDonald's omega (one factor, maximum likelihood) in the whole sample,
with confidence intervals from resamples of schools. The SPSI-R is left out until its
scoring key is confirmed (D19), and the 20-item index is left out by D2.

Usage (from the repository root):  python src/scale_reliability.py
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import _cohort as C
from _audit import Run

N_BOOT = 2000
JOBS = 3
TOLERANCE = 1e-7
MAX_ITERATIONS = 5000

# Subscale keys reproduce the totals stored in the source file (verify_item_coding.py).
SCALES = {
    "PHQ-8": [f"phq9_{i}_0" for i in range(1, 9)],
    "GAD-7": [f"gad7_{i}_0" for i in range(1, 8)],
    "BHS": [f"beck_{i}_0" for i in range(1, 21)],
    "CAPE-P15": None,   # irregular column names: taken by prefix
    "ERQ-CA, cognitive reappraisal": [f"erq_{i}_0" for i in (1, 3, 5, 7, 8, 10)],
    "ERQ-CA, expressive suppression": [f"erq_{i}_0" for i in (2, 4, 6, 9)],
    "CBT-SQ, behavioral activation": [f"cbt_{i}_0" for i in range(1, 8)],
    "CBT-SQ, cognitive restructuring": [f"cbt_{i}_0" for i in (8, 9, 10, 11, 12, 14, 16)],
    "SIQ-JR": [f"siq_{i}_0" for i in range(1, 16)],
}
EXPECTED_ITEMS = {"CAPE-P15": 15}

SCRIPT = "src/scale_reliability.py"
INPUTS = ["datos.csv", "src/_cohort.py"]
OUT = "results/S8_scale_reliability.csv"


def alpha(cov):
    k = len(cov)
    return k / (k - 1) * (1 - np.trace(cov) / cov.sum())


def one_factor(cov):
    """(loadings, unique variances) of the one-factor model by maximum likelihood (EM)."""
    sd = np.sqrt(np.diag(cov))
    r = cov / np.outer(sd, sd)
    values, vectors = np.linalg.eigh(r)
    load = vectors[:, -1] * np.sqrt(values[-1])
    load = .9 * load * np.sign(load.sum())
    psi = 1 - load ** 2
    for _ in range(MAX_ITERATIONS):
        w = load / psi
        beta = w / (1 + load @ w)
        rb = r @ beta
        new = rb / (1 - beta @ load + beta @ rb)
        new_psi = 1 - new * rb
        change = max(np.abs(new - load).max(), np.abs(new_psi - psi).max())
        load, psi = new, new_psi
        if psi.min() <= 0:
            raise RuntimeError("A unique variance is not positive.")
        if change < TOLERANCE:
            return load * sd, psi * sd ** 2
    raise RuntimeError("The one-factor model did not converge.")


def omega(cov):
    load, psi = one_factor(cov)
    common = load.sum() ** 2
    return common / (common + psi.sum())


def both(items):
    cov = np.cov(items, rowvar=False)
    return alpha(cov), omega(cov)


def school_draws(items, groups, n_boot=N_BOOT, seed=C.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == s) for s in sorted(set(groups))]
    out = []
    for _ in range(n_boot):
        chosen = rng.integers(0, len(members), len(members))
        out.append(both(items[np.concatenate([members[i] for i in chosen])]))
    return np.array(out)


def one_scale(name, items, groups, n_boot=N_BOOT):
    point = both(items)
    low, high = np.percentile(school_draws(items, groups, n_boot), [2.5, 97.5], axis=0)
    row = {"Scale": name, "Items": items.shape[1], "n": len(items)}
    for i, m in enumerate(("Alpha", "Omega")):
        row.update({m: point[i], f"{m} CI95 low": low[i], f"{m} CI95 high": high[i]})
    return row


def load_items():
    """({scale: matrix of answers}, school of each participant), complete cases of the cohort."""
    X, _, siq, groups = C.load_cohort()
    source = C.read_source("datos.csv").loc[X.index]
    siq_items = source[SCALES["SIQ-JR"]].astype(float)
    # the join by index is checked against the total that defines the outcome
    if not np.allclose(siq_items.sum(axis=1) - C.SIQ_OFFSET, np.asarray(siq, dtype=float)):
        raise ValueError("The SIQ-JR items do not match the total of the cohort.")
    data = {}
    for name, columns in SCALES.items():
        if name == "SIQ-JR":
            data[name] = siq_items.to_numpy()
            continue
        if columns is None:
            columns = [c for c in X.columns if c.startswith("cape")]
            if len(columns) != EXPECTED_ITEMS[name]:
                raise ValueError(f"{name}: {len(columns)} items found.")
        data[name] = X[columns].to_numpy(dtype=float)
    return data, np.asarray(groups)


def main():
    C.verify()
    data, groups = load_items()
    run = Run("S8", "Reliability of the source scales", SCRIPT, C.RANDOM_STATE, INPUTS,
              "Decision D18. The SPSI-R awaits its scoring key (D19). It does not change the index.")
    table = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(one_scale)(n, x, groups)
                                               for n, x in data.items()))
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for _, r in table.iterrows():
        run.finding(f"{r['Scale']}: omega", round(r["Omega"], 4),
                    f"95% CI {r['Omega CI95 low']:.4f} to {r['Omega CI95 high']:.4f}; "
                    f"alpha {r['Alpha']:.4f}")
    run.output(OUT, "D18: alpha and omega with intervals by school")
    run.close()


if __name__ == "__main__":
    main()
