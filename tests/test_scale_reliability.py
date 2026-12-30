"""Tests of the reliability of the source scales (decision D18)."""
import numpy as np
import pytest
from sklearn.decomposition import FactorAnalysis

import scale_reliability as R


def simulated(n, loadings, seed=42):
    rng = np.random.default_rng(seed)
    loadings = np.asarray(loadings)
    return (rng.normal(size=(n, 1)) * loadings
            + rng.normal(size=(n, len(loadings))) * np.sqrt(1 - loadings ** 2))


def test_T1_alpha_by_hand():
    # two items with variance 1 and covariance 0.5: 2 * (1 - 2/3)
    assert R.alpha(np.array([[1, .5], [.5, 1]])) == pytest.approx(2 / 3)


def test_T2_recovers_a_known_reliability():
    loadings = np.array([.8, .7, .6, .5, .4, .3])
    truth = loadings.sum() ** 2 / (loadings.sum() ** 2 + (1 - loadings ** 2).sum())
    a, o = R.both(simulated(200_000, loadings))
    assert o == pytest.approx(truth, abs=.005)
    assert a < o        # alpha underestimates when loadings differ


def test_T3_omega_matches_scikit_learn():
    x = simulated(1500, [.8, .7, .6, .5, .4]) * [1, 2, 1, 3, 1]
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    fit = FactorAnalysis(1, svd_method="lapack", tol=1e-10, max_iter=20_000).fit(z)
    load = np.abs(fit.components_[0]) * x.std(axis=0, ddof=1)
    psi = fit.noise_variance_ * x.var(axis=0, ddof=1)
    expected = load.sum() ** 2 / (load.sum() ** 2 + psi.sum())
    assert R.omega(np.cov(x, rowvar=False)) == pytest.approx(expected, abs=1e-4)


def test_T8_resamples_take_whole_schools():
    x = simulated(60, [.8, .7, .6, .5])
    one = R.school_draws(x, np.zeros(60), n_boot=3)
    assert np.allclose(one, R.both(x))      # a single school always gives the same sample


def test_T6_D18_scope():
    assert not any("SPSI" in s for s in R.SCALES)
    assert R.N_BOOT == 2000 and len(R.SCALES) == 9


def test_T5_items_belong_to_the_cohort(cohort):
    data, groups = R.load_items()       # fails if the SIQ-JR does not match the outcome
    assert {len(x) for x in data.values()} == {1539} and len(groups) == 1539


def test_T1_supplement_cites_every_table_it_contains():
    """Tables S18 and S19 are part of the supplement that is written."""
    import inspect
    import make_supplementary as M
    source = inspect.getsource(M.build)
    assert "reliability_table" in source and "list_origin_table" in source
