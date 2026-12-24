"""Tests run from the repository root, like the scripts:  python -m pytest"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def cohort():
    import _cohort as C
    path = ROOT / "datos.csv"
    if not path.exists():
        pytest.skip("datos.csv is not distributed with the repository")
    X, y, siq, clusters = C.load_cohort(path)
    Xtr, Xte, ytr, yte, *_ = C.split(X, y, siq, clusters)
    return Xtr, Xte, ytr.astype(int).to_numpy(), yte.astype(int).to_numpy()
