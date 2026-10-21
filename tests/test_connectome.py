import numpy as np
import pytest

from scfc.io import Connectome


def _ok(n=4):
    sc = np.ones((n, n)); np.fill_diagonal(sc, 0)
    fc = np.full((n, n), 0.2); np.fill_diagonal(fc, 1)
    return dict(dataset="x", subject="s", atlas="a", sc=sc, fc=fc, length=None, gd=None,
                labels=[str(i) for i in range(n)], meta={})


def test_valid():
    Connectome(**_ok())


@pytest.mark.parametrize("field,mutate", [
    ("sc", lambda m: m.__setitem__((0, 1), 5.0)),          # asymmetric
    ("sc", lambda m: m.__setitem__((0, 0), 1.0)),          # nonzero diagonal
    ("fc", lambda m: m.__setitem__((1, 1), 0.0)),          # diagonal not 1
])
def test_invalid(field, mutate):
    kw = _ok()
    mutate(kw[field])
    with pytest.raises(ValueError):
        Connectome(**kw)
