import numpy as np
import pytest

from scfc import geometry as geo


def test_euclidean_known_answer():
    c = np.array([[0, 0, 0], [3, 4, 0], [0, 0, 12]], float)
    D = geo.euclidean(c)
    assert D[0, 1] == 5 and D[0, 2] == 12 and D[1, 2] == 13
    assert np.array_equal(D, D.T) and np.all(np.diag(D) == 0)


def test_euclidean_bad_shape():
    with pytest.raises(ValueError):
        geo.euclidean(np.zeros((3, 2)))


def test_hemi_pair_known_answer():
    H = geo.hemi_pair(np.array(["L", "L", "R"]))
    assert H.tolist() == [[0, 0, 1], [0, 0, 1], [1, 1, 0]]
    with pytest.raises(ValueError):
        geo.hemi_pair(np.array(["L", "X"]))
