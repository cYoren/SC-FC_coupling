import numpy as np, pandas as pd, importlib.util, pathlib
spec = importlib.util.spec_from_file_location("dp", pathlib.Path(__file__).parents[1] / "scripts" / "decide_primary.py")
dp = importlib.util.module_from_spec(spec); spec.loader.exec_module(dp)

def test_equal_tail_p_bounds_and_symmetry():
    null = np.arange(-50, 51) / 100.0
    assert dp.equal_tail_p(null, 10.0) == 2 / 102
    assert abs(dp.equal_tail_p(null, 0.0) - 1.0) < 1e-12
    assert dp.equal_tail_p(null, 0.3) == dp.equal_tail_p(null, -0.3)

def test_binom_upper_known():
    # P(X>=1 | n=1, p) = p
    assert abs(dp.binom_upper(1, 1, 0.075) - 0.075) < 1e-12
    assert dp.binom_upper(0, 10, 0.3) == 1.0

def test_holm_known():
    adj = dp.holm([0.01, 0.04])
    assert np.allclose(adj, [0.02, 0.04])
    adj = dp.holm([0.04, 0.01])
    assert np.allclose(adj, [0.04, 0.02])
