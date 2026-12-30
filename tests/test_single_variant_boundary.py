"""Regression tests for single-variant (p=1) boundary handling in finemap and finemap_multi_ancestry."""
from __future__ import annotations

import numpy as np

import apsidal


def test_single_variant_null_has_no_dead_component_discontinuity():
    """p=1 null z-scores (|z| <= 1) must yield PIP=0 and zero components, with no jump at 1e-12."""
    R1 = np.array([[1.0]])
    for zv in (0.0, 1e-13, 1e-11, 0.1, 0.5, 1.0):
        res = apsidal.finemap(np.array([zv]), R1)
        assert float(res.pip[0]) < 0.05, f"Unexpected high PIP for z={zv}: {res.pip[0]}"
        assert res.alpha.shape == (0, 1)
        assert res.lbf.shape == (0,)
        assert res.credible_sets == []
        assert len(res.credible_sets) == 0

    # Active single-variant signals still recover cleanly
    r_mod = apsidal.finemap(np.array([4.5]), R1)
    assert r_mod.pip[0] > 0.5 and len(r_mod.credible_sets) == 1
    r_hi = apsidal.finemap(np.array([9.0]), R1)
    assert r_hi.pip[0] > 0.99 and len(r_hi.credible_sets) == 1


def test_multi_ancestry_single_variant_recovers_signal_and_stays_null_on_noise():
    """finemap_multi_ancestry at p=1 must not absorb the signal into sigma2 = z^2."""
    R1 = np.array([[1.0]])
    res_sig = apsidal.finemap_multi_ancestry(
        [np.array([10.0]), np.array([10.0])],
        [R1, R1],
    )
    assert 1.0 <= res_sig.sigma2 < 1.2  # sampling variance 1 and the little noise that the model allows for by default
    assert float(res_sig.pip[0]) > 0.99
    assert len(res_sig.credible_sets) == 1
    assert res_sig.credible_sets[0]["indices"] == [0]

    res_null = apsidal.finemap_multi_ancestry(
        [np.array([0.4]), np.array([-0.3])],
        [R1, R1],
    )
    assert float(res_null.pip[0]) < 0.05
    assert res_null.credible_sets == []


def test_multi_ancestry_single_unmasked_variant_and_backend_parity():
    """An ancestry with a single unmasked variant keeps unit sigma2, and backends agree on non-saturating z."""
    R1 = np.array([[1.0]])
    R2 = np.array([[1.0, 0.5], [0.5, 1.0]])
    z_a = np.array([10.0, 5.0])
    z_b = np.array([10.0, 0.0])
    m_a = np.array([True, True])
    m_b = np.array([True, False])
    res = apsidal.finemap_multi_ancestry([z_a, z_b], [R2, R2], masks=[m_a, m_b])
    assert res.diagnostics["sigma2_per_ancestry"][1] == 1.0
    assert float(res.pip[0]) > 0.94

    # Non-saturating z=2.5 backend parity on PIP, LBF, and alpha
    r_def = apsidal.finemap(np.array([2.5]), R1)
    r_np = apsidal.finemap(np.array([2.5]), R1, backend="numpy")
    assert 0.05 < float(r_def.pip[0]) < 0.99
    assert np.allclose(r_def.pip, r_np.pip, atol=0.05)  # stochastic C++ MCMC vs analytical NumPy reference
    assert np.allclose(r_def.lbf, r_np.lbf, atol=1e-12)
    assert np.allclose(r_def.alpha, r_np.alpha, atol=1e-12)
