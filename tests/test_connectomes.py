import unittest

import numpy as np

from asd_mri_preprocessing.connectomes import (
    build_functional_connectivity,
    build_morphometric_similarity,
    summarize_network_connectivity,
)


class ConnectomeTests(unittest.TestCase):
    def test_msn_is_symmetric_and_bounded(self) -> None:
        rng = np.random.default_rng(7)
        morphometry = rng.normal(size=(20, 7))
        msn = build_morphometric_similarity(morphometry)
        self.assertEqual(msn.shape, (20, 20))
        np.testing.assert_allclose(msn, msn.T)
        np.testing.assert_allclose(np.diag(msn), 0.0)
        self.assertTrue(np.all(msn >= -1.0))
        self.assertTrue(np.all(msn <= 1.0))

    def test_fc_recovers_correlated_signals(self) -> None:
        rng = np.random.default_rng(9)
        base = rng.normal(size=120)
        timeseries = np.column_stack([base, base + rng.normal(0, 0.05, 120), rng.normal(size=120)])
        fc = build_functional_connectivity(timeseries)
        self.assertEqual(fc.shape, (3, 3))
        self.assertGreater(fc[0, 1], 2.0)
        np.testing.assert_allclose(fc, fc.T)
        np.testing.assert_allclose(np.diag(fc), 0.0)

    def test_network_summary(self) -> None:
        adjacency = np.asarray(
            [
                [0.0, 1.0, 2.0, 2.0],
                [1.0, 0.0, 2.0, 2.0],
                [2.0, 2.0, 0.0, 3.0],
                [2.0, 2.0, 3.0, 0.0],
            ]
        )
        summary = summarize_network_connectivity(adjacency, ["A", "A", "B", "B"])
        self.assertEqual(summary["within:A"], 1.0)
        self.assertEqual(summary["within:B"], 3.0)
        self.assertEqual(summary["between:A|B"], 2.0)


if __name__ == "__main__":
    unittest.main()
