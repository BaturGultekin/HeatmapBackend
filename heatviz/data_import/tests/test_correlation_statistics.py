import unittest

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from heatviz.correlation_engine import (
    ultra_fast_correlation_batch_numba,
    compute_correlation_matrix,
    _process_all_pairs_small,
    _process_chunk_wrapper,
    _process_chunk_wrapper_fast,
)


class CorrelationStatisticsTests(unittest.TestCase):

    def calculate_pair(self, x, y, min_samples=10):
        matrix = np.ascontiguousarray(
            np.vstack([x, y]), dtype=np.float64
        )

        pairs = np.array([[0, 1]], dtype=np.int32)

        r, p, counts = ultra_fast_correlation_batch_numba(
            matrix, pairs, min_samples
        )

        return float(r[0]), float(p[0]), int(counts[0])

    def assert_matches_scipy(self, x, y):
        valid = np.isfinite(x) & np.isfinite(y)

        expected_r, expected_p = pearsonr(
            x[valid], y[valid]
        )

        r, p, count = self.calculate_pair(x, y)

        self.assertEqual(count, int(valid.sum()))

        np.testing.assert_allclose(
            r, expected_r, rtol=1e-10, atol=1e-12
        )

        np.testing.assert_allclose(
            p, expected_p, rtol=1e-7, atol=1e-300
        )

        self.assertTrue(0.0 <= p <= 1.0)

    def test_positive_and_negative_correlations(self):
        for n in [10, 20, 30, 31, 100]:
            rng = np.random.default_rng(42 + n)

            x = rng.normal(size=n)
            y = 0.8 * x + 0.5 * rng.normal(size=n)

            for sign in [1, -1]:
                with self.subTest(n=n, sign=sign):
                    self.assert_matches_scipy(x, sign * y)

    def test_missing_and_nonfinite_values(self):
        rng = np.random.default_rng(42)

        x = rng.normal(size=20)
        y = x + rng.normal(scale=0.3, size=20)

        x[1] = np.nan
        y[3] = np.nan
        y[5] = np.inf

        self.assert_matches_scipy(x, y)

    def test_perfect_correlations(self):
        x = np.arange(20, dtype=np.float64)

        for sign in [1, -1]:
            with self.subTest(sign=sign):
                r, p, count = self.calculate_pair(
                    x, sign * x
                )

                self.assertAlmostEqual(r, sign, places=12)
                self.assertLessEqual(p, 1e-12)
                self.assertEqual(count, 20)

    def test_constant_expression(self):
        x = np.ones(20)
        y = np.arange(20, dtype=np.float64)

        r, p, count = self.calculate_pair(x, y)

        self.assertEqual(r, 0.0)
        self.assertEqual(p, 1.0)
        self.assertEqual(count, 20)

    def test_insufficient_observations(self):
        x = np.arange(9, dtype=np.float64)

        r, p, count = self.calculate_pair(x, x)

        self.assertEqual(r, 0.0)
        self.assertEqual(p, 1.0)
        self.assertEqual(count, 9)

    def test_two_valid_observations(self):
        x = np.array([1.0, 2.0])

        r, p, count = self.calculate_pair(
            x, -x, min_samples=2
        )

        self.assertAlmostEqual(r, -1.0)
        self.assertEqual(p, 1.0)
        self.assertEqual(count, 2)

    def test_uncorrelated_expression(self):
        x = np.tile([-1.0, 1.0], 10)
        y = np.tile([1.0, 1.0, -1.0, -1.0], 5)

        self.assert_matches_scipy(x, y)

    def test_all_processing_paths(self):
        rng = np.random.default_rng(42)

        x = rng.normal(size=20)
        y = x + rng.normal(scale=0.1, size=20)

        matrix = np.ascontiguousarray(
            np.vstack([x, y, -x])
        )

        genes = ["A", "B", "C"]

        pairs = np.array(
            [[0, 1], [0, 2], [1, 2]],
            dtype=np.int32
        )

        small = _process_all_pairs_small(
            matrix, genes, 0.5, 0.05, 100, 10
        )

        regular_chunk = _process_chunk_wrapper(
            matrix, pairs, 0.5, 0.05, genes, 10
        )

        fast_chunk = _process_chunk_wrapper_fast(
            matrix, pairs, 0.5, 0.05, genes, 10
        )

        for results in [
            small["correlations"],
            regular_chunk,
            fast_chunk,
        ]:
            self.assertEqual(len(results), 3)

            self.assertEqual(
                sum(
                    edge["correlation"] < 0
                    for edge in results
                ),
                2
            )

    def test_pipeline_preserves_input_precision(self):
        x = np.arange(20, dtype=np.float64)

        df = pd.DataFrame(
            [
                1e9 + x,
                1e9 + 2 * x,
                1e9 - x,
            ],
            index=["A", "B", "C"]
        )

        result = compute_correlation_matrix(
            df,
            {
                "correlationThreshold": 0.5,
                "pValueThreshold": 0.05,
                "variancePercentile": 0.0,
                "minSamples": 10,
                "nProcesses": 1,
            }
        )

        self.assertNotIn("error", result)
        self.assertEqual(result["totalCorrelations"], 3)


    def test_large_pipeline_after_small_analysis(self):
        rng = np.random.default_rng(42)

        matrix = rng.normal(size=(450, 100))
        signal = rng.normal(size=100)

        for i in range(10):
            sign = 1 if i < 5 else -1
            matrix[i] = (
                sign * signal
                + rng.normal(scale=0.05, size=100)
            )

        df = pd.DataFrame(
            matrix,
            index=[f"Gene_{i:03d}" for i in range(450)]
        )

        filters = {
            "correlationThreshold": 0.9,
            "pValueThreshold": 0.05,
            "variancePercentile": 0.0,
            "minSamples": 10,
            "nProcesses": 2,
            "maxCorrelations": 1000,
        }

        small = compute_correlation_matrix(
            df.iloc[:10], filters
        )

        self.assertNotIn("error", small)
        self.assertEqual(small["totalCorrelations"], 45)

        large = compute_correlation_matrix(df, filters)

        self.assertNotIn("error", large)
        self.assertTrue(large["performance"]["parallelProcessing"])
        self.assertEqual(large["totalPairsComputed"], 101025)
        self.assertEqual(large["totalCorrelations"], 45)

        positive = sum(
            e["correlation"] > 0
            for e in large["correlations"]
        )

        negative = sum(
            e["correlation"] < 0
            for e in large["correlations"]
        )

        self.assertEqual(positive, 20)
        self.assertEqual(negative, 25)


if __name__ == "__main__":
    unittest.main()
