import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from agent_initialization.roster import HOME, direct_indices, generate
from agent_initialization.allocation import population_allocation


class PopulationTest(unittest.TestCase):
    def test_draws_in_shared_id_blocks(self):
        for seed in (42, 1001):
            weights = np.random.RandomState(seed).random_sample(67) ** 4
            for block in (7, 38, 67, 90):
                expected = np.random.RandomState(seed).choice(
                    67, size=block, replace=block > 67, p=weights / weights.sum())
                for n in (1, block // 2, block):
                    np.testing.assert_array_equal(direct_indices(weights, n, block, seed), expected[:n])

    def test_city_totals(self):
        for size in (1, 7, 10, 15, 49, 50, 51, 300):
            counts = population_allocation({"a": 0, "b": 30, "c": 18}, size * 3)
            self.assertEqual(sum(counts.values()), 3 * size)
            self.assertEqual(counts["a"], 1)

    def test_arbitrary_sizes_keep_shared_residents(self):
        data = Path(__file__).resolve().parents[1] / "data/population/NYC"
        census = pd.read_csv(data / "cbg_extracted_data.csv", dtype={HOME: str}, nrows=3)
        context = pd.read_csv(data / "cbg_context.csv", dtype={HOME: str})
        context = context[context[HOME].isin(census[HOME])].to_dict("records")
        seen = {}
        for size in (1, 7, 10, 15, 49, 50, 51, 125, 300):
            rows = list(generate(census, context, size))
            by_id = {r["id"]: r for r in rows}
            self.assertEqual(len(rows), len(census) * size)
            self.assertEqual(len(rows), len(by_id))
            for i in by_id.keys() & seen.keys():
                self.assertEqual(by_id[i], seen[i])
            seen.update(by_id)
        for size in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                list(generate(census, context, size))

    def test_repeated_draws_with_sparse_support(self):
        weights = np.array([0., .7, .3])
        long = direct_indices(weights, 80, 3)
        self.assertEqual(set(long), {1, 2})
        np.testing.assert_array_equal(direct_indices(weights, 2, 3), long[:2])
