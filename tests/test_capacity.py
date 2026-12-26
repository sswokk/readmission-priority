"""Independent checks of the ranking rules and aggregate metrics."""
from contextlib import closing
import json
import unittest

import numpy as np
import pandas as pd

from data_access import ROOT, connect
from prioritization import (evaluate, history_lottery, paired_uncertainty, rankings, slots, weighted_hits)


class RankingTests(unittest.TestCase):
    def test_window_ranks(self):
        with closing(connect('sqlite')) as db:
            order = rankings(db, [0.30, 0.12, 0.90, 0.05], [2, 0, 1, 4])
        self.assertEqual(order['model'].tolist(), [2, 0, 1, 3])
        self.assertEqual(order['history'].tolist(), [3, 0, 2, 1])
        pt = evaluate([1, 0, 1, 0], order, 50)
        self.assertEqual(pt['policies']['model']['found'], 2)
        self.assertEqual(pt['policies']['history']['found'], 1)
        self.assertEqual(pt['policies']['random']['found'], 1.0)
        self.assertEqual(pt['policies']['model']['lift'], 2.0)

    def test_equal_scores_use_reproducible_unique_ranks(self):
        def ties():
            with closing(connect('sqlite')) as db:
                return rankings(db, [0.2] * 10, [1] * 10)
        a, b = ties(), ties()
        np.testing.assert_array_equal(a['model'], b['history'])
        self.assertEqual(len(set(a['model'][:4])), 4)

    def test_round_down_and_boundaries(self):
        self.assertEqual(slots(19802, 10), 1980)
        self.assertEqual(slots(79, 100), 79)
        self.assertEqual(slots(9, 10), 0)
        for bad in [-1, 101, 1.5]:
            with self.assertRaises(ValueError):
                slots(100, bad)
        zero = evaluate([1, 0], {'model': np.arange(2)}, 0)
        self.assertIsNone(zero['policies']['model']['precision'])

    def test_tie_expectation(self):
        # One certain hit plus a single slot among three ties with two returns.
        info = history_lottery([4, 2, 2, 2, 1], [1, 1, 1, 0, 1], 2)
        self.assertEqual((info['tied'],info['available'],info['certain']), (3,1,1))
        self.assertAlmostEqual(info['expected'], 1 + 2/3)
        self.assertEqual((info['low'], info['high']), (1,2))

    def test_invalid_scores(self):
        with closing(connect('sqlite')) as db, self.assertRaises(ValueError):
            rankings(db, [np.nan], [0])

    def test_cluster_weights_equal_explicit_duplicates(self):
        y = np.array([0, 1, 0, 1, 1, 0, 1])
        w = np.array([0, 3, 4, 0, 2, 1, 0])
        copies = np.repeat(y, w)
        for k in range(len(copies) + 1):
            self.assertEqual(weighted_hits(y, w, k), copies[:k].sum())

    def test_identical_orders_have_zero_difference(self):
        ids, y = np.repeat(np.arange(13), 2), np.tile([1, 0], 13)
        order = dict(model=np.arange(len(y)), history=np.arange(len(y)))
        result = paired_uncertainty(ids, y, order, draws=50)
        self.assertEqual([result[x] for x in ('delta', 'low', 'high')], [0, 0, 0])
        self.assertEqual(result['p_two_sided'], 1.0)

    def test_published_results_reconcile(self):
        d = json.loads((ROOT/'results/capacity.json').read_text())
        baseline = json.loads((ROOT/'results/results.json').read_text())
        self.assertEqual(d['name'], baseline['winner'])
        self.assertEqual(d['fixed']['n'], baseline['test']['n'])
        self.assertEqual(len(d['dev']), 100)
        self.assertEqual(d['fixed']['pct'], 10)
        for point in d['dev']+[d['fixed']]:
            self.assertEqual(point['k'], slots(point['n'], point['pct']))
            for m in point['policies'].values():
                self.assertAlmostEqual(m['found'] + m['missed'], point['events'])
                self.assertAlmostEqual(m['found'] + m['no_return'], point['k'])
                self.assertAlmostEqual(m['recall'], m['found']/point['events'])
                self.assertAlmostEqual(m['precision'], m['found']/point['k'])
            self.assertAlmostEqual(point['policies']['random']['lift'], 1.0)
        self.assertEqual(d['dev'][0]['n'], baseline['train']['n'])
        for name in ['model', 'history', 'random']:
            r = [p['policies'][name]['recall'] for p in d['dev']]
            self.assertTrue(all(np.diff(r) >= 0))
            self.assertEqual(r[-1], 1.0)
        table = pd.read_csv(ROOT/'results/capacity.csv')
        self.assertEqual(len(table), 303)
        self.assertEqual(set(table[table.split == 'test'].capacity_pct), {10})
        fixed = d['fixed']['policies']
        self.assertAlmostEqual(d['comparison']['delta'], fixed['model']['recall']-fixed['history']['recall'])


if __name__ == "__main__":
    unittest.main()
