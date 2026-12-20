"""Cross-check the future-aware benchmark against exhaustive eviction choices."""
from itertools import combinations, product
from pathlib import Path
import runpy
import unittest

future_misses = runpy.run_path(str(Path(__file__).with_name("replay.py")))["future_misses"]


def optimum(sequence, slots):
    states = {frozenset(): 0}
    for ids in sequence:
        new = {}
        wanted = frozenset(ids)
        for resident, cost in states.items():
            keep = resident - wanted
            for rest in combinations(keep, min(len(keep), slots - len(wanted))):
                after = wanted.union(rest)
                misses = cost + len(wanted - resident)
                new[after] = min(misses, new.get(after, misses))
        states = new
    return min(states.values())


class OracleTest(unittest.TestCase):
    def test_against_exhaustive_search(self):
        choices = list(combinations(range(5), 2))
        for seq in product(choices, repeat=4):
            records = [(0, 2, ids) for ids in seq]
            self.assertEqual(future_misses(records, 3), optimum(seq, 3))

    def test_layer_identity(self):
        self.assertEqual(future_misses([(0, 1, [3]), (1, 1, [3]), (0, 1, [3])], 2), 2)


if __name__ == "__main__":
    unittest.main()
