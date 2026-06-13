from __future__ import annotations

# Pruebas de generacion de casos sinteticos de benchmark.

import unittest
from collections import Counter

from rag_app.benchmark_data import build_default_benchmark_cases


class BenchmarkDataTests(unittest.TestCase):
    def test_generates_exactly_100_cases(self) -> None:
        cases = build_default_benchmark_cases()

        self.assertEqual(len(cases), 100)

    def test_categories_are_balanced(self) -> None:
        cases = build_default_benchmark_cases()
        counts = Counter(case.category for case in cases)

        self.assertEqual(counts["tabular"], 30)
        self.assertEqual(counts["semantic"], 30)
        self.assertEqual(counts["hybrid"], 20)
        self.assertEqual(counts["ambiguous"], 20)


if __name__ == "__main__":
    unittest.main()
