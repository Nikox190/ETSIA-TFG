from __future__ import annotations

# Pruebas de la estructura de carpetas generada por el scraper tabular.

import unittest

from scrapper.tabular.scrape_all_titulaciones import titulacion_folder_name
from scrapper.tabular.scrape_year_correct import titulacion_folder_name as legacy_titulacion_folder_name


class TabularScraperLayoutTests(unittest.TestCase):
    def test_titulacion_folder_uses_stable_folder_code_only(self) -> None:
        self.assertEqual(titulacion_folder_name("G58"), "G58")
        self.assertEqual(titulacion_folder_name("186__2"), "186__2")

    def test_legacy_scraper_uses_same_stable_folder_code(self) -> None:
        self.assertEqual(legacy_titulacion_folder_name("G58"), "G58")
        self.assertEqual(legacy_titulacion_folder_name("186__2"), "186__2")


if __name__ == "__main__":
    unittest.main()
