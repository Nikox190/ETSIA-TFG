from __future__ import annotations

# Pruebas de opciones de perfil academico cargadas desde la capa tabular.

import unittest

from tabular.repositories import _build_profile_options


class ProfileOptionsTests(unittest.TestCase):
    def test_builds_degrees_and_years_from_rows(self) -> None:
        options = _build_profile_options(
            [
                ("Grado en Ingenieria Informatica", "1"),
                ("Grado en Ingenieria Informatica", "3"),
                ("Grado en Ingenieria Mecanica", "2"),
            ]
        )

        self.assertEqual(options.years, ["1", "2", "3"])
        self.assertEqual([degree.name for degree in options.degrees], [
            "Grado en Ingenieria Informatica",
            "Grado en Ingenieria Mecanica",
        ])
        self.assertEqual(options.degrees[0].years, ["1", "3"])


if __name__ == "__main__":
    unittest.main()
