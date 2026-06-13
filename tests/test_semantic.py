from __future__ import annotations

# Pruebas del recuperador semantico y reranking de resultados.

import unittest

from rag_app.semantic import _reranked_score


class SemanticRerankTests(unittest.TestCase):
    def test_exact_subject_name_beats_generic_subject_name(self) -> None:
        query = "resume el temario de matematicas i"
        exact_score = _reranked_score(
            query,
            0.5,
            "Tema 1. Numeros complejos. Tema 2. Funciones.",
            {"nombre_asignatura": "Matemáticas I", "seccion": "Temario Desarrollado"},
        )
        generic_score = _reranked_score(
            query,
            0.5,
            "Tema 1. Numeros complejos. Tema 2. Funciones.",
            {"nombre_asignatura": "Matemáticas", "seccion": "Temario Desarrollado"},
        )

        self.assertGreater(exact_score, generic_score)

    def test_exact_subject_name_beats_unrelated_subject(self) -> None:
        query = "como se evalua fundamentos de informatica"
        exact_score = _reranked_score(
            query,
            0.5,
            "Examen de teoria 60%, practicas 30%, seguimiento 10%",
            {"nombre_asignatura": "Fundamentos de Informática", "seccion": "8.2 Criterios de evaluación"},
        )
        unrelated_score = _reranked_score(
            query,
            0.5,
            "Examen de teoria 40%, practicas 30%, trabajos 20%",
            {"nombre_asignatura": "Modelización: Mecánica de Medios Continuos y Estructuras", "seccion": "7.2 Criterios de evaluación"},
        )

        self.assertGreater(exact_score, unrelated_score)


if __name__ == "__main__":
    unittest.main()
