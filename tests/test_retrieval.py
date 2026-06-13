from __future__ import annotations

# Pruebas de conversion de resultados y capa de retrieval combinada.

import unittest

from rag_app.retrieval import RetrievalLayer, semantic_result_to_contexts, tabular_result_to_contexts
from rag_app.semantic import SemanticResult
from rag_app.tabular import TabularResult


class _FakeTabularRetriever:
    def __init__(self) -> None:
        self.calls = 0

    def retrieve(self, question: str, **kwargs):
        self.calls += 1
        return [TabularResult("Horarios encontrados", [{"asignatura": "X", "aula": "A1"}])]


class _FakeSemanticRetriever:
    def __init__(self) -> None:
        self.calls = 0

    def search(self, question: str, **kwargs):
        self.calls += 1
        return []


class RetrievalTests(unittest.TestCase):
    def test_tabular_results_are_normalized(self) -> None:
        raw = [
            TabularResult(
                "Asignaturas relacionadas",
                [
                    {"codigo": "606010107", "nombre": "Fundamentos de Análisis de Algoritmos"},
                    {"codigo": "606010312", "nombre": "Robótica"},
                ],
            )
        ]

        contexts = tabular_result_to_contexts(raw)

        self.assertEqual(len(contexts), 1)
        self.assertEqual(contexts[0].source, "tabular")
        self.assertEqual(contexts[0].rows[0]["codigo"], "606010107")
        self.assertIn("Fundamentos de Análisis", contexts[0].text)

    def test_semantic_results_are_normalized(self) -> None:
        raw = [
            SemanticResult(
                chunk_id="abc123",
                score=0.87,
                text="La evaluación continua se calculará mediante pruebas y prácticas.",
                metadata={
                    "codigo_asignatura": "606010107",
                    "nombre_asignatura": "Fundamentos de Análisis de Algoritmos",
                    "seccion": "8.2 Evaluación",
                    "curso_academico": "2025-2026",
                    "source_url": "https://example.test/guia.pdf",
                },
            )
        ]

        contexts = semantic_result_to_contexts(raw)

        self.assertEqual(len(contexts), 1)
        self.assertEqual(contexts[0].source, "semantic")
        self.assertEqual(contexts[0].score, 0.87)
        self.assertIn("606010107", contexts[0].title)
        self.assertEqual(contexts[0].metadata["curso_academico"], "2025-2026")

    def test_semantic_document_titles_do_not_require_subject_code(self) -> None:
        raw = [
            SemanticResult(
                chunk_id="doc1",
                score=0.8,
                text="La normativa regula la evaluacion.",
                metadata={
                    "document_type": "normativa",
                    "title": "Normativa de evaluacion",
                    "seccion": "Contenido",
                    "source_url": "https://example.test/evaluacion.pdf",
                },
            ),
            SemanticResult(
                chunk_id="doc2",
                score=0.7,
                text="Plazos de matricula.",
                metadata={
                    "document_type": "plazo_interes",
                    "title": "Curso 2025-2026",
                    "seccion": "PLAZOS",
                    "curso_academico": "2025-2026",
                },
            ),
        ]

        contexts = semantic_result_to_contexts(raw)

        self.assertEqual(contexts[0].title, "Normativa de evaluacion - Contenido")
        self.assertEqual(contexts[1].title, "Curso 2025-2026 - PLAZOS - 2025-2026")

    def test_guide_question_does_not_retrieve_tabular_noise(self) -> None:
        layer = RetrievalLayer.__new__(RetrievalLayer)
        layer.tabular = _FakeTabularRetriever()
        layer.semantic = _FakeSemanticRetriever()

        bundle = layer.retrieve("que practicas hay en botanica forestal dendrologia")

        self.assertEqual(bundle.route.route, "semantic")
        self.assertEqual(layer.tabular.calls, 0)
        self.assertEqual(len(bundle.tabular), 0)
        self.assertEqual(layer.semantic.calls, 1)

    def test_explicit_classroom_question_still_retrieves_tabular(self) -> None:
        layer = RetrievalLayer.__new__(RetrievalLayer)
        layer.tabular = _FakeTabularRetriever()
        layer.semantic = _FakeSemanticRetriever()

        bundle = layer.retrieve("en que aula se da prevencion de riesgos laborales")

        self.assertEqual(bundle.route.route, "tabular")
        self.assertEqual(layer.tabular.calls, 1)
        self.assertEqual(len(bundle.tabular), 1)
        self.assertEqual(layer.semantic.calls, 0)


if __name__ == "__main__":
    unittest.main()
