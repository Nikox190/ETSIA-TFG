from __future__ import annotations

# Pruebas de inferencia de entidades academicas en preguntas del usuario.

import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from rag_app.entity_filters import infer_subject_from_question, infer_titulacion_nombre
from rag_app.query_filters import build_semantic_filter_plan


class EntityFiltersTests(unittest.TestCase):
    def test_infer_titulacion_uses_tabular_query_layer(self) -> None:
        with patch(
            "rag_app.entity_filters.load_titulacion_names",
            return_value=["Grado en Ingenieria Mecanica", "Grado en Ingenieria Informatica"],
        ):
            self.assertEqual(
                infer_titulacion_nombre("horario de matematicas en ingenieria mecanica"),
                "Grado en Ingenieria Mecanica",
            )

    def test_infer_subject_uses_tabular_subject_candidates(self) -> None:
        rows = [("606410101", "Matematicas I", "Grado en Ingenieria Mecanica", "2025-2026")]
        with patch("rag_app.entity_filters.load_subject_candidates", return_value=rows):
            subject = infer_subject_from_question("que dice la guia de matematicas i")

        assert subject is not None
        self.assertEqual(subject.codigos, ("606410101",))
        self.assertEqual(subject.nombre, "Matematicas I")

    def test_infer_subject_reads_guides_from_mixed_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            guides = root / "guides.jsonl"
            guides.write_text(
                '{"curso_academico":"2025-2026","codigo_asignatura":"606410101",'
                '"nombre_asignatura":"Matematicas I","titulacion_nombre":"Grado en Ingenieria Mecanica"}\n',
                encoding="utf-8",
            )
            manifest = root / "manifest.json"
            manifest.write_text(
                '{"kind":"semantic_corpus","sources":{"guides":[{"course":"2025-2026","output":"guides.jsonl"}]}}',
                encoding="utf-8",
            )

            with patch("rag_app.entity_filters.load_subject_candidates", return_value=[]):
                subject = infer_subject_from_question(
                    "que dice la guia de matematicas i",
                    academic_course="2025-2026",
                    manifest_path=manifest,
                )

        assert subject is not None
        self.assertEqual(subject.codigos, ("606410101",))

    def test_comparative_multi_year_question_does_not_apply_default_course_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(
                '{"kind":"semantic_corpus","sources":{"guides":[{"course":"2023-2024"},{"course":"2025-2026"}]}}',
                encoding="utf-8",
            )
            with patch("rag_app.entity_filters.load_subject_candidates", return_value=[]), patch(
                "rag_app.entity_filters.load_titulacion_names",
                return_value=[],
            ):
                plan = build_semantic_filter_plan(
                    question="compara la evaluacion de fisica i entre 2023-2024 y 2025-2026",
                    course=None,
                    codigo=None,
                    titulacion=None,
                    manifest_path=manifest,
                )

        self.assertNotIn("curso_academico", str(plan.where))


if __name__ == "__main__":
    unittest.main()
