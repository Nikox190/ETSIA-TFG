from __future__ import annotations

# Pruebas de filtros semanticos para normativa y plazos documentales.

import tempfile
import unittest
from pathlib import Path

from rag_app.query_filters import build_semantic_filter_plan


class QueryFiltersSemanticDocumentsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.manifest = Path(self.tmp.name) / "manifest.json"
        self.manifest.write_text('{"kind":"semantic_corpus","sources":{"guides":[]}}', encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_normativa_query_filters_document_type_without_clarification(self) -> None:
        plan = build_semantic_filter_plan(
            question="Cual es la normativa de evaluacion?",
            course=None,
            codigo=None,
            titulacion=None,
            manifest_path=self.manifest,
        )

        self.assertEqual(plan.where, {"document_type": "normativa"})
        self.assertIsNone(plan.clarification)

    def test_deadline_query_filters_document_type_and_explicit_course(self) -> None:
        plan = build_semantic_filter_plan(
            question="Que plazo tengo para matricula en 2025-2026?",
            course=None,
            codigo=None,
            titulacion=None,
            manifest_path=self.manifest,
        )

        self.assertEqual(
            plan.where,
            {"$and": [{"document_type": "plazo_interes"}, {"curso_academico": "2025-2026"}]},
        )
        self.assertIsNone(plan.clarification)

    def test_deadline_query_without_word_plazo_filters_deadlines_not_normativa(self) -> None:
        plan = build_semantic_filter_plan(
            question="En 2025-2026, cuando puede solicitarse la convocatoria ordinaria III en grado?",
            course=None,
            codigo=None,
            titulacion=None,
            manifest_path=self.manifest,
        )

        self.assertEqual(
            plan.where,
            {"$and": [{"document_type": "plazo_interes"}, {"curso_academico": "2025-2026"}]},
        )
        self.assertIsNone(plan.clarification)

    def test_deadline_procedure_queries_filter_plazos_interes(self) -> None:
        questions = [
            "Como formalizan la matricula los estudiantes de movilidad y que documentacion aportan?",
            "Cuando puede solicitarse cambio de grupo?",
            "Cual es el plazo para abandonar un doble grado?",
            "Que plazos tiene el tribunal de compensacion?",
            "Que plazos tiene la matricula extraordinaria o ano de gracia?",
            "En que casos la anulacion de matricula permite devolucion?",
        ]

        for question in questions:
            with self.subTest(question=question):
                plan = build_semantic_filter_plan(
                    question=question,
                    course=None,
                    codigo=None,
                    titulacion=None,
                    manifest_path=self.manifest,
                )
                self.assertIn({"document_type": "plazo_interes"}, plan.where.get("$and", [plan.where]))
                self.assertIsNone(plan.clarification)

    def test_procedural_tfg_tfm_deadline_filters_plazos_interes(self) -> None:
        plan = build_semantic_filter_plan(
            question="Cuando puede matricularse el Trabajo Fin de Grado en ampliacion de matricula y con que condicion?",
            course=None,
            codigo=None,
            titulacion=None,
            manifest_path=self.manifest,
        )

        self.assertIn({"document_type": "plazo_interes"}, plan.where.get("$and", [plan.where]))
        self.assertIsNone(plan.clarification)

    def test_tabular_tfe_calendar_query_is_not_plazos_interes_filter(self) -> None:
        plan = build_semantic_filter_plan(
            question="Que plazos de tfe hay este curso?",
            course=None,
            codigo=None,
            titulacion=None,
            manifest_path=self.manifest,
        )

        self.assertNotEqual(plan.where, {"document_type": "plazo_interes"})

    def test_explicit_guide_query_filters_guides(self) -> None:
        plan = build_semantic_filter_plan(
            question="Que dice la guia docente de Matematicas I sobre evaluacion?",
            course=None,
            codigo=None,
            titulacion=None,
            manifest_path=self.manifest,
        )

        self.assertIn("document_type", str(plan.where))

    def test_tfg_query_filters_normativa(self) -> None:
        plan = build_semantic_filter_plan(
            question="Dame informacion sobre TFG",
            course=None,
            codigo=None,
            titulacion=None,
            manifest_path=self.manifest,
        )

        self.assertEqual(plan.where, {"document_type": "normativa"})

    def test_institutional_policy_query_filters_normativa_without_course(self) -> None:
        plan = build_semantic_filter_plan(
            question="Como se compone la Junta de Centro de la ETSI?",
            course=None,
            codigo=None,
            titulacion=None,
            manifest_path=self.manifest,
        )

        self.assertEqual(plan.where, {"document_type": "normativa"})
        self.assertIsNone(plan.clarification)

    def test_guide_procedure_query_filters_normativa_not_guides(self) -> None:
        plan = build_semantic_filter_plan(
            question="Que informacion minima debe contener una guia docente sobre evaluacion?",
            course=None,
            codigo=None,
            titulacion=None,
            manifest_path=self.manifest,
        )

        self.assertEqual(plan.where, {"document_type": "normativa"})
        self.assertIsNone(plan.clarification)


if __name__ == "__main__":
    unittest.main()
