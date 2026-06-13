from __future__ import annotations

# Pruebas de formateo de respuestas extractivas y publicas del RAG.

import unittest

from rag_app.answering import build_answer_from_retrieval, build_public_answer_from_retrieval
from rag_app.clarification import ClarificationOption, ClarificationRequest
from rag_app.llm import build_user_prompt
from rag_app.retrieval import RetrievalBundle, RetrievedContext
from rag_app.router import RouteDecision


class AnsweringTests(unittest.TestCase):
    def test_build_answer_from_semantic_bundle_adds_opening_summary(self) -> None:
        bundle = RetrievalBundle(
            question="que dice la guia sobre evaluacion continua en robotica",
            route=RouteDecision(
                route="semantic",
                confidence=0.9,
                reasons=["Predominan términos propios del contenido de las guías."],
                tabular_score=0,
                semantic_score=2,
            ),
            semantic_where={"curso_academico": "2025-2026"},
            semantic_filter_reasons=["Se aplicó el curso académico por defecto o inferido desde la pregunta."],
            tabular=[],
            semantic=[
                RetrievedContext(
                    source="semantic",
                    score=0.81,
                    title="606010312 - Robótica - Evaluación",
                    text="La evaluación continua de la asignatura se calculará mediante pruebas y prácticas.",
                    metadata={
                        "nombre_asignatura": "Robótica",
                        "seccion": "8.2 Evaluación",
                        "titulacion_nombre": "Grado en Ingeniería Informática",
                        "source_url": "https://example.test/robotica",
                    },
                    rows=[],
                )
            ],
        )

        answer = build_answer_from_retrieval(bundle)

        self.assertIn("He encontrado 1 fragmentos semánticos relevantes", answer)
        self.assertIn("Robótica", answer)
        self.assertIn("score=0.810", answer)

    def test_build_answer_from_tabular_bundle_formats_subject_rows(self) -> None:
        bundle = RetrievalBundle(
            question="cuantos creditos tiene mates en ingenieria informatica",
            route=RouteDecision(
                route="tabular",
                confidence=0.88,
                reasons=["Predominan términos de horarios, exámenes, calendario o conteos."],
                tabular_score=2,
                semantic_score=0,
            ),
            semantic_where={"curso_academico": "2025-2026"},
            semantic_filter_reasons=[],
            tabular=[
                RetrievedContext(
                    source="tabular",
                    score=1.0,
                    title="Asignaturas relacionadas",
                    text="",
                    metadata={},
                    rows=[
                        {
                            "codigo": "606210101",
                            "nombre": "Matemáticas I",
                            "curso": "1",
                            "creditos": 6.0,
                            "titulacion": "Grado en Ingeniería Informática",
                        }
                    ],
                )
            ],
            semantic=[],
        )

        answer = build_answer_from_retrieval(bundle)

        self.assertIn("606210101 - Matemáticas I", answer)
        self.assertIn("6.0 créditos", answer)
        self.assertIn("He encontrado 1 filas tabulares relevantes", answer)

    def test_clarification_bundle_asks_for_degree_instead_of_answering(self) -> None:
        clarification = ClarificationRequest(
            kind="ambiguous_subject",
            question="como se evalua mates i",
            message="He encontrado varias guias docentes para Matematicas I.",
            options=(
                ClarificationOption(
                    codigo_asignatura="606010101",
                    nombre_asignatura="Matematicas I",
                    titulacion_nombre="Grado en Ingenieria Informatica",
                    curso_academico="2025-2026",
                ),
                ClarificationOption(
                    codigo_asignatura="606410101",
                    nombre_asignatura="Matematicas I",
                    titulacion_nombre="Grado en Ingenieria Mecanica",
                    curso_academico="2025-2026",
                ),
            ),
        )
        bundle = RetrievalBundle(
            question="como se evalua mates i",
            route=RouteDecision(
                route="semantic",
                confidence=0.9,
                reasons=[],
                tabular_score=0,
                semantic_score=4,
            ),
            semantic_where=None,
            semantic_filter_reasons=[],
            tabular=[],
            semantic=[],
            clarification=clarification,
        )

        answer = build_answer_from_retrieval(bundle)
        prompt = build_user_prompt(bundle)

        self.assertIn("Necesito que elijas una de las siguientes titulaciones", answer)
        self.assertIn("Grado en Ingenieria Informatica", answer)
        self.assertIn("codigo 606010101", answer)
        self.assertNotIn("[A1]", answer)
        self.assertIn("No respondas aun a la pregunta academica", prompt)

    def test_public_answer_hides_internal_diagnostics_and_reports_partial_missing_context(self) -> None:
        bundle = RetrievalBundle(
            question="en que aula se da robotica y como se evalua",
            route=RouteDecision(
                route="hybrid",
                confidence=0.65,
                reasons=[],
                tabular_score=3,
                semantic_score=4,
            ),
            semantic_where={"curso_academico": "2025-2026"},
            semantic_filter_reasons=["debug"],
            tabular=[
                RetrievedContext(
                    source="tabular",
                    score=1.0,
                    title="Horarios encontrados",
                    text="",
                    metadata={},
                    rows=[
                        {
                            "codigo": "606010312",
                            "asignatura": "Robotica",
                            "titulacion": "Grado en Ingenieria Informatica",
                            "cuatrimestre": 1,
                            "dia_semana": "Lunes",
                            "hora_inicio": "10:00",
                            "hora_fin": "11:30",
                            "turno": "Turno 1",
                            "aula": "A1",
                        }
                    ],
                )
            ],
            semantic=[],
        )

        answer = build_public_answer_from_retrieval(bundle)

        self.assertIn("Horario y aula encontrados", answer)
        self.assertIn("A1", answer)
        self.assertIn("No encuentro información de la guía docente", answer)
        self.assertNotIn("Ruta elegida", answer)
        self.assertNotIn("Filtro semantico", answer)

    def test_public_schedule_answer_uses_compact_rows(self) -> None:
        bundle = RetrievalBundle(
            question="que horario tiene fundamentos de programacion",
            route=RouteDecision(
                route="tabular",
                confidence=0.9,
                reasons=[],
                tabular_score=4,
                semantic_score=0,
            ),
            semantic_where=None,
            semantic_filter_reasons=[],
            tabular=[
                RetrievedContext(
                    source="tabular",
                    score=1.0,
                    title="Horarios encontrados",
                    text="",
                    metadata={},
                    rows=[
                        {
                            "codigo": "606010104",
                            "asignatura": "Fundamentos de Programacion",
                            "titulacion": "Grado en Ingenieria Informatica",
                            "dia_semana": "Lunes",
                            "hora_inicio": "16:00",
                            "hora_fin": "17:30",
                            "turno": "Turno 2",
                            "aula": "IM2.8",
                        }
                    ],
                )
            ],
            semantic=[],
        )

        answer = build_public_answer_from_retrieval(bundle)

        self.assertIn("Fundamentos de Programacion: Lunes 16:00-17:30, Turno 2, aula IM2.8", answer)
        self.assertNotIn("606010104", answer)
        self.assertNotIn("Grado en Ingenieria Informatica", answer)

    def test_public_exam_answer_includes_more_than_eight_rows(self) -> None:
        rows = [
            {
                "codigo": f"60641010{index}",
                "asignatura": f"Asignatura {index}",
                "titulacion": "Grado en Ingenieria Mecanica",
                "convocatoria": "Febrero / Segunda convocatoria",
                "tipo_examen": "Final",
                "dia": index,
                "mes": 2,
                "hora": "10:00",
                "aula": "IM1",
            }
            for index in range(1, 11)
        ]
        bundle = RetrievalBundle(
            question="que examenes de febrero hay en primero del grado en ingenieria mecanica",
            route=RouteDecision(
                route="tabular",
                confidence=0.9,
                reasons=[],
                tabular_score=5,
                semantic_score=0,
            ),
            semantic_where=None,
            semantic_filter_reasons=[],
            tabular=[
                RetrievedContext(
                    source="tabular",
                    score=1.0,
                    title="Examenes encontrados",
                    text="",
                    metadata={},
                    rows=rows,
                )
            ],
            semantic=[],
        )

        answer = build_public_answer_from_retrieval(bundle)

        self.assertIn("Asignatura 1", answer)
        self.assertIn("Asignatura 9", answer)
        self.assertIn("Asignatura 10", answer)

    def test_public_semantic_answer_labels_normativa(self) -> None:
        bundle = RetrievalBundle(
            question="cual es la normativa de evaluacion",
            route=RouteDecision(route="semantic", confidence=0.9, reasons=[], tabular_score=0, semantic_score=3),
            semantic_where={"document_type": "normativa"},
            semantic_filter_reasons=[],
            tabular=[],
            semantic=[
                RetrievedContext(
                    source="semantic",
                    score=0.9,
                    title="Normativa de evaluacion - Contenido",
                    text="La normativa regula los sistemas de evaluacion.",
                    metadata={
                        "document_type": "normativa",
                        "title": "Normativa de evaluacion",
                        "seccion": "Contenido",
                        "source_url": "https://example.test/evaluacion.pdf",
                    },
                    rows=[],
                )
            ],
        )

        answer = build_public_answer_from_retrieval(bundle)

        self.assertIn("Normativa encontrada", answer)
        self.assertNotIn("guía docente encontrada", answer)

    def test_public_missing_deadline_context_uses_deadline_message(self) -> None:
        bundle = RetrievalBundle(
            question="que plazo tengo para matricula",
            route=RouteDecision(route="semantic", confidence=0.9, reasons=[], tabular_score=0, semantic_score=3),
            semantic_where={"document_type": "plazo_interes"},
            semantic_filter_reasons=[],
            tabular=[],
            semantic=[],
        )

        answer = build_public_answer_from_retrieval(bundle)

        self.assertIn("No encuentro plazos de interés suficientes", answer)


if __name__ == "__main__":
    unittest.main()
