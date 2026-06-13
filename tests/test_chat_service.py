from __future__ import annotations

# Pruebas del servicio de chat: filtros, perfil, aclaraciones, LLM y fallback.

import unittest
from dataclasses import replace
from pathlib import Path

from rag_app.chat_service import ChatRequest, RagChatService
from rag_app.clarification import ClarificationOption, ClarificationRequest
from rag_app.query_filters import SemanticFilterPlan
from rag_app.retrieval import RetrievalBundle, RetrievedContext
from rag_app.router import RouteDecision


class _FakeRetriever:
    def __init__(self, bundle: RetrievalBundle) -> None:
        self.bundle = bundle
        self.calls = []

    def retrieve(self, question: str, **kwargs):
        self.calls.append((question, kwargs))
        return replace(
            self.bundle,
            user_profile=kwargs.get("user_profile"),
        )


class _FakeLLMSuccess:
    def generate_answer(self, bundle: RetrievalBundle, *, max_context_chars: int = 7000) -> str:
        return "Respuesta redactada por el LLM [S1]."


class _FakeLLMTabular:
    def generate_answer(self, bundle: RetrievalBundle, *, max_context_chars: int = 7000) -> str:
        return (
            "En febrero tienes examenes en primera y segunda convocatoria.\n\n"
            "Primera convocatoria: Matematicas I: 16/1 a las 10:00.\n"
            "Segunda convocatoria: Fisica I: 13/2 a las 10:00."
        )


class _FakeLLMPolicyOmission:
    def generate_answer(self, bundle: RetrievalBundle, *, max_context_chars: int = 7000) -> str:
        return "Las practicas se reconocen por horas y no cuentan para la nota media."


class _FakeLLMDeadlineOmission:
    def generate_answer(self, bundle: RetrievalBundle, *, max_context_chars: int = 7000) -> str:
        return "La convocatoria depende del calendario de la ETSI."


class _FakeLLMFailure:
    def generate_answer(self, bundle: RetrievalBundle, *, max_context_chars: int = 7000) -> str:
        raise RuntimeError("Ollama no esta disponible.")


class _UnexpectedLLM:
    def generate_answer(self, bundle: RetrievalBundle, *, max_context_chars: int = 7000) -> str:
        raise AssertionError("No se debe llamar al LLM en este flujo.")


def _filter_plan(*_args) -> SemanticFilterPlan:
    return SemanticFilterPlan(
        where={"curso_academico": "2025-2026"},
        reasons=["Se aplico el curso academico por defecto o inferido desde la pregunta."],
    )


def _clarifying_filter_plan(*_args) -> SemanticFilterPlan:
    return SemanticFilterPlan(
        where={"curso_academico": "2025-2026"},
        reasons=[],
        clarification=ClarificationRequest(
            kind="ambiguous_subject",
            question="que dice la guia de botanica forestal dendrologia sobre practicas",
            message="Elige titulacion.",
            options=(
                ClarificationOption(
                    codigo_asignatura="909020207",
                    nombre_asignatura="Botanica Forestal. Dendrologia",
                    titulacion_nombre="Doble Grado en Ciencias Ambientales e Ingenieria Forestal y del Medio Natural",
                    curso_academico="2025-2026",
                ),
                ClarificationOption(
                    codigo_asignatura="606510202",
                    nombre_asignatura="Botanica Forestal. Dendrologia",
                    titulacion_nombre="Grado en Ingenieria Forestal y del Medio Natural",
                    curso_academico="2025-2026",
                ),
            ),
        ),
    )


def _bundle() -> RetrievalBundle:
    return RetrievalBundle(
        question="que dice la guia sobre evaluacion en robotica",
        route=RouteDecision(
            route="semantic",
            confidence=0.91,
            reasons=["Predominan terminos propios del contenido de las guias."],
            tabular_score=0,
            semantic_score=3,
        ),
        semantic_where={"curso_academico": "2025-2026"},
        semantic_filter_reasons=["Se aplico el curso academico por defecto o inferido desde la pregunta."],
        tabular=[],
        semantic=[
            RetrievedContext(
                source="semantic",
                score=0.87,
                title="606010312 - Robotica - Evaluacion",
                text="La evaluacion continua se basa en practicas y pruebas de seguimiento.",
                metadata={
                    "nombre_asignatura": "Robotica",
                    "seccion": "Evaluacion",
                    "titulacion_nombre": "Grado en Ingenieria Informatica",
                    "source_url": "https://example.test/robotica",
                },
                rows=[],
            )
        ],
    )


def _tabular_exam_bundle() -> RetrievalBundle:
    return RetrievalBundle(
        question="que examenes de febrero hay en primero del grado en ingenieria mecanica",
        route=RouteDecision(
            route="tabular",
            confidence=0.9,
            reasons=["La pregunta pide un listado o conteo de entidades tabulares."],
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
                rows=[
                    {
                        "codigo": "606410101",
                        "asignatura": "Matematicas I",
                        "curso": "1",
                        "titulacion": "Grado en Ingenieria Mecanica",
                        "convocatoria": "Febrero / Primera convocatoria",
                        "tipo_examen": "Final",
                        "dia": 16,
                        "mes": 1,
                        "hora": "10:00",
                        "aula": "IM2.1,2.2,2.3",
                    },
                    {
                        "codigo": "606410102",
                        "asignatura": "Fisica I",
                        "curso": "1",
                        "titulacion": "Grado en Ingenieria Mecanica",
                        "convocatoria": "Febrero / Segunda convocatoria",
                        "tipo_examen": "Final",
                        "dia": 13,
                        "mes": 2,
                        "hora": "10:00",
                        "aula": "IM2.1,2.2",
                    },
                ],
            )
        ],
        semantic=[],
    )


class RagChatServiceTests(unittest.TestCase):
    def test_basic_question_is_answered_without_retrieval_or_llm(self) -> None:
        retriever = _FakeRetriever(_bundle())
        service = RagChatService(
            retriever=retriever,
            manifest_path=Path("data/guias_docentes/manifest.json"),
            llm_client=_UnexpectedLLM(),
            filter_planner=_filter_plan,
        )

        response = service.answer(ChatRequest(question="Que eres tu?", use_llm=True))

        self.assertIn("asistente académico", response.answer)
        self.assertIn("ETSI", response.answer)
        self.assertEqual(retriever.calls, [])
        self.assertIsNone(response.llm_result)

    def test_answer_without_llm_returns_extractiva_and_passes_filters_to_retriever(self) -> None:
        retriever = _FakeRetriever(_bundle())
        service = RagChatService(
            retriever=retriever,
            manifest_path=Path("data/guias_docentes/manifest.json"),
            filter_planner=_filter_plan,
        )

        response = service.answer(ChatRequest(question=" que dice la guia sobre evaluacion en robotica "))

        self.assertIn("Respuesta provisional", response.answer)
        self.assertIsNone(response.llm_result)
        self.assertEqual(response.question, "que dice la guia sobre evaluacion en robotica")
        self.assertEqual(retriever.calls[0][0], "que dice la guia sobre evaluacion en robotica")
        self.assertEqual(retriever.calls[0][1]["semantic_where"], {"curso_academico": "2025-2026"})

    def test_answer_with_llm_returns_model_text(self) -> None:
        service = RagChatService(
            retriever=_FakeRetriever(_bundle()),
            manifest_path=Path("data/guias_docentes/manifest.json"),
            llm_client=_FakeLLMSuccess(),
            filter_planner=_filter_plan,
        )

        response = service.answer(ChatRequest(question="que dice la guia sobre evaluacion en robotica", use_llm=True))

        self.assertEqual(response.answer, "Respuesta redactada por el LLM.")
        self.assertIsNotNone(response.llm_result)
        self.assertFalse(response.used_fallback)

    def test_tabular_answer_with_llm_enabled_uses_model_answer(self) -> None:
        service = RagChatService(
            retriever=_FakeRetriever(_tabular_exam_bundle()),
            manifest_path=Path("data/guias_docentes/manifest.json"),
            llm_client=_FakeLLMTabular(),
            filter_planner=_filter_plan,
        )

        response = service.answer(
            ChatRequest(
                question="que examenes de febrero hay en primero del grado en ingenieria mecanica",
                use_llm=True,
            )
        )

        self.assertIsNotNone(response.llm_result)
        self.assertFalse(response.used_fallback)
        self.assertIn("Primera convocatoria", response.answer)
        self.assertIn("Segunda convocatoria", response.answer)

    def test_answer_with_llm_failure_keeps_fallback_contract(self) -> None:
        service = RagChatService(
            retriever=_FakeRetriever(_bundle()),
            manifest_path=Path("data/guias_docentes/manifest.json"),
            llm_client=_FakeLLMFailure(),
            filter_planner=_filter_plan,
        )

        response = service.answer(ChatRequest(question="que dice la guia sobre evaluacion en robotica", use_llm=True))

        self.assertEqual(response.answer, response.fallback_answer)
        self.assertTrue(response.used_fallback)
        self.assertIn("Ollama", response.failure_reason or "")
        self.assertNotIn("Ruta elegida", response.answer)
        self.assertNotIn("Filtro semantico", response.answer)

    def test_empty_question_is_rejected_before_retrieval(self) -> None:
        service = RagChatService(
            retriever=_FakeRetriever(_bundle()),
            manifest_path=Path("data/guias_docentes/manifest.json"),
            filter_planner=_filter_plan,
        )

        with self.assertRaises(ValueError):
            service.answer(ChatRequest(question="   "))

    def test_profile_degree_is_forwarded_as_strong_filter_and_year_prioritizes_context(self) -> None:
        bundle = _bundle()
        bundle.semantic[0].metadata["curso_bloque"] = "Segundo curso"
        bundle.semantic.append(
            RetrievedContext(
                source="semantic",
                score=0.75,
                title="606010399 - Robotica avanzada - Practicas",
                text="Contenido de tercer curso.",
                metadata={
                    "nombre_asignatura": "Robotica avanzada",
                    "seccion": "Practicas",
                    "titulacion_nombre": "Grado en Ingenieria Informatica",
                    "curso_bloque": "Tercer curso",
                },
                rows=[],
            )
        )
        retriever = _FakeRetriever(bundle)
        service = RagChatService(
            retriever=retriever,
            manifest_path=Path("data/guias_docentes/manifest.json"),
            filter_planner=_filter_plan,
        )

        response = service.answer(
            ChatRequest(
                question="que practicas hay",
                degree="Grado en Ingenieria Informatica",
                degree_year="3",
            )
        )

        call_kwargs = retriever.calls[0][1]
        self.assertEqual(call_kwargs["tabular_titulacion"], "Grado en Ingenieria Informatica")
        self.assertEqual(call_kwargs["preferred_course_level"], "3")
        self.assertEqual(response.profile_applied["degree"], "Grado en Ingenieria Informatica")
        self.assertEqual(response.bundle.semantic[0].metadata["curso_bloque"], "Tercer curso")

    def test_pending_clarification_selection_reuses_original_question_and_selected_degree(self) -> None:
        pending = _clarifying_filter_plan().clarification
        assert pending is not None
        retriever = _FakeRetriever(_bundle())
        filter_calls = []

        def filter_plan(question, course, codigo, titulacion, manifest_path):
            filter_calls.append((question, codigo, titulacion))
            return SemanticFilterPlan(
                where={"codigo_asignatura": codigo, "titulacion_nombre": titulacion},
                reasons=[],
            )

        service = RagChatService(
            retriever=retriever,
            manifest_path=Path("data/guias_docentes/manifest.json"),
            filter_planner=filter_plan,
        )

        response = service.answer(
            ChatRequest(
                question="Grado en Ingenieria Forestal y del Medio Natural",
                pending_clarification=pending,
                conversation_history=(
                    {"role": "user", "content": pending.question},
                    {"role": "assistant", "content": pending.message},
                ),
            )
        )

        self.assertEqual(response.question, pending.question)
        self.assertEqual(filter_calls[0][0], pending.question)
        self.assertEqual(filter_calls[0][1], "606510202")
        self.assertEqual(filter_calls[0][2], "Grado en Ingenieria Forestal y del Medio Natural")
        self.assertIsNone(response.bundle.clarification)
        self.assertEqual(retriever.calls[0][0], pending.question)
        self.assertEqual(response.bundle.conversation_history[0]["role"], "user")

    def test_clarification_response_with_llm_enabled_is_deterministic_and_lists_options(self) -> None:
        clarification = _clarifying_filter_plan().clarification
        assert clarification is not None
        bundle = replace(
            _bundle(),
            semantic=[],
            clarification=clarification,
        )
        service = RagChatService(
            retriever=_FakeRetriever(bundle),
            manifest_path=Path("data/guias_docentes/manifest.json"),
            llm_client=_UnexpectedLLM(),
            filter_planner=_clarifying_filter_plan,
        )

        response = service.answer(
            ChatRequest(
                question="en que aula se da prevencion de riesgos laborales y como se evalua",
                use_llm=True,
            )
        )

        self.assertIsNone(response.llm_result)
        self.assertIn("Necesito que elijas una de las siguientes titulaciones", response.answer)
        self.assertIn("Doble Grado en Ciencias Ambientales", response.answer)
        self.assertIn("codigo 909020207", response.answer)
        self.assertIn("codigo 606510202", response.answer)
        self.assertNotIn("[A1]", response.answer)

    def test_policy_answer_completion_restores_required_normative_details(self) -> None:
        bundle = RetrievalBundle(
            question="Como se reconocen las practicas externas en empresas en los estudios de Grado de la ETSI?",
            route=RouteDecision(
                route="semantic",
                confidence=0.9,
                reasons=["La pregunta pide normativa o procedimiento documental."],
                tabular_score=0,
                semantic_score=8,
            ),
            semantic_where={"document_type": "normativa"},
            semantic_filter_reasons=[],
            tabular=[],
            semantic=[
                RetrievedContext(
                    source="semantic",
                    score=1.0,
                    title="Programa de Practicas Externas en Empresas",
                    text=(
                        "Datos: ECTS: Hasta 6. Se reconocera un credito por cada 25 horas. "
                        "No se contemplaran periodos de practicas inferiores a 15 dias. "
                        "Los creditos se incorporaran con la calificacion de apto y no se tendran "
                        "en cuenta en el calculo de la nota media. El estudiante debe tener aprobado "
                        "al menos el 50% de los creditos de la Titulacion."
                    ),
                    metadata={"document_type": "normativa", "title": "Programa de Practicas Externas en Empresas"},
                    rows=[],
                )
            ],
        )
        service = RagChatService(
            retriever=_FakeRetriever(bundle),
            manifest_path=Path("data/guias_docentes/manifest.json"),
            llm_client=_FakeLLMPolicyOmission(),
            filter_planner=lambda *_args: SemanticFilterPlan(where={"document_type": "normativa"}, reasons=[]),
        )

        response = service.answer(ChatRequest(question=bundle.question, use_llm=True))

        self.assertFalse(response.used_fallback)
        self.assertIn("6 ECTS", response.answer)
        self.assertIn("25 horas", response.answer)
        self.assertIn("15 dias", response.answer)
        self.assertIn("calificacion de apto", response.answer)
        self.assertIn("50%", response.answer)

    def test_deadline_answer_completion_restores_exact_dates(self) -> None:
        bundle = RetrievalBundle(
            question="En 2025-2026, cuales son los plazos de solicitud del tribunal de compensacion para la convocatoria de mayo de 2026?",
            route=RouteDecision(
                route="semantic",
                confidence=0.9,
                reasons=["La pregunta pide plazos de interes."],
                tabular_score=0,
                semantic_score=6,
            ),
            semantic_where={"document_type": "plazo_interes"},
            semantic_filter_reasons=[],
            tabular=[],
            semantic=[
                RetrievedContext(
                    source="semantic",
                    score=1.0,
                    title="Curso 2025-2026 - PLAZOS DE SOLICITUD",
                    text=(
                        "CONVOCATORIA DE MAYO - 2026. Despues del cierre de la Convocatoria Ordinaria I/C1 "
                        "de GRADO, plazo de solicitud: Del 3 al 23 de febrero de 2026. Despues del cierre de "
                        "la Convocatoria Ordinaria II/C1 de GRADO, plazo de solicitud: Del 2 al 20 de marzo "
                        "de 2026. Despues del cierre de la Convocatoria Ordinaria I/C1 de MASTER, plazo de "
                        "solicitud: Del 23 de marzo al 1 de abril y del 6 al 14 de abril de 2026."
                    ),
                    metadata={"document_type": "plazo_interes", "title": "Curso 2025-2026"},
                    rows=[],
                )
            ],
        )
        service = RagChatService(
            retriever=_FakeRetriever(bundle),
            manifest_path=Path("data/guias_docentes/manifest.json"),
            llm_client=_FakeLLMDeadlineOmission(),
            filter_planner=lambda *_args: SemanticFilterPlan(where={"document_type": "plazo_interes"}, reasons=[]),
        )

        response = service.answer(ChatRequest(question=bundle.question, use_llm=True))

        self.assertFalse(response.used_fallback)
        self.assertIn("3 al 23 de febrero de 2026", response.answer)
        self.assertIn("2 al 20 de marzo de 2026", response.answer)
        self.assertIn("23 de marzo al 1 de abril", response.answer)
        self.assertIn("6 al 14 de abril de 2026", response.answer)


if __name__ == "__main__":
    unittest.main()
