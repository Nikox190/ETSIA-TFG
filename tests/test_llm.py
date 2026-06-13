from __future__ import annotations

# Pruebas de prompt, saneado y validacion de respuestas LLM.

import unittest
from dataclasses import replace

from rag_app.llm import answer_with_local_llm, build_context_block, build_user_prompt
from rag_app.retrieval import RetrievalBundle, RetrievedContext
from rag_app.router import RouteDecision


class _FakeLLMSuccess:
    def generate_answer(self, bundle: RetrievalBundle, *, max_context_chars: int = 7000) -> str:
        return "Respuesta final con citas [S1] [T1]."


class _FakeLLMFailure:
    def generate_answer(self, bundle: RetrievalBundle, *, max_context_chars: int = 7000) -> str:
        raise RuntimeError("No se pudo contactar con el runtime local.")


class _FakeLLMText:
    def __init__(self, text: str) -> None:
        self.text = text

    def generate_answer(self, bundle: RetrievalBundle, *, max_context_chars: int = 7000) -> str:
        return self.text


class LLMTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bundle = RetrievalBundle(
            question="que dice la guia sobre evaluacion en robotica",
            route=RouteDecision(
                route="hybrid",
                confidence=0.82,
                reasons=["Senales mixtas de datos estructurados y guia docente."],
                tabular_score=1,
                semantic_score=2,
            ),
            semantic_where={"curso_academico": "2025-2026"},
            semantic_filter_reasons=["Se aplico el curso academico actual por defecto."],
            tabular=[
                RetrievedContext(
                    source="tabular",
                    score=1.0,
                    title="Asignaturas relacionadas",
                    text="",
                    metadata={},
                    rows=[
                        {
                            "codigo": "606010312",
                            "nombre": "Robotica",
                            "creditos": 6.0,
                            "titulacion": "Grado en Ingenieria Informatica",
                        }
                    ],
                )
            ],
            semantic=[
                RetrievedContext(
                    source="semantic",
                    score=0.85,
                    title="606010312 - Robotica - Evaluacion",
                    text="La evaluacion continua se basara en practicas y pruebas de seguimiento.",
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

    def test_build_user_prompt_includes_labeled_context(self) -> None:
        prompt = build_user_prompt(self.bundle, max_context_chars=4000)

        self.assertIn("Pregunta del usuario: que dice la guia sobre evaluacion en robotica", prompt)
        self.assertIn("Ruta decidida por el sistema: hybrid", prompt)
        self.assertIn("[T1] Asignaturas relacionadas", prompt)
        self.assertIn("[S1] Robotica | Evaluacion | Grado en Ingenieria Informatica", prompt)
        self.assertIn("https://example.test/robotica", prompt)
        self.assertIn("Si la pregunta pide un listado tabular", prompt)

    def test_build_user_prompt_includes_session_history_when_available(self) -> None:
        bundle = replace(
            self.bundle,
            conversation_history=(
                {"role": "user", "content": "que dice la guia de robotica"},
                {"role": "assistant", "content": "Necesito que elijas una titulacion."},
            ),
        )

        prompt = build_user_prompt(bundle, max_context_chars=4000)

        self.assertIn("Historial reciente de esta sesion", prompt)
        self.assertIn("Usuario: que dice la guia de robotica", prompt)

    def test_build_context_block_truncates_when_needed(self) -> None:
        block = build_context_block(self.bundle, max_chars=40)

        self.assertIn("[contexto recortado]", block)

    def test_build_context_block_includes_twenty_tabular_rows_for_lists(self) -> None:
        bundle = RetrievalBundle(
            question="que asignaturas hay",
            route=RouteDecision(
                route="tabular",
                confidence=0.9,
                reasons=[],
                tabular_score=3,
                semantic_score=0,
            ),
            semantic_where=None,
            semantic_filter_reasons=[],
            tabular=[
                RetrievedContext(
                    source="tabular",
                    score=1.0,
                    title="Asignaturas encontradas",
                    text="",
                    metadata={},
                    rows=[{"codigo": f"SUBJ{i:02d}", "nombre": f"Asignatura {i:02d}"} for i in range(1, 23)],
                )
            ],
            semantic=[],
        )

        block = build_context_block(bundle, max_chars=10000)

        self.assertIn("SUBJ20", block)
        self.assertNotIn("SUBJ21", block)
        self.assertIn("hay 2 filas tabulares adicionales", block)

    def test_build_context_block_formats_exam_dates_explicitly(self) -> None:
        bundle = RetrievalBundle(
            question="que examenes de febrero hay",
            route=RouteDecision(
                route="tabular",
                confidence=0.9,
                reasons=[],
                tabular_score=3,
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
                            "codigo": "606410103",
                            "asignatura": "Fundamentos de Informatica",
                            "convocatoria": "Febrero / Primera convocatoria",
                            "dia": 8,
                            "mes": 1,
                            "hora": "10:00",
                        }
                    ],
                )
            ],
            semantic=[],
        )

        block = build_context_block(bundle, max_chars=4000)

        self.assertIn("Total de filas recuperadas en este bloque: 1", block)
        self.assertIn("Debes incluir 1 examenes", block)
        self.assertIn("fecha: 8/1", block)
        self.assertIn("no con el nombre de la convocatoria", block)

    def test_schedule_prompt_does_not_use_exam_guidance(self) -> None:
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
                            "asignatura": "Fundamentos de Programacion",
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

        prompt = build_user_prompt(bundle, max_context_chars=4000)

        self.assertIn("tipo_dato: horario de clase", prompt)
        self.assertIn("no examenes", prompt)
        self.assertIn("No uses encabezados de convocatoria para horarios", prompt)
        self.assertNotIn("Formato obligatorio para listados de examenes", prompt)

    def test_answer_with_local_llm_returns_model_answer_when_available(self) -> None:
        result = answer_with_local_llm(
            self.bundle,
            client=_FakeLLMSuccess(),
            max_context_chars=4000,
            fallback_text="fallback",
            provider_name="ollama",
            model_name="qwen2.5:7b",
        )

        self.assertEqual("Respuesta final con citas.", result.text)
        self.assertFalse(result.used_fallback)

    def test_answer_with_local_llm_strips_context_preamble(self) -> None:
        result = answer_with_local_llm(
            self.bundle,
            client=_FakeLLMText("En el contexto proporcionado, la evaluacion se basa en practicas."),
            max_context_chars=4000,
            fallback_text="fallback",
            provider_name="ollama",
            model_name="qwen2.5:7b",
        )

        self.assertEqual("La evaluacion se basa en practicas.", result.text)
        self.assertFalse(result.used_fallback)

    def test_answer_with_local_llm_falls_back_when_internal_references_remain(self) -> None:
        result = answer_with_local_llm(
            self.bundle,
            client=_FakeLLMText("La respuesta aparece en los bloques recuperados de la guia."),
            max_context_chars=4000,
            fallback_text="fallback limpio",
            provider_name="ollama",
            model_name="qwen2.5:7b",
        )

        self.assertEqual("fallback limpio", result.text)
        self.assertTrue(result.used_fallback)
        self.assertIn("detalles internos", result.failure_reason or "")

    def test_answer_with_local_llm_falls_back_cleanly(self) -> None:
        result = answer_with_local_llm(
            self.bundle,
            client=_FakeLLMFailure(),
            max_context_chars=4000,
            fallback_text="fallback",
            provider_name="ollama",
            model_name="qwen2.5:7b",
        )

        self.assertEqual("fallback", result.text)
        self.assertTrue(result.used_fallback)
        self.assertIn("runtime local", result.failure_reason or "")

    def test_answer_with_local_llm_keeps_model_answer_when_exam_rows_are_omitted(self) -> None:
        bundle = RetrievalBundle(
            question="que examenes de febrero hay",
            route=RouteDecision(
                route="tabular",
                confidence=0.9,
                reasons=[],
                tabular_score=3,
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
                        {"asignatura": "Matematicas I", "dia": 16, "mes": 1},
                        {"asignatura": "Fisica I", "dia": 20, "mes": 1},
                    ],
                )
            ],
            semantic=[],
        )

        result = answer_with_local_llm(
            bundle,
            client=_FakeLLMText("Matematicas I: 16/1 a las 10:00."),
            max_context_chars=4000,
            fallback_text="fallback bonito",
            provider_name="ollama",
            model_name="qwen2.5:7b",
        )

        self.assertEqual("Matematicas I: 16/1 a las 10:00.", result.text)
        self.assertFalse(result.used_fallback)
        self.assertIsNone(result.failure_reason)

    def test_answer_with_local_llm_accepts_complete_exam_rows(self) -> None:
        bundle = RetrievalBundle(
            question="que examenes de febrero hay",
            route=RouteDecision(
                route="tabular",
                confidence=0.9,
                reasons=[],
                tabular_score=3,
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
                        {"asignatura": "Matematicas I", "dia": 16, "mes": 1},
                        {"asignatura": "Fisica I", "dia": 20, "mes": 1},
                    ],
                )
            ],
            semantic=[],
        )

        result = answer_with_local_llm(
            bundle,
            client=_FakeLLMText("Matematicas I: 16/1. Fisica I: 20/1."),
            max_context_chars=4000,
            fallback_text="fallback",
            provider_name="ollama",
            model_name="qwen2.5:7b",
        )

        self.assertEqual("Matematicas I: 16/1. Fisica I: 20/1.", result.text)
        self.assertFalse(result.used_fallback)

    def test_answer_with_local_llm_keeps_model_answer_when_schedule_is_called_convocation(self) -> None:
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
                            "asignatura": "Fundamentos de Programacion",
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

        result = answer_with_local_llm(
            bundle,
            client=_FakeLLMText("Convocatoria de curso academico: Fundamentos de Programacion lunes 16:00."),
            max_context_chars=4000,
            fallback_text="fallback horario",
            provider_name="ollama",
            model_name="qwen2.5:7b",
        )

        self.assertEqual("Convocatoria de curso academico: Fundamentos de Programacion lunes 16:00.", result.text)
        self.assertFalse(result.used_fallback)
        self.assertIsNone(result.failure_reason)

    def test_answer_with_local_llm_keeps_model_answer_when_schedule_rows_are_omitted(self) -> None:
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
                            "asignatura": "Fundamentos de Programacion",
                            "dia_semana": "Jueves",
                            "hora_inicio": "10:00",
                            "hora_fin": "11:30",
                            "turno": "Turno 1",
                            "aula": "IM2.8",
                        },
                        {
                            "asignatura": "Fundamentos de Programacion",
                            "dia_semana": "Jueves",
                            "hora_inicio": "10:00",
                            "hora_fin": "11:30",
                            "turno": "Ingles",
                            "aula": "G2.8",
                        },
                    ],
                )
            ],
            semantic=[],
        )

        result = answer_with_local_llm(
            bundle,
            client=_FakeLLMText(
                "Jueves: 10:00-11:30, Turno 1, aula IM2.8.\n"
                "Viernes: 10:00-11:30, Turno Ingles, aula G2.8."
            ),
            max_context_chars=4000,
            fallback_text="fallback horario completo",
            provider_name="ollama",
            model_name="qwen2.5:7b",
        )

        self.assertEqual(
            "Jueves: 10:00-11:30, Turno 1, aula IM2.8.\n"
            "Viernes: 10:00-11:30, Turno Ingles, aula G2.8.",
            result.text,
        )
        self.assertFalse(result.used_fallback)
        self.assertIsNone(result.failure_reason)


if __name__ == "__main__":
    unittest.main()
