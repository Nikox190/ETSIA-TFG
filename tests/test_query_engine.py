from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rag_app.academic_course_comparison import UNSUPPORTED_COMPARISON_MESSAGE
from rag_app.query_engine import AcademicQueryEngine, EngineRequest
from rag_app.query_engine.coverage import CoverageVerifier
from rag_app.query_engine.final_answer import FinalAnswerGenerator
from rag_app.query_engine.models import CoverageReport, Evidence, PlanStep, QueryPlan, StepExecution, ToolResult
from rag_app.query_engine.planner import QueryPlanner
from rag_app.query_engine.synthesizer import AnswerSynthesizer, _sanitize_user_visible_answer
from rag_app.query_engine.tools import ToolContext, ToolRegistry, _compare_results, _professor_tool, _semantic_tool, _tabular_tool, _unsupported_comparison, _verify_coverage_tool
from rag_app.tabular import TabularResult
from rag_app.query_engine.validator import PlanValidationError, PlanValidator
from rag_app.text_utils import normalize_text


def _registry() -> ToolRegistry:
    registry = ToolRegistry()

    def static(inputs, context: ToolContext) -> ToolResult:
        return ToolResult(
            tool="answer_static_app_info",
            status="ok",
            summary="static",
            evidence=[Evidence(kind="system", title="app", text="Soy un asistente academico.")],
            coverage="complete",
        )

    def resolve(inputs, context: ToolContext) -> ToolResult:
        normalized = normalize_text(context.question)
        catalog = [
            {"codigo": "606410101", "nombre": "Matematicas I", "titulacion_nombre": "Grado en Ingenieria Mecanica"},
            {"codigo": "606010101", "nombre": "Fundamentos de Programacion", "titulacion_nombre": "Grado en Ingenieria Informatica"},
            {"codigo": "606010202", "nombre": "Bases de Datos", "titulacion_nombre": "Grado en Ingenieria Informatica"},
            {"codigo": "606010208", "nombre": "Inteligencia Artificial", "titulacion_nombre": "Grado en Ingenieria Informatica"},
            {"codigo": "606510202", "nombre": "Botanica Forestal. Dendrologia", "titulacion_nombre": "Grado en Ingenieria Forestal y del Medio Natural"},
            {"codigo": "606310101", "nombre": "Fundamentos Geologicos de la Ingenieria", "titulacion_nombre": "Grado de Ingenieria en Explotacion de Minas y Recursos Energeticos"},
        ]
        selected = [item for item in catalog if normalize_text(item["nombre"]) in normalized]
        if "bases de datos" in normalized and "inteligencia artificial" in normalized:
            selected = catalog[2:4]
        if "botanica forestal dendrologia" in normalized:
            selected = [catalog[4]]
        if not selected:
            selected = [catalog[2]]
        result_type = "multi_entity_resolution" if len(selected) > 1 else "entity_resolution"
        return ToolResult(
            tool="resolve_entities",
            status="ok",
            summary="entities",
            result_type=result_type,
            entities={"subject_candidates": selected, "titulacion_nombre": selected[0]["titulacion_nombre"]},
            data={"selected": selected[0], "selected_entities": selected if len(selected) > 1 else []},
            quality="exact",
            coverage="complete",
        )

    def exams(inputs, context: ToolContext) -> ToolResult:
        return ToolResult(
            tool="search_exams",
            status="ok",
            summary="exam",
            result_type="exam",
            intent="exam",
            data={"exams": [{"asignatura": "Bases de Datos", "dia": 10, "mes": 6, "convocatoria": "Junio"}]},
            rows=[{"asignatura": "Bases de Datos", "dia": 10, "mes": 6, "convocatoria": "Junio"}],
            evidence=[Evidence(kind="tabular", title="Examenes encontrados", rows=[{"asignatura": "Bases de Datos"}])],
            quality="exact",
            coverage="complete",
        )

    def schedules(inputs, context: ToolContext) -> ToolResult:
        subject = "Fundamentos Geologicos de la Ingenieria" if "geolog" in normalize_text(context.question) else "Matematicas I"
        return ToolResult(
            tool="search_schedules",
            status="ok",
            summary="schedule",
            result_type="schedule",
            intent="schedule",
            data={"schedules": [{"asignatura": subject, "dia_semana": "Lunes", "hora_inicio": "09:00", "hora_fin": "10:30", "aula": "A1"}]},
            rows=[{"asignatura": subject, "dia_semana": "Lunes", "hora_inicio": "09:00", "hora_fin": "10:30", "aula": "A1"}],
            evidence=[Evidence(kind="tabular", title="Horarios encontrados", rows=[{"asignatura": subject}])],
            quality="exact",
            coverage="complete",
        )

    def guides(inputs, context: ToolContext) -> ToolResult:
        return ToolResult(
            tool="search_guides",
            status="ok",
            summary="guide",
            result_type="guide_section",
            intent="evaluation",
            contexts=[{"text": "La evaluacion incluye practicas y examen.", "metadata": {"curso_academico": "2025-2026"}}],
            evidence=[
                Evidence(
                    kind="semantic",
                    title="Bases de Datos - Evaluacion",
                    text="La evaluacion incluye practicas y examen.",
                    metadata={"curso_academico": "2025-2026"},
                )
            ],
            data={
                "sections": [{"text": "La evaluacion incluye practicas y examen.", "metadata": {"curso_academico": "2025-2026"}}],
                "signals": [{"subject": "Bases de Datos", "intent": "evaluation", "value": "Practicas 40% y examen final.", "evidence": "Bases de Datos - Evaluacion"}],
            },
            quality="exact",
            coverage="complete",
        )

    def professors(inputs, context: ToolContext) -> ToolResult:
        selected = None
        for result in context.prior_results.values():
            raw_selected = result.data.get("selected") if isinstance(result.data, dict) else None
            if isinstance(raw_selected, dict):
                selected = raw_selected
                break
        code = str((selected or {}).get("codigo") or "606010101")
        subject = str((selected or {}).get("nombre") or "Fundamentos de Programacion")
        degree = str((selected or {}).get("titulacion_nombre") or "Grado en Ingenieria Informatica")
        rows_by_code = {
            "606010202": [
                {"nombre": "Javier Aroba Paez", "email": "aroba@uhu.es", "telefono": "959 217 670", "coordinador": True},
                {"nombre": "Juan Manuel Ponce Real", "email": "jmponce.real@uhu.es", "telefono": "959 217 654", "coordinador": False},
            ],
            "606010101": [
                {"nombre": "Maria Pilar Polo Almohano", "email": "polo@uhu.es", "telefono": "959 217 386", "coordinador": False},
                {"nombre": "Juan Luis Dominguez Olmedo", "email": "juan.dominguez@uhu.es", "telefono": "959 217 371", "coordinador": True},
            ],
            "606410101": [
                {"nombre": "Ramon Piedra De La Cuadra", "email": "ramon.piedra@uhu.es", "telefono": "959 219 916", "coordinador": True},
                {"nombre": "Gema del Rocio Ben Romero", "email": "gema.ben@uhu.es", "telefono": "959 219 914", "coordinador": False},
            ],
            "606510202": [
                {"nombre": "Eva Maria Corral Pazos De Provens", "email": "eva.corral@uhu.es", "telefono": "959 218 231", "coordinador": True},
                {"nombre": "Juan Manuel Domingo Santos", "email": "santos@uhu.es", "telefono": "959 217 715", "coordinador": False},
            ],
        }
        rows = []
        for row in rows_by_code.get(code, rows_by_code["606010101"]):
            rows.append(
                {
                    **row,
                    "curso_academico": "2025-2026",
                    "codigo_asignatura": code,
                    "nombre_asignatura": subject,
                    "titulacion_nombre": degree,
                }
            )
        return ToolResult(
            tool="get_subject_professors",
            status="ok",
            summary="professors",
            result_type="professor_list",
            intent="professors",
            data={
                "professors": rows,
                "guides": [],
            },
            rows=rows,
            evidence=[Evidence(kind="derived", title=f"{subject} - Datos del profesorado", text="\n".join(row["nombre"] for row in rows))],
            quality="exact",
            coverage="complete",
        )

    def passthrough(name: str):
        def call(inputs, context: ToolContext) -> ToolResult:
            if name == "count_subjects":
                return ToolResult(tool=name, status="ok", summary=name, result_type="subject_count", data={"counts": [{"total_asignaturas": 5}]}, rows=[{"total_asignaturas": 5}], quality="exact", coverage="complete")
            if name == "search_calendar_events":
                return ToolResult(tool=name, status="ok", summary=name, result_type="calendar_event", data={"events": [{"convocatoria": "febrero", "fecha_cierre": "2026-02-20"}]}, rows=[{"convocatoria": "febrero", "fecha_cierre": "2026-02-20"}], quality="exact", coverage="complete")
            if name == "count_calendar_events":
                return ToolResult(tool=name, status="ok", summary=name, result_type="calendar_count", data={"counts": [{"curso_academico": "2025/2026", "cuatrimestre": 1, "tipo_dia": "L", "num": 12}]}, rows=[{"curso_academico": "2025/2026", "cuatrimestre": 1, "tipo_dia": "L", "num": 12}], quality="exact", coverage="complete")
            if name == "list_subjects":
                return ToolResult(tool=name, status="ok", summary=name, result_type="subject_list", data={"subjects": [{"nombre": "Fundamentos de Programacion", "curso": "1", "titulacion": "Grado en Ingenieria Informatica"}]}, rows=[{"nombre": "Fundamentos de Programacion", "curso": "1", "titulacion": "Grado en Ingenieria Informatica"}], quality="exact", coverage="complete")
            return ToolResult(tool=name, status="ok", summary=name, coverage="complete", quality="exact")

        return call

    registry.register("answer_static_app_info", "static", static)
    registry.register("answer_unsupported_comparison", "unsupported comparison", _unsupported_comparison)
    registry.register("resolve_entities", "resolve", resolve)
    registry.register("get_current_academic_context", "course", passthrough("get_current_academic_context"))
    registry.register("list_titulaciones", "degrees", passthrough("list_titulaciones"))
    registry.register("list_subjects", "list subjects", passthrough("list_subjects"))
    registry.register("count_subjects", "count subjects", passthrough("count_subjects"))
    registry.register("search_related_subjects", "related subjects", passthrough("search_related_subjects"))
    registry.register("search_calendar_events", "calendar events", passthrough("search_calendar_events"))
    registry.register("count_calendar_events", "calendar count", passthrough("count_calendar_events"))
    registry.register("search_subjects", "subjects", passthrough("search_subjects"))
    registry.register("search_schedules", "schedules", schedules)
    registry.register("search_exams", "exams", exams)
    registry.register("search_calendar", "calendar", passthrough("search_calendar"))
    registry.register("get_subject_professors", "professors", professors)
    registry.register("search_guides", "guides", guides)
    registry.register("search_policy", "policy", passthrough("search_policy"))
    registry.register("batch_search_guides", "batch", guides)
    registry.register("join", "join", passthrough("join"))
    registry.register("compare", "compare", passthrough("compare"))
    registry.register("aggregate", "aggregate", passthrough("aggregate"))
    registry.register("rank", "rank", passthrough("rank"))
    registry.register("verify_coverage", "coverage", passthrough("verify_coverage"))
    return registry


class QueryEngineTests(unittest.TestCase):
    def test_static_question_uses_engine_plan(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(EngineRequest(question="Que eres?", use_llm=False))

        self.assertEqual(response.plan.steps[0].tool, "answer_static_app_info")
        self.assertIn("asistente academico", response.answer)
        self.assertEqual(response.coverage.status, "complete")

    def test_static_question_short_circuits_bad_llm_planner(self) -> None:
        class BadPlannerClient:
            called = False

            def generate_text(self, prompt: str, *, system: str) -> str:
                self.called = True
                return json.dumps(
                    {
                        "complexity": "simple",
                        "steps": [
                            {"id": "step_1", "tool": "resolve_entities", "output_key": "subject"},
                            {"id": "step_2", "tool": "get_subject_professors", "depends_on": ["subject"]},
                            {"id": "step_3", "tool": "verify_coverage", "depends_on": ["step_1", "step_2"]},
                        ],
                    }
                )

        client = BadPlannerClient()
        registry = _registry()
        engine = AcademicQueryEngine(
            registry=registry,
            planner=QueryPlanner(registry=registry, llm_client=client),
        )

        response = engine.answer(EngineRequest(question="que es la etsi", use_llm=True))

        self.assertFalse(client.called)
        self.assertEqual([item.step.tool for item in response.steps], ["answer_static_app_info"])
        self.assertEqual(response.coverage.status, "complete")

    def test_academic_listing_section_short_circuits_bad_llm_planner(self) -> None:
        class BadPlannerClient:
            called = False

            def generate_text(self, prompt: str, *, system: str) -> str:
                self.called = True
                return json.dumps(
                    {
                        "complexity": "simple",
                        "steps": [
                            {"id": "step_1", "tool": "resolve_entities", "output_key": "subject"},
                            {
                                "id": "step_2",
                                "tool": "get_subject_professors",
                                "inputs": {"query": "Que profesores imparten Diseño y Desarrollo de Sistemas Operativos"},
                                "depends_on": ["subject"],
                            },
                            {"id": "step_3", "tool": "verify_coverage", "depends_on": ["step_1", "step_2"]},
                        ],
                    }
                )

        cases = {
            "que asignaturas de primero tiene el grado en ingenieria mecanica": "list_subjects",
            "que asignaturas de tercero tiene el grado en ingenieria forestal y del medio natural": "list_subjects",
            "que asignaturas relacionadas con programacion hay en el grado en ingenieria informatica": "search_related_subjects",
            "que asignaturas relacionadas con geologia hay en el grado de ingenieria en explotacion de minas y recursos energeticos": "search_related_subjects",
        }

        for question, expected_tool in cases.items():
            with self.subTest(question=question):
                client = BadPlannerClient()
                registry = _registry()
                engine = AcademicQueryEngine(
                    registry=registry,
                    planner=QueryPlanner(registry=registry, llm_client=client),
                )

                response = engine.answer(EngineRequest(question=question, use_llm=True))
                tools = [item.step.tool for item in response.steps]
                tabular_step = next(item.step for item in response.steps if item.step.tool == expected_tool)

                self.assertFalse(client.called)
                self.assertIn("resolve_entities", tools)
                self.assertIn(expected_tool, tools)
                self.assertNotIn("get_subject_professors", tools)
                self.assertEqual(tabular_step.inputs["query"], question)

    def test_schedule_questions_short_circuit_bad_llm_planner(self) -> None:
        class BadPlannerClient:
            called = False

            def generate_text(self, prompt: str, *, system: str) -> str:
                self.called = True
                return json.dumps(
                    {
                        "complexity": "simple",
                        "steps": [
                            {"id": "step_1", "tool": "resolve_entities", "output_key": "subject"},
                            {"id": "step_2", "tool": "get_subject_professors", "depends_on": ["subject"]},
                            {"id": "step_3", "tool": "verify_coverage", "depends_on": ["step_1", "step_2"]},
                        ],
                    }
                )

        questions = [
            "que horario tiene matematicas i en el grado en ingenieria mecanica",
            "en que aula se imparte bases de datos en el grado en ingenieria informatica",
            "en que dias se imparte matematicas i en el grado en ingenieria mecanica",
            "a que hora empieza fisica i en el grado en ingenieria mecanica",
            "que turnos hay para fisica i en el grado en ingenieria mecanica",
        ]

        for question in questions:
            with self.subTest(question=question):
                client = BadPlannerClient()
                registry = _registry()
                engine = AcademicQueryEngine(registry=registry, planner=QueryPlanner(registry=registry, llm_client=client))

                response = engine.answer(EngineRequest(question=question, use_llm=True))
                tools = [item.step.tool for item in response.steps]

                self.assertFalse(client.called)
                self.assertIn("search_schedules", tools)
                self.assertNotIn("get_subject_professors", tools)
                self.assertNotIn("search_guides", tools)

    def test_exam_questions_short_circuit_bad_llm_planner(self) -> None:
        class BadPlannerClient:
            called = False

            def generate_text(self, prompt: str, *, system: str) -> str:
                self.called = True
                return json.dumps(
                    {
                        "complexity": "simple",
                        "steps": [
                            {"id": "step_1", "tool": "resolve_entities", "output_key": "subject"},
                            {"id": "step_2", "tool": "get_subject_professors", "depends_on": ["subject"]},
                            {"id": "step_3", "tool": "verify_coverage", "depends_on": ["step_1", "step_2"]},
                        ],
                    }
                )

        questions = [
            "cuando es la primera convocatoria de matematicas i en el grado en ingenieria mecanica",
            "a que hora es el examen de fisica i en el grado en ingenieria mecanica",
            "en que aula es el examen de matematicas i en el grado en ingenieria minera",
            "que examenes de junio hay en primero del grado en ingenieria informatica",
            "lista las fechas de examenes del segundo cuatrimestre de primero del grado en ingenieria informatica",
            "lista los examenes de primera convocatoria de segundo curso del grado en ingenieria forestal y del medio natural",
        ]

        for question in questions:
            with self.subTest(question=question):
                client = BadPlannerClient()
                registry = _registry()
                engine = AcademicQueryEngine(registry=registry, planner=QueryPlanner(registry=registry, llm_client=client))

                response = engine.answer(EngineRequest(question=question, use_llm=True))
                tools = [item.step.tool for item in response.steps]

                self.assertFalse(client.called)
                self.assertIn("search_exams", tools)
                self.assertNotIn("get_subject_professors", tools)
                self.assertNotIn("list_subjects", tools)
                self.assertNotIn("search_schedules", tools)

    def test_guide_questions_short_circuit_bad_llm_planner(self) -> None:
        class BadPlannerClient:
            called = False

            def __init__(self, wrong_tool: str) -> None:
                self.wrong_tool = wrong_tool

            def generate_text(self, prompt: str, *, system: str) -> str:
                self.called = True
                return json.dumps(
                    {
                        "complexity": "simple",
                        "steps": [
                            {"id": "step_1", "tool": "resolve_entities", "output_key": "subject"},
                            {"id": "step_2", "tool": self.wrong_tool, "depends_on": ["subject"]},
                            {"id": "step_3", "tool": "verify_coverage", "depends_on": ["step_1", "step_2"]},
                        ],
                    }
                )

        cases = {
            "como se evalua matematicas i en el grado en ingenieria mecanica": "get_subject_professors",
            "que bibliografia recomienda fisica i en el grado en ingenieria mecanica": "get_subject_professors",
            "que nota minima hace falta en el examen de teoria de matematicas i en el grado en ingenieria mecanica": "search_exams",
            "que metodologia usa inteligencia artificial en el grado en ingenieria informatica": "search_schedules",
            "que temario tiene bases de datos en el grado en ingenieria informatica": "list_subjects",
        }

        for question, wrong_tool in cases.items():
            with self.subTest(question=question):
                client = BadPlannerClient(wrong_tool)
                registry = _registry()
                engine = AcademicQueryEngine(registry=registry, planner=QueryPlanner(registry=registry, llm_client=client))

                response = engine.answer(EngineRequest(question=question, use_llm=True))
                tools = [item.step.tool for item in response.steps]
                guide_step = next(item.step for item in response.steps if item.step.tool == "search_guides")

                self.assertFalse(client.called)
                self.assertIn("resolve_entities", tools)
                self.assertIn("search_guides", tools)
                self.assertNotIn(wrong_tool, tools)
                self.assertEqual(guide_step.inputs["query"], question)

    def test_calendar_questions_short_circuit_bad_llm_planner_without_entities(self) -> None:
        class BadPlannerClient:
            called = False

            def generate_text(self, prompt: str, *, system: str) -> str:
                self.called = True
                return json.dumps(
                    {
                        "complexity": "simple",
                        "steps": [
                            {"id": "step_1", "tool": "resolve_entities", "output_key": "subject"},
                            {"id": "step_2", "tool": "search_schedules", "depends_on": ["subject"]},
                            {"id": "step_3", "tool": "verify_coverage", "depends_on": ["step_1", "step_2"]},
                        ],
                    }
                )

        cases = {
            "que fecha de cierre de actas hay para la convocatoria de junio": "search_calendar_events",
            "que plazos de tfe hay este curso": "search_calendar_events",
            "lista los dias festivos de octubre": "search_calendar_events",
            "cuantos dias lectivos hay los lunes en el primer cuatrimestre": "count_calendar_events",
        }

        for question, expected_tool in cases.items():
            with self.subTest(question=question):
                client = BadPlannerClient()
                registry = _registry()
                engine = AcademicQueryEngine(registry=registry, planner=QueryPlanner(registry=registry, llm_client=client))

                response = engine.answer(EngineRequest(question=question, use_llm=True))
                tools = [item.step.tool for item in response.steps]

                self.assertFalse(client.called)
                self.assertEqual(tools, [expected_tool, "verify_coverage"])
                self.assertNotIn("resolve_entities", tools)
                self.assertNotIn("search_schedules", tools)
                self.assertNotIn("search_exams", tools)
                self.assertNotIn("search_policy", tools)

    def test_hybrid_questions_short_circuit_bad_llm_planner_to_composite_tools(self) -> None:
        class BadPlannerClient:
            called = False

            def generate_text(self, prompt: str, *, system: str) -> str:
                self.called = True
                return json.dumps(
                    {
                        "complexity": "simple",
                        "steps": [
                            {"id": "step_1", "tool": "resolve_entities", "output_key": "subject"},
                            {"id": "step_2", "tool": "search_guides", "depends_on": ["subject"]},
                            {"id": "step_3", "tool": "verify_coverage", "depends_on": ["step_1", "step_2"]},
                        ],
                    }
                )

        cases = {
            "cuando es el examen de matematicas i en el grado en ingenieria mecanica y como se evalua": {"search_exams", "search_guides"},
            "dime el horario de matematicas i en el grado en ingenieria mecanica y que competencias trabaja": {"search_schedules", "search_guides"},
            "cuales son los plazos de tfe y que dice la guia de fundamentos de informatica en el grado en ingenieria mecanica sobre trabajo autonomo": {"search_calendar_events", "search_guides"},
            "explicame el cierre de actas de febrero y la evaluacion de estadistica e informatica en el grado en ingenieria forestal y del medio natural": {"search_calendar_events", "search_guides"},
            "dame los examenes de junio de primero del grado en ingenieria informatica y explica tambien como se evalua matematicas ii en ese grado": {"search_exams", "search_guides"},
            "quiero una respuesta corta sobre bases de datos en el grado en ingenieria informatica con examen horario y sistema de evaluacion": {"search_exams", "search_schedules", "search_guides"},
            "dime el profesorado, aula y metodologia de fundamentos geologicos de la ingenieria en el grado de ingenieria en explotacion de minas y recursos energeticos": {"get_subject_professors", "search_schedules", "search_guides"},
            "dime el profesorado, evaluacion y bibliografia de matematicas i en el grado en ingenieria mecanica": {"get_subject_professors", "search_guides"},
            "dime el profesorado, horario y examen de bases de datos en el grado en ingenieria informatica": {"get_subject_professors", "search_schedules", "search_exams"},
        }

        for question, expected_tools in cases.items():
            with self.subTest(question=question):
                client = BadPlannerClient()
                registry = _registry()
                engine = AcademicQueryEngine(registry=registry, planner=QueryPlanner(registry=registry, llm_client=client))

                response = engine.answer(EngineRequest(question=question, use_llm=True))
                tools = {item.step.tool for item in response.steps}

                self.assertFalse(client.called)
                self.assertTrue(expected_tools <= tools)
                self.assertIn("verify_coverage", tools)

    def test_hybrid_coverage_not_complete_when_required_part_missing(self) -> None:
        registry = _registry()

        def missing_guides(inputs, context: ToolContext) -> ToolResult:
            return ToolResult(
                tool="search_guides",
                status="partial",
                result_type="insufficient",
                intent="evaluation",
                quality="none",
                coverage="insufficient",
                missing=["evaluation"],
            )

        registry._tools["search_guides"] = registry._tools["search_guides"].__class__("search_guides", "guides", missing_guides)
        engine = AcademicQueryEngine(registry=registry)

        response = engine.answer(
            EngineRequest(
                question="cuando es el examen de matematicas i en el grado en ingenieria mecanica y como se evalua",
                use_llm=False,
            )
        )

        self.assertIn("search_exams", [item.step.tool for item in response.steps])
        self.assertIn("search_guides", [item.step.tool for item in response.steps])
        self.assertNotEqual(response.coverage.status, "complete")

    def test_simple_exam_question_runs_planned_tools(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(EngineRequest(question="Cuando es el examen de Bases de Datos?", use_llm=False))

        tools = [item.step.tool for item in response.steps]
        self.assertIn("resolve_entities", tools)
        self.assertIn("search_exams", tools)
        self.assertIn("verify_coverage", tools)
        self.assertIn("Bases de Datos", response.answer)

    def test_validation_rejects_unknown_tool(self) -> None:
        validator = PlanValidator(registry=_registry())
        plan = QueryPlan(
            question="x",
            complexity="simple",
            steps=(PlanStep(id="step_1", tool="unknown_tool"),),
        )

        with self.assertRaises(PlanValidationError):
            validator.validate(plan, EngineRequest(question="x"))

    def test_validator_accepts_depends_on_output_key(self) -> None:
        validator = PlanValidator(registry=_registry())
        plan = QueryPlan(
            question="x",
            complexity="simple",
            steps=(
                PlanStep(id="step_1", tool="resolve_entities", output_key="subject_info"),
                PlanStep(id="step_2", tool="search_guides", depends_on=("subject_info",)),
            ),
        )

        validated = validator.validate(plan, EngineRequest(question="x"))

        self.assertEqual(validated.steps[1].depends_on, ("step_1",))

    def test_synthesizer_renders_schedule_without_debug_headers(self) -> None:
        step = PlanStep(id="step_1", tool="search_schedules", output_key="schedule")
        result = ToolResult(
            tool="search_schedules",
            status="ok",
            result_type="schedule",
            intent="schedule",
            data={
                "schedules": [
                    {
                        "nombre_asignatura": "Fisica I",
                        "titulacion_nombre": "Grado en Ingenieria Mecanica",
                        "dia_semana": "Lunes",
                        "hora_inicio": "10:00",
                        "hora_fin": "11:30",
                        "aula": "A1",
                    }
                ]
            },
            quality="exact",
            coverage="complete",
        )
        plan = QueryPlan(question="Dame el horario de Fisica I", complexity="simple", steps=(step,))

        answer = AnswerSynthesizer().synthesize(
            question=plan.question,
            plan=plan,
            steps=(StepExecution(step=replace(step, status="ok"), result=result),),
            coverage=CoverageReport(status="complete", explanation="ok"),
        )

        self.assertIn("Horario encontrado", answer)
        self.assertIn("Fisica I", answer)
        self.assertNotIn("Datos estructurados encontrados", answer)
        self.assertNotIn("Informacion documental encontrada", answer)

    def test_synthesizer_renders_subject_list_notice(self) -> None:
        step = PlanStep(id="step_1", tool="list_subjects")
        result = ToolResult(
            tool="list_subjects",
            status="ok",
            result_type="subject_list",
            intent="list",
            rows=[
                {
                    "nombre_asignatura": "Geologia",
                    "titulacion_nombre": "Grado de Ingenieria en Explotacion de Minas y Recursos Energeticos",
                    "curso": "1",
                    "aviso": "No hay datos fiables de cuatrimestre en horarios para este filtro; se listan las asignaturas del curso solicitado.",
                }
            ],
            quality="exact",
            coverage="complete",
        )

        answer = AnswerSynthesizer().synthesize(
            question="q",
            plan=QueryPlan(question="q", complexity="simple", steps=(step,)),
            steps=(StepExecution(step=step, result=result),),
            coverage=CoverageReport(status="complete", explanation="ok"),
        )

        self.assertIn("Nota: No hay datos fiables de cuatrimestre", answer)
        self.assertIn("Geologia", answer)

    def test_coverage_marks_ambiguity_as_partial(self) -> None:
        step = PlanStep(id="step_1", tool="search_schedules")
        result = ToolResult(
            tool="search_schedules",
            status="partial",
            result_type="clarification",
            quality="ambiguous",
            missing=["titulacion_nombre"],
        )

        coverage = CoverageVerifier().verify((StepExecution(step=step, result=result),))

        self.assertEqual(coverage.status, "partial")
        self.assertIn("ambiguedad", coverage.explanation)

    def test_semantic_repair_routes_current_course_to_context_tool(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(EngineRequest(question="cual es el curso academico actual que estas usando", use_llm=False))

        self.assertIn("get_current_academic_context", [item.step.tool for item in response.steps])

    def test_semantic_repair_routes_calendar_to_calendar_tool(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(EngineRequest(question="que fecha de cierre de actas hay para la convocatoria de febrero", use_llm=False))

        self.assertIn("search_calendar_events", [item.step.tool for item in response.steps])

    def test_profile_applied_includes_academic_course_filter(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="Cuando es el examen de Bases de Datos?",
                use_llm=False,
                where_course="2024-2025",
            )
        )

        self.assertEqual(response.profile_applied["academic_course"], "2024-2025")

    def test_legacy_tools_are_normalized_by_validator(self) -> None:
        validator = PlanValidator(registry=_registry())
        plan = QueryPlan(
            question="que titulaciones hay",
            complexity="simple",
            steps=(
                PlanStep(id="step_1", tool="search_subjects"),
                PlanStep(id="step_2", tool="search_calendar", depends_on=("step_1",)),
            ),
        )

        validated = validator.validate(plan, EngineRequest(question="que titulaciones hay"))

        self.assertEqual([step.tool for step in validated.steps], ["list_subjects", "search_calendar_events"])

    def test_hybrid_exam_and_evaluation_runs_both_tools(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="cuando es el examen de matematicas i en el grado en ingenieria mecanica y como se evalua",
                use_llm=False,
            )
        )

        tools = [item.step.tool for item in response.steps]
        self.assertIn("search_exams", tools)
        self.assertIn("search_guides", tools)
        self.assertIn("Fechas de examen encontradas", response.answer)
        self.assertIn("Evaluacion", response.answer)

    def test_professor_question_uses_dedicated_tool(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="que profesores imparten fundamentos de programacion en el grado en ingenieria informatica",
                use_llm=False,
            )
        )

        tools = [item.step.tool for item in response.steps]
        self.assertIn("get_subject_professors", tools)
        self.assertNotIn("search_guides", tools)
        self.assertIn("Profesorado encontrado", response.answer)
        self.assertIn("Maria Pilar Polo Almohano", response.answer)
        self.assertIn("Juan Luis Dominguez Olmedo", response.answer)

    def test_coordinator_question_uses_professor_tool_and_filters_bases_de_datos(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="quien coordina bases de datos en el grado en ingenieria informatica",
                use_llm=False,
            )
        )

        tools = [item.step.tool for item in response.steps]
        self.assertIn("get_subject_professors", tools)
        self.assertNotIn("search_guides", tools)
        self.assertIn("Coordinador/a encontrado", response.answer)
        self.assertIn("Javier Aroba Paez", response.answer)
        self.assertNotIn("Juan Manuel Ponce Real", response.answer)

    def test_coordinator_question_filters_fundamentos_de_programacion(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="quien coordina fundamentos de programacion en el grado en ingenieria informatica",
                use_llm=False,
            )
        )

        self.assertIn("Juan Luis Dominguez Olmedo", response.answer)
        self.assertNotIn("Maria Pilar Polo Almohano", response.answer)

    def test_coordinator_question_filters_matematicas_i(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="quien es el coordinador de matematicas i en el grado en ingenieria mecanica",
                use_llm=False,
            )
        )

        self.assertIn("Ramon Piedra De La Cuadra", response.answer)
        self.assertNotIn("Gema del Rocio Ben Romero", response.answer)

    def test_coordinator_question_filters_botanica(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="quien es la coordinadora de botanica forestal dendrologia en el grado en ingenieria forestal y del medio natural",
                use_llm=False,
            )
        )

        self.assertIn("Eva Maria Corral Pazos De Provens", response.answer)
        self.assertNotIn("Juan Manuel Domingo Santos", response.answer)

    def test_regular_professor_question_does_not_filter_to_coordinator(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="que profesores imparten bases de datos en el grado en ingenieria informatica",
                use_llm=False,
            )
        )

        self.assertIn("Profesorado encontrado", response.answer)
        self.assertIn("Javier Aroba Paez", response.answer)
        self.assertIn("Juan Manuel Ponce Real", response.answer)

    def test_schedule_question_keeps_exact_subject(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="que horario tiene fundamentos geologicos de la ingenieria en el grado de ingenieria en explotacion de minas y recursos energeticos",
                use_llm=False,
            )
        )

        self.assertIn("Fundamentos Geologicos de la Ingenieria", response.answer)
        self.assertNotIn("Explotacion de Recursos Energeticos:", response.answer)

    def test_calendar_closure_renders_real_date(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(question="que fecha de cierre de actas hay para la convocatoria de febrero", use_llm=False)
        )

        self.assertIn("2026-02-20", response.answer)
        self.assertNotIn("fecha no disponible", response.answer)

    def test_count_subjects_does_not_add_redundant_aggregate(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(question="cuantas asignaturas tiene primero en el grado en ingenieria informatica", use_llm=False)
        )

        tools = [item.step.tool for item in response.steps]
        self.assertIn("count_subjects", tools)
        self.assertNotIn("aggregate", tools)
        self.assertIn("5", response.answer)

    def test_comparative_question_between_entities_is_rejected(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="compara la evaluacion de bases de datos y estructuras de datos i en el grado en ingenieria informatica",
                use_llm=False,
            )
        )

        tools = [item.step.tool for item in response.steps]
        self.assertEqual(tools, ["answer_unsupported_comparison"])
        self.assertNotIn("compare", tools)
        self.assertNotIn("search_guides", tools)
        self.assertEqual(response.answer, UNSUPPORTED_COMPARISON_MESSAGE)

    def test_historical_guide_plan_uses_all_available_courses(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="como ha evolucionado la evaluacion de bases de datos desde el primer curso almacenado",
                use_llm=False,
            )
        )

        guide_step = next(item.step for item in response.steps if item.step.tool == "search_guides")
        compare_step = next(item.step for item in response.steps if item.step.tool == "compare")
        self.assertEqual(guide_step.inputs["course_scope"], "all_available")
        self.assertEqual(guide_step.inputs["comparison_axis"], "academic_course")
        self.assertEqual(compare_step.inputs["comparison_axis"], "academic_course")

    def test_three_course_exam_plan_uses_multi_course_scope(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="las fechas de los examenes de matematicas i en los tres cursos academicos",
                use_llm=False,
            )
        )

        exam_step = next(item.step for item in response.steps if item.step.tool == "search_exams")
        self.assertEqual(exam_step.inputs["course_scope"], "all_available")
        self.assertEqual(exam_step.inputs["comparison_axis"], "academic_course")

    def test_entity_comparison_does_not_retrieve_data(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="compara la evaluacion de bases de datos e inteligencia artificial en el grado en ingenieria informatica",
                use_llm=False,
                where_course="2025-2026",
            )
        )

        tools = [item.step.tool for item in response.steps]
        self.assertEqual(tools, ["answer_unsupported_comparison"])
        self.assertNotIn("search_guides", tools)
        self.assertNotIn("compare", tools)
        self.assertEqual(response.profile_applied["academic_course"], "2025-2026")
        self.assertEqual(response.answer, UNSUPPORTED_COMPARISON_MESSAGE)

    def test_deadline_policy_questions_short_circuit_wrong_llm_tools(self) -> None:
        class BadPlannerClient:
            def generate_text(self, prompt: str, *, system: str) -> str:
                return json.dumps(
                    {
                        "complexity": "simple",
                        "steps": [
                            {"id": "step_1", "tool": "get_subject_professors", "inputs": {"query": "x"}},
                            {"id": "step_2", "tool": "verify_coverage", "depends_on": ["step_1"]},
                        ],
                    }
                )

        engine = AcademicQueryEngine(registry=_registry(), planner=QueryPlanner(registry=_registry(), llm_client=BadPlannerClient()))
        questions = [
            "Como deben formalizar la matricula los estudiantes de movilidad y que documentacion deben aportar?",
            "Cual es el plazo general para solicitar cambio de grupo por resto de modalidades?",
            "Cual es el plazo para abandonar un doble grado y continuar solamente en uno de los dos grados?",
            "Cuales son los plazos para solicitar la convocatoria ordinaria III en Grado y en Master?",
            "Cuales son los plazos de modificacion de matricula para grado de nuevo ingreso?",
        ]

        for question in questions:
            with self.subTest(question=question):
                response = engine.answer(EngineRequest(question=question, use_llm=True))
                tools = [item.step.tool for item in response.steps]
                self.assertEqual(tools[0], "search_policy")
                self.assertEqual(response.steps[0].step.inputs["document_type"], "plazo_interes")
                self.assertNotIn("search_guides", tools)
                self.assertNotIn("get_subject_professors", tools)
                self.assertNotIn("list_titulaciones", tools)
                self.assertNotIn("search_exams", tools)
                self.assertNotIn("search_related_subjects", tools)
                self.assertNotIn("resolve_entities", tools)

    def test_deadline_policy_comparison_is_not_rejected_as_unsupported(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="Que diferencia de plazos existe entre la adaptacion de titulaciones antiguas a grados y la adaptacion de grados antiguos a grados?",
                use_llm=False,
            )
        )

        tools = [item.step.tool for item in response.steps]
        self.assertIn("search_policy", tools)
        self.assertIn("compare", tools)
        self.assertNotIn("answer_unsupported_comparison", tools)
        policy_step = next(item.step for item in response.steps if item.step.tool == "search_policy")
        compare_step = next(item.step for item in response.steps if item.step.tool == "compare")
        self.assertEqual(policy_step.inputs["document_type"], "plazo_interes")
        self.assertEqual(compare_step.inputs["comparison_axis"], "document_variant")

    def test_deadline_coverage_requires_plazo_interes_evidence(self) -> None:
        wrong = ToolResult(
            tool="search_guides",
            status="ok",
            result_type="guide_section",
            evidence=[Evidence(kind="semantic", title="Guia", text="x", metadata={"document_type": "guia_docente"})],
            coverage="complete",
            quality="exact",
        )

        result = _verify_coverage_tool({}, ToolContext(question="Cual es el plazo de modificacion de matricula?", prior_results={"step_1": wrong}))

        self.assertEqual(result.coverage, "partial")
        self.assertIn("PlazosInteres", result.summary)

    def test_explicit_courses_limit_historical_search_scope(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="compara la evaluacion de bases de datos entre 2023 2024 y 2025 2026",
                use_llm=False,
            )
        )

        guide_step = next(item.step for item in response.steps if item.step.tool == "search_guides")
        compare_step = next(item.step for item in response.steps if item.step.tool == "compare")
        self.assertEqual(guide_step.inputs["academic_courses"], ["2023-2024", "2025-2026"])
        self.assertEqual(guide_step.inputs["comparison_axis"], "academic_course")
        self.assertEqual(compare_step.inputs["comparison_axis"], "academic_course")
        self.assertNotIn("course_scope", guide_step.inputs)

    def test_guides_docentes_comparison_routes_to_guides_not_professors(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="compara las guias docentes de bases de datos entre todos los cursos disponibles",
                use_llm=False,
            )
        )

        tools = [item.step.tool for item in response.steps]
        guide_step = next(item.step for item in response.steps if item.step.tool == "search_guides")
        self.assertIn("search_guides", tools)
        self.assertNotIn("get_subject_professors", tools)
        self.assertEqual(guide_step.inputs["intent"], "general")
        self.assertEqual(guide_step.inputs["course_scope"], "all_available")
        self.assertEqual(guide_step.inputs["comparison_axis"], "academic_course")

    def test_temporal_comparison_skips_llm_planner(self) -> None:
        class ExplodingPlannerClient:
            def __init__(self) -> None:
                self.called = False

            def generate_text(self, prompt: str, *, system: str) -> str:
                self.called = True
                raise AssertionError("planner llm should not be called")

        client = ExplodingPlannerClient()
        engine = AcademicQueryEngine(registry=_registry(), planner=QueryPlanner(registry=_registry(), llm_client=client))

        response = engine.answer(
            EngineRequest(
                question="como ha cambiado la evaluacion de bases de datos a lo largo de los cursos",
                use_llm=True,
            )
        )

        self.assertFalse(client.called)
        self.assertEqual(response.plan.planner, "fallback")

    def test_methodology_docente_routes_to_guides_not_professors(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="dime las diferencias de metodologia docente de bases de datos en los tres cursos academicos",
                use_llm=False,
            )
        )

        tools = [item.step.tool for item in response.steps]
        self.assertIn("search_guides", tools)
        self.assertNotIn("get_subject_professors", tools)
        guide_step = next(item.step for item in response.steps if item.step.tool == "search_guides")
        self.assertEqual(guide_step.inputs["intent"], "methodology")

    def test_professor_comparison_between_courses_uses_professor_tool(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="compara el profesorado de bases de datos entre 2024 2025 y 2025 2026",
                use_llm=False,
            )
        )

        tools = [item.step.tool for item in response.steps]
        professor_step = next(item.step for item in response.steps if item.step.tool == "get_subject_professors")
        compare_step = next(item.step for item in response.steps if item.step.tool == "compare")
        self.assertIn("get_subject_professors", tools)
        self.assertNotIn("search_guides", tools)
        self.assertEqual(professor_step.inputs["academic_courses"], ["2024-2025", "2025-2026"])
        self.assertEqual(professor_step.inputs["comparison_axis"], "academic_course")
        self.assertEqual(compare_step.inputs["comparison_axis"], "academic_course")

    def test_differences_between_subjects_are_rejected(self) -> None:
        engine = AcademicQueryEngine(registry=_registry())

        response = engine.answer(
            EngineRequest(
                question="que diferencias hay entre matematicas i y fisica i",
                use_llm=False,
            )
        )

        tools = [item.step.tool for item in response.steps]
        self.assertEqual(tools, ["answer_unsupported_comparison"])
        self.assertEqual(response.answer, UNSUPPORTED_COMPARISON_MESSAGE)

    def test_semantic_tool_searches_once_per_academic_course(self) -> None:
        class FakeSemantic:
            def __init__(self) -> None:
                self.calls = []

            def search(self, query, *, top_k, where):
                self.calls.append(where)
                course = _course_from_where(where)
                return [
                    SimpleNamespace(
                        text=f"Evaluacion del curso {course}",
                        metadata={
                            "curso_academico": course,
                            "codigo_asignatura": "606010202",
                            "nombre_asignatura": "Bases de Datos",
                            "titulacion_nombre": "Grado en Ingenieria Informatica",
                            "seccion": "Evaluacion",
                        },
                        source_url=None,
                        source_page_url=None,
                    )
                ]

        with TemporaryDirectory() as tmp:
            manifest = _write_manifest(Path(tmp), ["2023-2024", "2024-2025", "2025-2026"])
            fake = FakeSemantic()
            tool = _semantic_tool(fake, document_type="guia_docente")
            result = tool(
                {"query": "evaluacion de bases de datos", "intent": "evaluation", "course_scope": "all_available"},
                _tool_context(manifest),
            )

        self.assertEqual(len(fake.calls), 3)
        self.assertEqual(result.data["covered_academic_courses"], ["2023-2024", "2024-2025", "2025-2026"])
        self.assertEqual(result.data["missing_academic_courses"], [])
        self.assertEqual({_course_from_where(where) for where in fake.calls}, {"2023-2024", "2024-2025", "2025-2026"})

    def test_historical_guide_search_requires_exact_subject(self) -> None:
        class FakeSemantic:
            def search(self, query, *, top_k, where):
                raise AssertionError("historical guide search must not run without an exact subject")

        with TemporaryDirectory() as tmp:
            manifest = _write_manifest(Path(tmp), ["2024-2025", "2025-2026"])
            tool = _semantic_tool(FakeSemantic(), document_type="guia_docente")
            result = tool(
                {"query": "bibliografia de matematicas i", "intent": "bibliography", "academic_courses": ["2024-2025", "2025-2026"]},
                ToolContext(question="q", manifest_path=manifest),
            )

        self.assertEqual(result.coverage, "insufficient")
        self.assertEqual(result.missing, ["asignatura"])

    def test_unresolved_semantic_result_preserves_requested_courses(self) -> None:
        class FakeSemantic:
            def search(self, query, *, top_k, where):
                raise AssertionError("semantic search should not run without resolved subject")

        unresolved = ToolResult(
            tool="resolve_entities",
            status="partial",
            result_type="entity_resolution",
            entities={
                "entity_status": "unresolved",
                "entity_mode": "specific_subject",
                "unresolved_mentions": [{"text": "asignatura inventada"}],
            },
            data={"entity_status": "unresolved", "entity_mode": "specific_subject"},
            quality="none",
            coverage="partial",
        )
        with TemporaryDirectory() as tmp:
            manifest = _write_manifest(Path(tmp), ["2023-2024", "2024-2025", "2025-2026"])
            result = _semantic_tool(FakeSemantic(), document_type="guia_docente")(
                {"query": "evaluacion", "intent": "evaluation", "course_scope": "all_available", "comparison_axis": "academic_course"},
                ToolContext(question="q", prior_results={"subject": unresolved}, manifest_path=manifest),
            )

        self.assertEqual(result.data["requested_academic_courses"], ["2023-2024", "2024-2025", "2025-2026"])
        self.assertEqual(result.data["missing_academic_courses"], ["2023-2024", "2024-2025", "2025-2026"])

    def test_semantic_tool_prefers_requested_guide_section(self) -> None:
        class FakeSemantic:
            def search(self, query, *, top_k, where):
                return [
                    SimpleNamespace(
                        text="La evaluacion continua incluye practicas y examen.",
                        metadata={
                            "codigo_asignatura": "606010202",
                            "nombre_asignatura": "Bases de Datos",
                            "titulacion_nombre": "Grado en Ingenieria Informatica",
                            "seccion": "8. Sistemas de evaluacion",
                        },
                        source_url=None,
                        source_page_url=None,
                    ),
                    SimpleNamespace(
                        text="Bibliografia basica: Sistemas de bases de datos.",
                        metadata={
                            "codigo_asignatura": "606010202",
                            "nombre_asignatura": "Bases de Datos",
                            "titulacion_nombre": "Grado en Ingenieria Informatica",
                            "seccion": "7.1 Bibliografia basica",
                        },
                        source_url=None,
                        source_page_url=None,
                    ),
                ]

        selected = {"codigo": "606010202", "nombre": "Bases de Datos", "titulacion_nombre": "Grado en Ingenieria Informatica"}
        result = _semantic_tool(FakeSemantic(), document_type="guia_docente")(
            {"query": "que bibliografia recomienda bases de datos", "intent": "bibliography"},
            _tool_context(Path("missing-manifest.json"), selected=selected),
        )

        self.assertEqual(result.coverage, "complete")
        self.assertEqual(len(result.evidence), 1)
        self.assertIn("Bibliografia", result.evidence[0].metadata["seccion"])
        self.assertNotIn("evaluacion continua", result.evidence[0].text.lower())

    def test_professor_tool_dedupes_same_subject_across_courses(self) -> None:
        class Professor:
            def to_dict(self):
                return {"nombre": "Ana Perez"}

        def fake_find(context, *, manifest_path):
            self.assertEqual(context.academic_courses, ("2023-2024", "2024-2025"))
            return [
                SimpleNamespace(
                    to_dict=lambda: {"raw_block": "Profesorado: Ana Perez"},
                    warnings=[],
                    professors=[Professor()],
                    raw_block="Profesorado: Ana Perez",
                    course="2023-2024",
                    code=context.code,
                    subject=context.subject,
                    degree=context.degree,
                    source_url=None,
                    source_path="guide.json",
                )
            ]

        resolution = ToolResult(
            tool="resolve_entities",
            status="ok",
            result_type="multi_entity_resolution",
            data={
                "selected_entities": [
                    {"codigo": "606010202", "nombre": "Bases de Datos", "titulacion_nombre": "Grado en Ingenieria Informatica", "curso_academico": "2023-2024"},
                    {"codigo": "606010202", "nombre": "Bases de Datos", "titulacion_nombre": "Grado en Ingenieria Informatica", "curso_academico": "2024-2025"},
                ]
            },
            entities={"subject_candidates": []},
            quality="exact",
            coverage="complete",
        )

        with patch("rag_app.query_engine.tools.find_professors_for_context", fake_find):
            result = _professor_tool(
                {"academic_courses": ["2023-2024", "2024-2025"]},
                ToolContext(question="q", prior_results={"subject": resolution}),
            )

        self.assertEqual(len(result.rows), 1)
        self.assertEqual(result.rows[0]["curso_academico"], "2023-2024")

    def test_tabular_tool_searches_once_per_academic_course(self) -> None:
        class FakeTabular:
            def __init__(self) -> None:
                self.calls = []

            def retrieve(self, query, *, limit, titulacion_nombre, preferred_course_level, academic_course):
                self.calls.append(academic_course)
                return [
                    TabularResult(
                        "Examenes encontrados",
                        [
                            {
                                "codigo": "606410101",
                                "asignatura": "Matematicas I",
                                "titulacion": "Grado en Ingenieria Mecanica",
                                "dia": 10,
                                "mes": 6,
                                "convocatoria": "Junio",
                            }
                        ],
                    )
                ]

        with TemporaryDirectory() as tmp:
            manifest = _write_manifest(Path(tmp), ["2023-2024", "2024-2025", "2025-2026"])
            fake = FakeTabular()
            tool = _tabular_tool(fake, "search_exams", "examenes")
            result = tool(
                {"query": "examenes de matematicas i", "intent": "exam", "course_scope": "all_available"},
                _tool_context(manifest, selected={"codigo": "606410101", "nombre": "Matematicas I", "titulacion_nombre": "Grado en Ingenieria Mecanica"}),
            )

        self.assertEqual(fake.calls, ["2023-2024", "2024-2025", "2025-2026"])
        self.assertEqual({row["curso_academico"] for row in result.rows}, {"2023-2024", "2024-2025", "2025-2026"})

    def test_schedule_tool_normalizes_manifest_degree_suffix_for_tabular(self) -> None:
        class FakeTabular:
            def __init__(self) -> None:
                self.titulaciones = []

            def retrieve(self, query, *, limit, titulacion_nombre, preferred_course_level, academic_course):
                self.titulaciones.append(titulacion_nombre)
                return [
                    TabularResult(
                        "Horarios encontrados",
                        [
                            {
                                "codigo": "606010202",
                                "asignatura": "Bases de Datos",
                                "titulacion": "Grado en Ingenieria Informatica",
                                "dia_semana": "Lunes",
                                "hora_inicio": "13:00",
                                "hora_fin": "14:30",
                                "aula": "A1",
                            }
                        ],
                    )
                ]

        fake = FakeTabular()
        tool = _tabular_tool(fake, "search_schedules", "horarios")
        result = tool(
            {"query": "en que aula se imparte bases de datos en el grado en ingenieria informatica"},
            _tool_context(
                Path("."),
                selected={"codigo": "606010202", "nombre": "Bases de Datos", "titulacion_nombre": "Grado en Ingenieria Informatica (2010)"},
            ),
        )

        self.assertEqual(fake.titulaciones, ["Grado en Ingenieria Informatica"])
        self.assertEqual(result.coverage, "complete")

    def test_compare_groups_by_academic_course_and_reports_missing(self) -> None:
        prior = ToolResult(
            tool="search_guides",
            status="partial",
            result_type="guide_section",
            data={
                "requested_academic_courses": ["2023-2024", "2024-2025"],
                "signals": [
                    {
                        "subject": "Bases de Datos",
                        "curso_academico": "2023-2024",
                        "value": "Practicas 30%.",
                    }
                ],
            },
            evidence=[
                Evidence(
                    kind="semantic",
                    title="Bases de Datos - Evaluacion - 2023-2024",
                    text="Practicas 30%.",
                    metadata={"curso_academico": "2023-2024"},
                )
            ],
            quality="partial",
            coverage="partial",
        )

        result = _compare_results({"comparison_axis": "academic_course"}, ToolContext(question="q", prior_results={"step_1": prior}))

        self.assertEqual(result.data["comparison_axis"], "academic_course")
        self.assertEqual(result.data["missing_academic_courses"], ["2024-2025"])
        self.assertIn("2023-2024", {row["curso_academico"] for row in result.rows})
        self.assertIn("2024-2025", {row["curso_academico"] for row in result.rows})

    def test_compare_treats_verified_source_missing_as_complete_with_notice(self) -> None:
        prior = ToolResult(
            tool="search_guides",
            status="ok",
            result_type="guide_section",
            data={
                "requested_academic_courses": ["2023-2024", "2025-2026"],
                "source_missing_academic_courses": ["2023-2024"],
                "retrieval_missing_academic_courses": [],
                "signals": [
                    {
                        "subject": "Bases de Datos",
                        "curso_academico": "2025-2026",
                        "value": "Practicas 30%.",
                    }
                ],
            },
            evidence=[
                Evidence(
                    kind="semantic",
                    title="Bases de Datos - Evaluacion - 2025-2026",
                    text="Practicas 30%.",
                    metadata={"curso_academico": "2025-2026"},
                )
            ],
            quality="exact",
            coverage="complete",
        )

        result = _compare_results({"comparison_axis": "academic_course"}, ToolContext(question="q", prior_results={"step_1": prior}))

        self.assertEqual(result.coverage, "complete")
        self.assertEqual(result.data["source_missing_academic_courses"], ["2023-2024"])
        self.assertEqual(result.data["retrieval_missing_academic_courses"], [])
        source_row = next(row for row in result.rows if row["curso_academico"] == "2023-2024")
        self.assertIn("No hay fuente historica cargada", source_row["valores"][0])

    def test_compare_reports_all_requested_courses_missing_without_evidence(self) -> None:
        prior = ToolResult(
            tool="search_guides",
            status="partial",
            result_type="insufficient",
            data={"requested_academic_courses": ["2023-2024", "2024-2025"]},
            quality="none",
            coverage="insufficient",
        )

        result = _compare_results({"comparison_axis": "academic_course"}, ToolContext(question="q", prior_results={"step_1": prior}))

        self.assertEqual(result.coverage, "insufficient")
        self.assertEqual(result.data["missing_academic_courses"], ["2023-2024", "2024-2025"])
        self.assertEqual({row["curso_academico"] for row in result.rows}, {"2023-2024", "2024-2025"})

    def test_synthesizer_renders_academic_course_comparison(self) -> None:
        step = PlanStep(id="step_1", tool="compare")
        result = ToolResult(
            tool="compare",
            status="ok",
            result_type="comparison",
            rows=[
                {"curso_academico": "2023-2024", "grupo": "2023-2024", "valores": ["Practicas 30%."]},
                {"curso_academico": "2024-2025", "grupo": "2024-2025", "valores": ["Practicas 40%."]},
            ],
            quality="exact",
            coverage="complete",
        )

        answer = AnswerSynthesizer().synthesize(
            question="q",
            plan=QueryPlan(question="q", complexity="historical", steps=(step,)),
            steps=(StepExecution(step=step, result=result),),
            coverage=CoverageReport(status="complete", explanation="ok"),
        )

        self.assertIn("Comparacion por curso academico", answer)
        self.assertIn("2023-2024", answer)
        self.assertIn("2024-2025", answer)

    def test_historical_without_operator_data_is_explicitly_insufficient(self) -> None:
        step = PlanStep(id="step_1", tool="compare")
        result = ToolResult(
            tool="compare",
            status="partial",
            result_type="insufficient",
            quality="none",
            missing=["historical_series"],
            coverage="insufficient",
        )

        coverage = CoverageVerifier().verify((StepExecution(step=step, result=result),))

        self.assertEqual(coverage.status, "insufficient")
        self.assertIn("operador suficiente", coverage.explanation)

    def test_coverage_treats_only_missing_course_rows_as_insufficient(self) -> None:
        step = PlanStep(id="step_1", tool="compare")
        result = ToolResult(
            tool="compare",
            status="partial",
            result_type="comparison",
            rows=[
                {"curso_academico": "2023-2024", "valores": ["Sin evidencia recuperada para este curso academico."]},
                {"curso_academico": "2024-2025", "valores": ["Sin evidencia recuperada para este curso academico."]},
            ],
            quality="partial",
            coverage="partial",
        )

        coverage = CoverageVerifier().verify((StepExecution(step=step, result=result),))

        self.assertEqual(coverage.status, "insufficient")

    def test_final_answer_not_called_when_coverage_insufficient(self) -> None:
        class FakeFinalClient:
            def __init__(self) -> None:
                self.called = False

            def generate_text(self, prompt: str, *, system: str) -> str:
                self.called = True
                return "respuesta inventada"

        client = FakeFinalClient()
        generator = FinalAnswerGenerator(client=client)
        step = PlanStep(id="step_1", tool="compare")
        result = generator.generate(
            question="como ha cambiado bases de datos",
            plan=QueryPlan(question="q", complexity="historical", steps=(step,)),
            steps=(StepExecution(step=step, result=ToolResult(tool="compare", status="partial", result_type="insufficient", quality="none", coverage="insufficient")),),
            coverage=CoverageReport(status="insufficient", explanation="sin datos"),
            deterministic_answer="No encuentro informacion suficiente.",
            max_context_chars=2000,
        )

        self.assertFalse(client.called)
        self.assertTrue(result.used_fallback)
        self.assertEqual(result.text, "No encuentro informacion suficiente.")

    def test_empty_fallback_does_not_expose_internal_diagnostics(self) -> None:
        step = PlanStep(id="step_1", tool="compare")
        result = ToolResult(
            tool="compare",
            status="partial",
            result_type="comparison",
            quality="none",
            missing=["comparison"],
            coverage="insufficient",
        )

        answer = AnswerSynthesizer().synthesize(
            question="compara las guias docentes de bases de datos entre todos los cursos disponibles",
            plan=QueryPlan(question="q", complexity="historical", steps=(step,)),
            steps=(StepExecution(step=step, result=result),),
            coverage=CoverageReport(status="insufficient", explanation="No hay evidencia u operador suficiente para responder la intencion principal."),
        )

        self.assertIn("No encuentro informacion suficiente", answer)
        self.assertNotIn("Falta:", answer)
        self.assertNotIn("Cobertura", answer)
        self.assertNotIn("insufficient", answer)
        self.assertNotIn("comparison", answer)

    def test_unresolved_entity_fallback_uses_human_language(self) -> None:
        step = PlanStep(id="step_1", tool="search_guides")
        result = ToolResult(
            tool="search_guides",
            status="partial",
            result_type="insufficient",
            quality="none",
            missing=["asignatura", "comparison"],
            coverage="insufficient",
        )

        answer = AnswerSynthesizer().synthesize(
            question="compara las guias docentes de asignatura inventada entre todos los cursos disponibles",
            plan=QueryPlan(question="q", complexity="historical", steps=(step,)),
            steps=(StepExecution(step=step, result=result),),
            coverage=CoverageReport(status="insufficient", explanation="No hay evidencia suficiente."),
        )

        self.assertIn("No he podido identificar con seguridad la asignatura", answer)
        self.assertNotIn("comparison", answer)
        self.assertNotIn("coverage", answer.lower())

    def test_user_visible_answer_sanitizer_removes_internal_terms(self) -> None:
        answer = _sanitize_user_visible_answer(
            "No encuentro informacion suficiente. Falta: asignatura, comparison. Cobertura insufficient: No hay evidencia."
        )

        self.assertEqual(answer, "No encuentro informacion suficiente.")

    def test_synthesizer_uses_actionable_insufficient_summary(self) -> None:
        step = PlanStep(id="step_1", tool="get_subject_professors")
        result = ToolResult(
            tool="get_subject_professors",
            status="partial",
            summary="No encuentro Tecnologia de Computadores en el curso academico 2024-2025. Si aparece en otros cursos cargados: 2025-2026.",
            result_type="insufficient",
            quality="none",
            missing=["tecnologia computadores"],
            coverage="insufficient",
        )

        answer = AnswerSynthesizer().synthesize(
            question="que profesores imparten tecnologia de computadores",
            plan=QueryPlan(question="q", complexity="simple", steps=(step,)),
            steps=(StepExecution(step=step, result=result),),
            coverage=CoverageReport(status="insufficient", explanation="No hay evidencia suficiente."),
        )

        self.assertIn("No encuentro Tecnologia de Computadores en el curso academico 2024-2025", answer)
        self.assertIn("2025-2026", answer)


def _write_manifest(root: Path, courses: list[str]) -> Path:
    manifest = root / "manifest.json"
    guides = []
    for course in courses:
        output = root / f"{course}.jsonl"
        output.write_text("", encoding="utf-8")
        guides.append({"course": course, "output": str(output)})
    manifest.write_text(json.dumps({"kind": "semantic_corpus", "sources": {"guides": guides}}), encoding="utf-8")
    return manifest


def _tool_context(manifest: Path, *, selected: dict | None = None) -> ToolContext:
    selected = selected or {
        "codigo": "606010202",
        "nombre": "Bases de Datos",
        "titulacion_nombre": "Grado en Ingenieria Informatica",
    }
    resolution = ToolResult(
        tool="resolve_entities",
        status="ok",
        result_type="entity_resolution",
        data={"selected": selected},
        entities={"subject_candidates": [selected], "titulacion_nombre": selected.get("titulacion_nombre")},
        quality="exact",
        coverage="complete",
    )
    return ToolContext(question="q", prior_results={"subject": resolution}, manifest_path=manifest)


def _course_from_where(where) -> str:
    if not isinstance(where, dict):
        return ""
    if "curso_academico" in where:
        return str(where["curso_academico"])
    for key in ("$and", "$or"):
        for item in where.get(key, []) if isinstance(where.get(key), list) else []:
            course = _course_from_where(item)
            if course:
                return course
    return ""


if __name__ == "__main__":
    unittest.main()
