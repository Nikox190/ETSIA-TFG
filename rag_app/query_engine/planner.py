from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

import requests

from rag_app.academic_course_comparison import (
    course_comparison_inputs,
    extract_academic_courses,
    looks_academic_course_comparison,
    looks_entity_only_comparison,
)
from rag_app.basic_answers import answer_basic_question
from rag_app.llm import OllamaConfig
from rag_app.query_engine.models import EngineRequest, PlanStep, QueryPlan
from rag_app.query_engine.tools import ToolRegistry
from rag_app.router import is_deadline_query
from rag_app.text_utils import normalize_text, tokenize


class TextGenerationClient(Protocol):
    def generate_text(self, prompt: str, *, system: str) -> str: ...


@dataclass(slots=True)
class OllamaTextClient:
    config: OllamaConfig

    def generate_text(self, prompt: str, *, system: str) -> str:
        payload = {
            "model": self.config.model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "keep_alive": self.config.keep_alive,
            "options": {"temperature": self.config.temperature},
        }
        response = requests.post(
            f"{self.config.base_url.rstrip('/')}/api/generate",
            json=payload,
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        text = str(data.get("response") or "").strip()
        if not text:
            raise RuntimeError("Ollama no devolvio un plan.")
        return text


class QueryPlanner:
    def __init__(self, *, registry: ToolRegistry, llm_client: TextGenerationClient | None = None) -> None:
        self.registry = registry
        self.llm_client = llm_client

    def plan(self, request: EngineRequest) -> QueryPlan:
        normalized = normalize_text(request.question)
        tokens = set(tokenize(request.question))
        if looks_entity_only_comparison(request.question) and not _needs_deadline_policy(tokens, normalized):
            return fallback_plan(request, warning="Comparacion entre busquedas distintas no soportada; se uso respuesta determinista.")
        if looks_academic_course_comparison(request.question):
            return fallback_plan(request, warning="Comparacion por curso academico; se uso plan determinista.")
        if answer_basic_question(request.question) is not None:
            return _static_app_info_plan(request, warning=None)
        deterministic = _deterministic_academic_plan(request)
        if deterministic is not None:
            return deterministic
        if self.llm_client is not None and request.use_llm:
            try:
                raw = self.llm_client.generate_text(
                    _build_planner_prompt(request, self.registry),
                    system=PLANNER_SYSTEM_PROMPT,
                )
                data = extract_json_object(raw)
                return query_plan_from_json(data, request.question, planner="llm")
            except Exception as exc:
                fallback = fallback_plan(request, warning=f"Planner LLM no disponible o invalido: {exc}")
                return fallback
        return fallback_plan(request, warning="Planner LLM no configurado; se uso plan de emergencia.")


PLANNER_SYSTEM_PROMPT = """
Eres el planificador de un asistente academico RAG de la ETSI-UHU.
Tu trabajo NO es responder al usuario: solo debes producir un plan JSON valido.
Tu unica salida valida es un objeto JSON sin Markdown, sin explicaciones y sin texto fuera del JSON.
Debes elegir herramientas permitidas, descomponer la pregunta en pasos y conservar los filtros de la pregunta.
No inventes herramientas, SQL, tablas, datos, campos ni respuestas finales.

Principio central:
- Decide la intencion por el dato pedido, no por una palabra aislada.
- Una pregunta puede contener varias intenciones; crea un paso por cada intencion.
- Si dudas entre una herramienta tabular y una de guia, mira que dato pide el usuario:
  fechas oficiales de examen -> examenes; criterios/pesos/minimos/competencias/temario -> guia docente.
- Si la pregunta menciona una asignatura concreta, el primer paso debe ser resolve_entities con output_key "subject".
- Si la pregunta menciona varias asignaturas, resolve_entities debe ir primero y las herramientas posteriores deben poder usar selected_entities.
- Incluye verify_coverage como ultimo paso salvo que solo uses answer_static_app_info o answer_unsupported_comparison.
""".strip()


PLANNER_ROUTING_GUIDE = """
Guia extensa de clasificacion para este dominio academico:

Matriz de intenciones y herramientas:
1. Preguntas sobre el asistente, que puede hacer, como preguntar:
   - Usa answer_static_app_info.
   - No uses herramientas academicas si no se piden datos reales.

2. Titulaciones disponibles:
   - Usa list_titulaciones.
   - Ejemplos: "que titulaciones hay", "que dobles grados", "titulaciones relacionadas con minas".
   - No uses list_titulaciones si la pregunta pide plazos, normativa, evaluacion o asignaturas.

3. Curso academico actual:
   - Usa get_current_academic_context.
   - Ejemplos: "curso academico actual", "curso que estas usando".

4. Listar asignaturas:
   - Usa list_subjects.
   - Conserva filtros: titulacion_nombre, course_level, cuatrimestre, academic_course.
   - Ejemplos: "asignaturas de primero", "primer cuatrimestre", "segundo curso".

5. Contar asignaturas:
   - Usa count_subjects para "cuantas asignaturas" cuando el conteo es directo.
   - Conserva course_level, cuatrimestre y titulacion.

6. Asignaturas relacionadas por tema:
   - Usa search_related_subjects.
   - Ejemplos: "relacionadas con programacion", "sobre geologia", "impacto ambiental".
   - Debe conservar titulacion_nombre si aparece.

7. Horarios, aulas, dias de clase, turnos:
   - Usa search_schedules.
   - Palabras clave: horario, horarios, clase, clases, se imparte, se da, aula de clase, turnos, lunes, martes, miercoles, jueves, viernes, manana, tarde.
   - Si pregunta "aula se imparte" o "aula se da", es horario/clase, no examen.

8. Examenes oficiales:
   - Usa search_exams.
   - Palabras clave: cuando es el examen, fecha de examen, hora del examen, aula del examen, convocatoria, examenes de junio/febrero/julio.
   - Si pregunta por "nota minima", "peso", "como se evalua", "evaluacion unica" o "criterios", NO es search_exams: es search_guides.

9. Calendario academico:
   - Usa search_calendar_events o count_calendar_events.
   - Palabras clave: cierre de actas, actas, festivos, no lectivos, lectivos, dias especiales, calendario, TFE, TFG, TFM cuando se pide calendario/plazos academicos tabulares.
   - Para "cuantos dias lectivos" usa count_calendar_events.

10. Normativa y plazos documentales:
   - Usa search_policy.
   - Palabras clave: plazo, solicitar, solicitud, matricula, modificacion de matricula, ampliacion, cambio de grupo, abandono de doble grado, adaptacion, anulacion, devolucion, tribunal de compensacion, convocatoria ordinaria III, via, documentacion, condicion, resolucion.
   - No uses list_titulaciones para preguntas de plazos aunque aparezca "grado" o "doble grado".
   - No uses search_exams para "convocatoria ordinaria III" si se pregunta por plazo de solicitud.

11. Profesorado y coordinacion de asignaturas:
   - Usa get_subject_professors.
   - Ejemplos: profesores, profesorado, docentes, quien imparte, quien da, quien coordina, quien es el coordinador, coordinadora de la asignatura.
   - No uses search_guides para profesorado salvo que se pida ademas otra seccion de la guia.

12. Guia docente de asignaturas:
   - Usa search_guides.
   - intent="evaluation": como se evalua, sistema de evaluacion, evaluacion continua, evaluacion unica final, convocatoria II, criterios, nota minima, hacer media, peso de practicas, practicas obligatorias.
   - intent="competencies": competencias, competencias especificas.
   - intent="bibliography": bibliografia, bibliografia basica, bibliografia recomendada.
   - intent="methodology": metodologia docente, metodologias.
   - intent="software_tools": matlab, software, herramientas.
   - intent="recommendations": recomendaciones previas, antes de cursarla.
   - intent="general": guia, informacion general, contenidos, temario o parte que incluye.

13. Comparar, diferencias:
   - Solo se permiten comparaciones historicas: una misma busqueda, entidad o aspecto entre cursos academicos.
   - Recupera primero la misma intencion por curso con la herramienta correcta y despues compare con comparison_axis="academic_course".
   - Comparar evaluacion historica -> search_guides intent="evaluation" con academic_courses=[...] o course_scope="all_available" y compare.
   - Comparar profesorado historico -> get_subject_professors con academic_courses=[...] o course_scope="all_available" y compare.
   - Comparar horarios o examenes historicos -> search_schedules/search_exams con academic_courses=[...] o course_scope="all_available" y compare.
   - Si compara asignaturas, titulaciones, cursos, aspectos o busquedas distintas sin eje temporal, usa answer_unsupported_comparison y no recuperes datos academicos.

14. Agregaciones, porcentajes y ranking:
   - Para "cuantas asignaturas" usa count_subjects si se puede.
   - Para "porcentaje", recupera conjunto y evidencias, despues aggregate.
   - Para "ordena", recupera conjunto y despues rank.

Reglas de prioridad obligatorias:
- "nota minima", "peso", "evaluacion continua", "evaluacion unica", "como se evalua", "criterios de evaluacion", "hacer media" => search_guides intent="evaluation", aunque aparezca "examen".
- "competencias" => search_guides intent="competencies", nunca list_subjects.
- "temario", "contenidos", "contenido" => search_guides intent="general", nunca list_subjects.
- "bibliografia" => search_guides intent="bibliography".
- "metodologia" => search_guides intent="methodology".
- "profesor", "profesores", "profesorado", "docente", "docentes", "imparten", "quien da", "quien imparte", "quien coordina", "coordinador", "coordinadora", "coordinadores", "coordina" => get_subject_professors.
- "matlab" o "software" => search_guides intent="software_tools", salvo que la pregunta pida listar asignaturas que usan software.
- "cuando es el examen", "fecha de examen", "hora del examen", "aula del examen" => search_exams.
- "aula se da", "aula se imparte", "horario", "turno", dias de semana de clase => search_schedules.
- "plazo", "solicitar", "matricula", "documentacion", "via", "condicion", "resolucion" => search_policy salvo cierre de actas/festivos/lectivos/TFE tabular.
- "cierre de actas", "festivos", "no lectivos", "lectivos", "dias especiales" => search_calendar_events o count_calendar_events.
- "cuantas asignaturas" => count_subjects, no search_guides.

Filtros que debes poner en inputs cuando aparezcan:
- "primero", "primer curso" => "course_level": "1".
- "segundo" => "course_level": "2".
- "tercero" => "course_level": "3".
- "cuarto" => "course_level": "4".
- "primer cuatrimestre" => "cuatrimestre": "1".
- "segundo cuatrimestre" => "cuatrimestre": "2".
- "lunes", "martes", "miercoles", "jueves", "viernes" => "weekday": ese dia.
- "febrero", "junio", "julio", "noviembre", "diciembre" => "month": ese mes si se pide mes; "convocatoria": ese nombre si se pide convocatoria.
- Titulaciones completas o alias claros deben ir como "titulacion_nombre" cuando se pueda inferir.

Ejemplos correctos:
- "que peso tienen las practicas en matematicas i en el grado en ingenieria mecanica":
  resolve_entities -> search_guides(intent="evaluation") -> verify_coverage.
- "que nota minima hace falta en el examen de teoria de matematicas i":
  resolve_entities -> search_guides(intent="evaluation") -> verify_coverage.
- "que competencias especificas aparecen en matematicas i":
  resolve_entities -> search_guides(intent="competencies") -> verify_coverage.
- "resume el temario de matematicas i":
  resolve_entities -> search_guides(intent="general") -> verify_coverage.
- "cuando es el examen de bases de datos en el grado en ingenieria informatica":
  resolve_entities -> search_exams(intent="exam") -> verify_coverage.
- "en que aula se imparte bases de datos en el grado en ingenieria informatica":
  resolve_entities -> search_schedules(intent="schedule") -> verify_coverage.
- "cuantas asignaturas tiene primero en el grado en ingenieria informatica":
  resolve_entities -> count_subjects(intent="count", course_level="1", titulacion_nombre="Grado en Ingenieria Informatica") -> verify_coverage.
- "lista las asignaturas del primer cuatrimestre de primero del grado en ingenieria informatica":
  resolve_entities -> list_subjects(intent="list", course_level="1", cuatrimestre="1", titulacion_nombre="Grado en Ingenieria Informatica") -> verify_coverage.
- "que asignaturas relacionadas con impacto ambiental hay en el grado en ingenieria forestal y del medio natural":
  resolve_entities -> search_related_subjects(intent="list", titulacion_nombre="Grado en Ingenieria Forestal y del Medio Natural") -> verify_coverage.
- "cuales son los plazos para solicitar la convocatoria ordinaria III en Grado y en Master":
  resolve_entities -> search_policy(intent="policy") -> verify_coverage.
- "cuando es el examen de matematicas i y como se evalua":
  resolve_entities -> search_exams(intent="exam") -> search_guides(intent="evaluation") -> verify_coverage.
- "compara la evaluacion de bases de datos entre 2023 2024 y 2025 2026":
  resolve_entities -> search_guides(intent="evaluation", academic_courses=["2023-2024","2025-2026"], comparison_axis="academic_course") -> compare(comparison_axis="academic_course") -> verify_coverage.
- "compara la evaluacion de bases de datos y estructuras de datos i":
  answer_unsupported_comparison.

Errores que debes evitar:
- Incorrecto: "nota minima en el examen" -> search_exams. Correcto: search_guides intent="evaluation".
- Incorrecto: "competencias de una asignatura" -> list_subjects. Correcto: search_guides intent="competencies".
- Incorrecto: "temario de una asignatura" -> list_subjects. Correcto: search_guides intent="general".
- Incorrecto: "plazo para abandonar doble grado" -> list_titulaciones. Correcto: search_policy.
- Incorrecto: "convocatoria ordinaria III" -> search_exams si se pregunta por plazos. Correcto: search_policy.
- Incorrecto: "aula se imparte" -> search_exams. Correcto: search_schedules.
- Incorrecto: olvidar course_level/cuatrimestre/weekday cuando aparecen en la pregunta.
""".strip()


def _build_planner_prompt(request: EngineRequest, registry: ToolRegistry) -> str:
    tools = "\n".join(f"- {item['name']}: {item['description']}" for item in registry.describe())
    history = "\n".join(f"{item.get('role')}: {item.get('content')}" for item in request.conversation_history[-6:])
    profile = {
        "degree": request.degree,
        "degree_year": request.degree_year,
        "where_course": request.where_course,
        "where_codigo": request.where_codigo,
        "where_titulacion": request.where_titulacion,
    }
    return f"""
Pregunta: {request.question}

Historial reciente:
{history or "(sin historial)"}

Perfil/filtros:
{json.dumps(profile, ensure_ascii=False)}

Herramientas disponibles:
{tools}

{PLANNER_ROUTING_GUIDE}

Devuelve SOLO JSON con esta forma:
{{
  "complexity": "simple|composite|comparative|aggregate|historical|exploratory",
  "answer_contract": "answer_with_evidence",
  "coverage_policy": "complete|partial|insufficient",
  "steps": [
    {{
      "id": "step_1",
      "tool": "nombre_herramienta",
      "inputs": {{"query": "consulta concreta"}},
      "depends_on": [],
      "output_key": "nombre_resultado",
      "required_fields": []
    }}
  ]
}}

Reglas:
- Incluye verify_coverage como ultimo paso salvo que la herramienta sea answer_static_app_info o answer_unsupported_comparison.
- Para examenes de una asignatura: resolve_entities(output_key="subject") y despues search_exams(depends_on=["subject"], inputs={{"intent":"exam","query": pregunta}}).
- Para horarios/aulas/dias de una asignatura: resolve_entities(output_key="subject") y despues search_schedules(depends_on=["subject"], inputs={{"intent":"schedule","query": pregunta}}).
- Para profesorado o coordinador de una asignatura: resolve_entities(output_key="subject") y despues get_subject_professors(depends_on=["subject"], inputs={{"query": pregunta}}).
- Para evaluacion, competencias, bibliografia, metodologia, software o guias de una asignatura: resolve_entities(output_key="subject") y despues search_guides(depends_on=["subject"], inputs={{"intent":"evaluation|competencies|bibliography|methodology|software_tools|general","query": pregunta}}).
- Para titulaciones usa list_titulaciones.
- Para el curso academico actual usa get_current_academic_context.
- Para asignaturas/listados reales usa list_subjects.
- Para asignaturas relacionadas por tema usa search_related_subjects.
- Para conteos de asignaturas usa count_subjects si se puede calcular directo, o recupera conjunto y despues aggregate.
- No uses search_subjects para responder horarios, examenes, aulas, profesorado o evaluacion de una asignatura concreta.
- Para calendario, cierre de actas, TFE, festivos, dias lectivos o no lectivos usa search_calendar_events o count_calendar_events.
- Para normativa/plazos documentales no tabulares usa search_policy.
- Para "compara", "diferencias" o varios cursos usa compare solo si la comparacion es historica sobre la misma busqueda con comparison_axis="academic_course".
- Para comparaciones entre asignaturas, titulaciones, aspectos o busquedas distintas usa answer_unsupported_comparison sin pasos de recuperacion.
- Para "todos los cursos", "los tres cursos academicos", "ha cambiado", "ha evolucionado", "a lo largo de los cursos" o varios cursos explicitos: recupera la misma intencion por curso con comparison_axis="academic_course"; usa academic_courses si los cursos aparecen en la pregunta y course_scope="all_available" si pide todos los cursos disponibles.
- Para "cuantas", "porcentaje", "total" usa aggregate despues de recuperar el conjunto.
- Para preguntas con "y" que pidan datos de tipos distintos, usa varios pasos.

Ejemplos:
- "Dame el horario de Fisica I":
  step_1 resolve_entities output_key "subject"; step_2 search_schedules depends_on ["subject"] inputs {{"intent":"schedule","query":"Dame el horario de Fisica I"}}; step_3 verify_coverage.
- "Que profesores imparten Diseño y Desarrollo de Sistemas Operativos":
  step_1 resolve_entities output_key "subject"; step_2 get_subject_professors depends_on ["subject"] inputs {{"query":"Que profesores imparten Diseño y Desarrollo de Sistemas Operativos"}}; step_3 verify_coverage.
""".strip()


def extract_json_object(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("No se encontro JSON en la respuesta del planner.")
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("El planner no devolvio un objeto JSON.")
    return data


def query_plan_from_json(data: dict, question: str, *, planner: str) -> QueryPlan:
    raw_steps = data.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError("El plan no contiene pasos.")
    steps = []
    for index, raw in enumerate(raw_steps, start=1):
        if not isinstance(raw, dict):
            raise ValueError("Cada paso debe ser un objeto.")
        steps.append(
            PlanStep(
                id=str(raw.get("id") or f"step_{index}"),
                tool=str(raw.get("tool") or ""),
                inputs=dict(raw.get("inputs") or {}),
                depends_on=tuple(str(item) for item in raw.get("depends_on") or ()),
                output_key=str(raw.get("output_key") or raw.get("id") or f"step_{index}"),
                required_fields=tuple(str(item) for item in raw.get("required_fields") or ()),
            )
        )
    return QueryPlan(
        question=question,
        complexity=str(data.get("complexity") or "simple"),  # type: ignore[arg-type]
        steps=tuple(steps),
        answer_contract=str(data.get("answer_contract") or "answer_with_evidence"),
        coverage_policy=str(data.get("coverage_policy") or "partial"),  # type: ignore[arg-type]
        planner=planner,
    )


def fallback_plan(request: EngineRequest, *, warning: str | None) -> QueryPlan:
    normalized = normalize_text(request.question)
    tokens = set(tokenize(request.question))
    steps: list[PlanStep] = []
    academic_course_comparison = _looks_academic_course_comparison(request.question, tokens, normalized)
    course_inputs = _academic_course_comparison_inputs(request.question) if academic_course_comparison else {}

    if _needs_deadline_policy(tokens, normalized):
        steps.append(
            PlanStep(
                id="step_1",
                tool="search_policy",
                inputs={"query": request.question, "intent": "deadline_policy", "document_type": "plazo_interes"},
                output_key="policy",
            )
        )
        next_id = 2
        if _needs_document_compare(tokens, normalized):
            steps.append(PlanStep(id="step_2", tool="compare", inputs={"comparison_axis": "document_variant"}, depends_on=("step_1",)))
            next_id = 3
        steps.append(PlanStep(id=f"step_{next_id}", tool="verify_coverage", depends_on=tuple(step.id for step in steps)))
        complexity = "comparative" if next_id == 3 else "simple"
        return QueryPlan(question=request.question, complexity=complexity, steps=tuple(steps), planner="fallback", warnings=(warning,) if warning else ())

    if looks_entity_only_comparison(request.question):
        steps.append(PlanStep(id="step_1", tool="answer_unsupported_comparison", inputs={"query": request.question}, output_key="unsupported_comparison"))
        return QueryPlan(question=request.question, complexity="comparative", steps=tuple(steps), planner="fallback", warnings=(warning,) if warning else ())

    if _looks_static_question(request.question):
        return _static_app_info_plan(request, warning=warning)

    if _looks_current_course_question(tokens, normalized):
        steps.append(PlanStep(id="step_1", tool="get_current_academic_context", inputs={"query": request.question}, output_key="academic_context"))
        steps.append(PlanStep(id="step_2", tool="verify_coverage", depends_on=("step_1",)))
        return QueryPlan(question=request.question, complexity="simple", steps=tuple(steps), planner="fallback", warnings=(warning,) if warning else ())

    if _looks_titulacion_question(tokens, normalized):
        steps.append(PlanStep(id="step_1", tool="list_titulaciones", inputs={"query": request.question}, output_key="degrees"))
        steps.append(PlanStep(id="step_2", tool="verify_coverage", depends_on=("step_1",)))
        return QueryPlan(question=request.question, complexity="simple", steps=tuple(steps), planner="fallback", warnings=(warning,) if warning else ())

    hybrid_intents = _hybrid_intents(tokens, normalized)

    if hybrid_intents == {"calendar"} and _needs_calendar(tokens, normalized) and not _needs_policy(tokens, normalized):
        calendar_tool = "count_calendar_events" if _needs_calendar_count(tokens, normalized) else "search_calendar_events"
        steps.append(PlanStep(id="step_1", tool=calendar_tool, inputs={"query": request.question, "intent": "calendar"}, output_key="calendar"))
        steps.append(PlanStep(id="step_2", tool="verify_coverage", depends_on=("step_1",)))
        complexity = "aggregate" if calendar_tool == "count_calendar_events" else "simple"
        return QueryPlan(question=request.question, complexity=complexity, steps=tuple(steps), planner="fallback", warnings=(warning,) if warning else ())

    steps.append(PlanStep(id="step_1", tool="resolve_entities", inputs={"question": request.question}, output_key="subject"))
    next_id = 2
    needs_calendar = _needs_calendar(tokens, normalized)
    needs_policy = _needs_policy(tokens, normalized)
    needs_list = _needs_subject_list(tokens, normalized)
    guide_intent = _guide_intent_from_question(tokens, normalized)
    non_professor_guide_intent = _guide_intent_without_professors(tokens, normalized)
    guide_priority = _is_guide_priority_question(tokens, normalized)
    needs_exams = "exam" in hybrid_intents
    needs_schedule = "schedule" in hybrid_intents
    professor_query = "professors" in hybrid_intents
    if professor_query:
        guide_intent = "professors"
    needs_guide = "guide" in hybrid_intents or guide_priority or guide_intent != "general" or non_professor_guide_intent != "general" or bool(tokens & {"guia", "guias", "departamento", "departamentos"})
    needs_aggregate = bool(tokens & {"cuantas", "cuantos", "porcentaje", "total"})
    needs_compare = academic_course_comparison
    needs_rank = bool(tokens & {"ordena", "ordenar", "ranking", "mayor", "menor"}) or "mas cambios" in normalized
    needs_historical = academic_course_comparison or _needs_historical(tokens, normalized)

    if needs_policy:
        steps.append(PlanStep(id=f"step_{next_id}", tool="search_policy", inputs={"query": request.question, "intent": "policy"}, depends_on=("subject",)))
        next_id += 1
    if needs_calendar and not needs_policy:
        calendar_tool = "count_calendar_events" if needs_aggregate or bool(tokens & {"cuantos", "cuantas"}) else "search_calendar_events"
        steps.append(PlanStep(id=f"step_{next_id}", tool=calendar_tool, inputs={"query": _calendar_query(request.question, tokens, normalized), "intent": "calendar", "ignore_selected": True}, output_key="calendar"))
        next_id += 1
    if needs_exams:
        deps = () if _is_exam_listing_query(tokens, normalized) else ("subject",)
        steps.append(PlanStep(id=f"step_{next_id}", tool="search_exams", inputs={**{"query": _exam_query(request.question, tokens, normalized), "intent": "exam", "ignore_selected": _is_exam_listing_query(tokens, normalized)}, **course_inputs}, depends_on=deps))
        next_id += 1
    elif needs_list and needs_aggregate:
        steps.append(PlanStep(id=f"step_{next_id}", tool="count_subjects", inputs={"query": request.question, "intent": "count"}, depends_on=("subject",)))
        next_id += 1
    elif needs_list:
        tool = "search_related_subjects" if bool(tokens & {"relacionadas", "relacionados", "sobre"}) else "list_subjects"
        steps.append(PlanStep(id=f"step_{next_id}", tool=tool, inputs={"query": request.question, "intent": "list"}, depends_on=("subject",)))
        next_id += 1
    if needs_schedule:
        steps.append(PlanStep(id=f"step_{next_id}", tool="search_schedules", inputs={**{"query": request.question, "intent": "schedule"}, **course_inputs}, depends_on=("subject",)))
        next_id += 1
    if guide_intent == "professors":
        steps.append(PlanStep(id=f"step_{next_id}", tool="get_subject_professors", inputs={**{"query": request.question}, **course_inputs}, depends_on=("subject",)))
        next_id += 1
        if non_professor_guide_intent != "general" or bool(tokens & {"guia", "guias", "departamento", "departamentos"}):
            guide_inputs = {
                "query": request.question,
                "intent": non_professor_guide_intent if non_professor_guide_intent != "general" else "professors",
                **course_inputs,
            }
            steps.append(PlanStep(id=f"step_{next_id}", tool="search_guides", inputs=guide_inputs, depends_on=("subject",)))
            next_id += 1
    elif needs_guide or not (needs_exams or needs_schedule or needs_calendar or needs_list):
        steps.append(PlanStep(id=f"step_{next_id}", tool="search_guides", inputs={**{"query": request.question, "intent": guide_intent}, **course_inputs}, depends_on=("subject",)))
        next_id += 1
    if needs_compare:
        deps = tuple(step.id for step in steps if step.tool != "resolve_entities")
        compare_inputs = {"comparison_axis": "academic_course"} if academic_course_comparison else {}
        steps.append(PlanStep(id=f"step_{next_id}", tool="compare", inputs=compare_inputs, depends_on=deps))
        next_id += 1
    if needs_aggregate:
        deps = tuple(step.id for step in steps if step.tool != "resolve_entities")
        if deps and steps[-1].tool not in {"count_subjects", "count_calendar_events"}:
            steps.append(PlanStep(id=f"step_{next_id}", tool="aggregate", depends_on=deps))
            next_id += 1
    if needs_rank:
        deps = tuple(step.id for step in steps if step.tool != "resolve_entities")
        steps.append(PlanStep(id=f"step_{next_id}", tool="rank", depends_on=deps))
        next_id += 1
    steps.append(PlanStep(id=f"step_{next_id}", tool="verify_coverage", depends_on=tuple(step.id for step in steps)))
    complexity = "composite" if len(steps) > 3 else "simple"
    if needs_historical:
        complexity = "historical"
    elif needs_compare:
        complexity = "comparative"
    elif needs_aggregate:
        complexity = "aggregate"
    return QueryPlan(question=request.question, complexity=complexity, steps=tuple(steps), planner="fallback", warnings=(warning,) if warning else ())


def _deterministic_academic_plan(request: EngineRequest) -> QueryPlan | None:
    normalized = normalize_text(request.question)
    tokens = set(tokenize(request.question))
    hybrid_intents = _hybrid_intents(tokens, normalized)
    if _needs_deadline_policy(tokens, normalized):
        return fallback_plan(request, warning=None)
    if _looks_current_course_question(tokens, normalized) or _looks_titulacion_question(tokens, normalized):
        return fallback_plan(request, warning=None)
    if _needs_calendar(tokens, normalized) and not _needs_policy(tokens, normalized):
        return fallback_plan(request, warning=None)
    if _needs_policy(tokens, normalized):
        return None
    if len(hybrid_intents) >= 2:
        return fallback_plan(request, warning=None)
    if _is_guide_priority_question(tokens, normalized) and not (_has_official_exam_request(normalized) or _has_schedule_request(tokens, normalized)):
        return fallback_plan(request, warning=None)
    if _needs_exams(tokens, normalized):
        return fallback_plan(request, warning=None)
    if _looks_schedule_question(tokens, normalized):
        return fallback_plan(request, warning=None)
    if _guide_intent_from_question(tokens, normalized) != "general" or _guide_intent_without_professors(tokens, normalized) != "general":
        return fallback_plan(request, warning=None)
    if _needs_subject_list(tokens, normalized):
        return fallback_plan(request, warning=None)
    return None


def _static_app_info_plan(request: EngineRequest, *, warning: str | None) -> QueryPlan:
    step = PlanStep(id="step_1", tool="answer_static_app_info", inputs={"query": request.question})
    return QueryPlan(
        question=request.question,
        complexity="simple",
        steps=(step,),
        planner="fallback",
        warnings=(warning,) if warning else (),
    )


def _looks_static_question(question: str) -> bool:
    return answer_basic_question(question) is not None


def _looks_current_course_question(tokens: set[str], normalized: str) -> bool:
    return "curso academico actual" in normalized or ("curso" in tokens and "actual" in tokens)


def _looks_titulacion_question(tokens: set[str], normalized: str) -> bool:
    return bool(tokens & {"titulacion", "titulaciones", "grados"} or "que grados" in normalized) and not bool(tokens & {"asignatura", "asignaturas", "examen", "horario", "guia", "evaluacion", "competencias", "bibliografia"})


def _needs_calendar(tokens: set[str], normalized: str) -> bool:
    return (
        bool(tokens & {"actas", "tfe", "tfg", "tfm", "festivos", "festivo", "lectivos", "lectivo", "calendario", "especial", "especiales"})
        or "cierre de actas" in normalized
        or "dias no lectivos" in normalized
        or "dias especiales" in normalized
    )


def _needs_calendar_count(tokens: set[str], normalized: str) -> bool:
    return bool(tokens & {"cuantos", "cuantas", "numero", "total"}) and (
        "dias" in tokens or "dia" in tokens or "lectivos" in tokens or "lectivo" in tokens
    )


def _needs_policy(tokens: set[str], normalized: str) -> bool:
    if _is_calendar_closure_query(tokens, normalized) or _is_calendar_day_query(tokens, normalized):
        return False
    if _is_calendar_tfe_query(tokens, normalized) and not _has_policy_detail(tokens):
        return False
    if tokens & {"matricula", "matrícula", "normativa", "reglamento", "solicitud", "plazo", "plazos", "adaptacion", "anulacion", "movilidad", "compensacion"}:
        return not bool(tokens & {"asignatura", "asignaturas"})
    return any(
        phrase in normalized
        for phrase in (
            "cambio de grupo",
            "ano de gracia",
            "año de gracia",
            "tribunal de compensacion",
            "ampliacion de matricula",
            "modificacion de matricula",
            "abandono del doble grado",
        )
    )


def _needs_deadline_policy(tokens: set[str], normalized: str) -> bool:
    if _is_calendar_closure_query(tokens, normalized) or _is_calendar_day_query(tokens, normalized):
        return False
    if _is_calendar_tfe_query(tokens, normalized) and not _has_policy_detail(tokens):
        return False
    return is_deadline_query(normalized) or _needs_policy(tokens, normalized)


def _needs_document_compare(tokens: set[str], normalized: str) -> bool:
    if not (tokens & {"diferencia", "diferencias", "compara", "comparar"} or "que diferencia" in normalized):
        return False
    return bool(
        tokens & {"grado", "grados", "master", "masteres", "nuevo", "ingreso", "adaptacion", "antiguas", "antiguos", "matricula", "plazos"}
    )


def _needs_subject_list(tokens: set[str], normalized: str) -> bool:
    if not bool(tokens & {"asignatura", "asignaturas"}):
        return False
    if bool(tokens & {"examen", "examenes", "horario", "horarios", "aula", "aulas"}):
        return bool(tokens & {"con", "tienen", "tiene", "estan", "están", "mencionan", "usan", "comparten"})
    return True


def _needs_exams(tokens: set[str], normalized: str) -> bool:
    if _needs_calendar(tokens, normalized):
        return False
    if _is_guide_priority_question(tokens, normalized) and not _has_official_exam_request(normalized):
        return False
    return bool(tokens & {"examen", "examenes", "convocatoria", "convocatorias", "junio", "febrero", "julio", "septiembre", "noviembre", "diciembre"}) or "cuando me examino" in normalized


def _hybrid_intents(tokens: set[str], normalized: str) -> set[str]:
    intents: set[str] = set()
    if _needs_calendar(tokens, normalized) and not _needs_policy(tokens, normalized):
        intents.add("calendar")
    if _has_exam_request(tokens, normalized):
        intents.add("exam")
    if _has_schedule_request(tokens, normalized):
        intents.add("schedule")
    if _has_guide_request(tokens, normalized):
        intents.add("guide")
    if _looks_professor_question(tokens, normalized) or _has_explicit_professor_request(tokens, normalized):
        intents.add("professors")
    return intents


def _has_exam_request(tokens: set[str], normalized: str) -> bool:
    if _needs_calendar(tokens, normalized):
        return False
    if "cuando podria examinarme" in normalized or "cuando podria examinar" in normalized:
        return True
    if _has_guide_request(tokens, normalized) and not _has_official_exam_request(normalized):
        return bool(
            re.search(r"\b(?:con|dame|quiero|busca|lista|resume)\s+(?:los\s+|las\s+)?examen(?:es)?\b", normalized)
            or "examen horario" in normalized
            or " y examenes" in normalized
            or normalized.endswith(" examenes")
        )
    if tokens & {"examen", "examenes"}:
        return True
    if _has_official_exam_request(normalized):
        return True
    if tokens & {"convocatoria", "convocatorias", "junio", "febrero", "julio", "septiembre", "noviembre", "diciembre"} and not _has_guide_request(tokens, normalized):
        return True
    return False


def _has_guide_request(tokens: set[str], normalized: str) -> bool:
    if _guide_intent_without_professors(tokens, normalized) != "general":
        return True
    return any(
        phrase in normalized
        for phrase in (
            "que dice la guia",
            "segun la guia",
            "guia docente",
            "sistema de evaluacion",
            "criterios de evaluacion",
            "forma de evaluacion",
            "como se evalua",
            "como es su evaluacion",
            "como me califican",
            "trabajo autonomo",
            "nota minima",
            "hacer media",
            "evaluacion unica",
            "convocatoria ii",
            "uso de moviles",
        )
    )


def _looks_schedule_question(tokens: set[str], normalized: str) -> bool:
    if _needs_calendar(tokens, normalized):
        return False
    if _needs_exams(tokens, normalized):
        return False
    if tokens & {"horario", "horarios", "aula", "aulas", "turno", "turnos"}:
        return True
    if tokens & {"lunes", "martes", "miercoles", "jueves", "viernes"}:
        return True
    return any(
        phrase in normalized
        for phrase in (
            "donde se da",
            "donde se imparte",
            "en que aula",
            "que dias",
            "en que dias",
            "dias se imparte",
            "a que hora",
            "hora empieza",
            "hora de",
        )
    )


def _is_calendar_closure_query(tokens: set[str], normalized: str) -> bool:
    return "cierre de actas" in normalized or "actas" in tokens


def _is_calendar_tfe_query(tokens: set[str], normalized: str) -> bool:
    return bool(tokens & {"tfe", "tfg", "tfm"}) and bool(tokens & {"plazo", "plazos", "fecha", "fechas", "calendario", "curso"})


def _is_calendar_day_query(tokens: set[str], normalized: str) -> bool:
    return (
        bool(tokens & {"festivo", "festivos", "lectivo", "lectivos", "especial", "especiales"})
        or "dias no lectivos" in normalized
        or "dias especiales" in normalized
    )


def _has_policy_detail(tokens: set[str]) -> bool:
    return bool(
        tokens
        & {
            "solicitar",
            "solicitud",
            "documentacion",
            "documentación",
            "via",
            "vía",
            "condicion",
            "condiciones",
            "procedimiento",
            "tramite",
            "trámite",
            "requisito",
            "requisitos",
            "formalizar",
            "aportar",
            "resolucion",
            "resolución",
        }
    )


def _needs_historical(tokens: set[str], normalized: str) -> bool:
    return bool(tokens & {"historico", "historicos", "evolucionado", "evolucion", "cambiaron", "cambios"}) or "a lo largo de los cursos" in normalized or "entre 2023" in normalized


def _guide_intent_from_tokens(tokens: set[str]) -> str:
    return _guide_intent_from_question(tokens, "")


def _guide_intent_from_question(tokens: set[str], normalized: str) -> str:
    if tokens & {"guia", "guias"}:
        if tokens & {"evaluacion", "evalua", "evaluar", "practicas", "continua", "minima", "minimo", "peso", "media", "condicion", "condiciones", "califican", "calificacion"}:
            return "evaluation"
        if "bibliografia" in tokens:
            return "bibliography"
        if tokens & {"competencia", "competencias"}:
            return "competencies"
        if tokens & {"metodologia", "metodologias", "metodo", "metodos"}:
            return "methodology"
        if tokens & {"temario", "contenido", "contenidos", "parte", "incluye"}:
            return "contents"
        if tokens & {"movil", "moviles", "software", "herramienta", "herramientas"}:
            return "software_tools"
        return "general"
    if tokens & {"metodologia", "metodologias", "metodo", "metodos"}:
        return "methodology"
    if _has_professor_or_coordinator_tokens(tokens, ""):
        return "professors"
    if tokens & {"departamento", "departamentos"}:
        return "professors"
    if tokens & {"evaluacion", "evalua", "evaluar", "practicas", "continua", "minima", "minimo", "peso", "media", "condicion", "condiciones", "califican", "calificacion"}:
        return "evaluation"
    if "hacer media" in normalized or "nota minima" in normalized or "nota minimo" in normalized or "evaluacion unica" in normalized or "forma de evaluacion" in normalized or "como me califican" in normalized:
        return "evaluation"
    if "bibliografia" in tokens:
        return "bibliography"
    if tokens & {"competencia", "competencias"}:
        return "competencies"
    if tokens & {"matlab", "software", "herramienta", "herramientas"}:
        return "software_tools"
    if tokens & {"temario", "contenido", "contenidos", "parte", "incluye"}:
        return "contents"
    if tokens & {"recomendacion", "recomendaciones", "recomienda", "previa", "previas"}:
        return "recommendations"
    if tokens & {"movil", "moviles"}:
        return "software_tools"
    return "general"


def _guide_intent_without_professors(tokens: set[str], normalized: str = "") -> str:
    if tokens & {"metodologia", "metodologias", "metodo", "metodos"}:
        return "methodology"
    if tokens & {"evaluacion", "evalua", "evaluar", "practicas", "continua", "minima", "minimo", "peso", "media", "condicion", "condiciones", "califican", "calificacion"}:
        return "evaluation"
    if "hacer media" in normalized or "nota minima" in normalized or "evaluacion unica" in normalized or "forma de evaluacion" in normalized or "como me califican" in normalized:
        return "evaluation"
    if "bibliografia" in tokens:
        return "bibliography"
    if tokens & {"competencia", "competencias"}:
        return "competencies"
    if tokens & {"matlab", "software", "herramienta", "herramientas"}:
        return "software_tools"
    if tokens & {"temario", "contenido", "contenidos", "parte", "incluye"}:
        return "contents"
    if tokens & {"recomendacion", "recomendaciones", "recomienda", "previa", "previas"}:
        return "recommendations"
    if tokens & {"movil", "moviles"}:
        return "software_tools"
    return "general"


def _is_guide_priority_question(tokens: set[str], normalized: str) -> bool:
    intent = _guide_intent_without_professors(tokens, normalized)
    if intent != "general":
        return True
    return any(
        phrase in normalized
        for phrase in (
            "que dice la guia",
            "segun la guia",
            "guia docente",
            "sistema de evaluacion",
            "criterios de evaluacion",
            "nota minima",
            "hacer media",
            "peso de practicas",
            "evaluacion unica",
            "convocatoria ii",
            "uso de moviles",
            "parte de informatica incluye",
        )
    )


def _has_official_exam_request(normalized: str) -> bool:
    return any(
        phrase in normalized
        for phrase in (
            "cuando es el examen",
            "cuando son los examenes",
            "que dia es el examen",
            "fecha de examen",
            "fechas de examenes",
            "a que hora es el examen",
            "en que aula es el examen",
            "examenes oficiales",
        )
    )


def _has_schedule_request(tokens: set[str], normalized: str) -> bool:
    if _has_official_exam_request(normalized):
        return False
    explicit_schedule = bool(tokens & {"horario", "horarios", "aula", "aulas", "turno", "turnos"}) or any(
        phrase in normalized
        for phrase in (
            "donde se da",
            "donde se imparte",
            "en que aula",
            "a que hora empieza",
        )
    )
    if _needs_calendar(tokens, normalized) and not explicit_schedule:
        return False
    return explicit_schedule or any(
        phrase in normalized
        for phrase in (
            "que dias",
            "en que dias",
        )
    )


def _calendar_query(question: str, tokens: set[str], normalized: str) -> str:
    if tokens & {"tfe", "tfg", "tfm"}:
        kind = "tfe" if "tfe" in tokens else "tfg" if "tfg" in tokens else "tfm"
        return f"plazos de {kind}"
    if "cierre de actas" in normalized or "actas" in tokens:
        month = _month_in_tokens(tokens)
        return f"cierre de actas {month}".strip()
    return question


def _exam_query(question: str, tokens: set[str], normalized: str) -> str:
    if _is_exam_listing_query(tokens, normalized):
        parts = ["lista los examenes"]
        month = _month_in_tokens(tokens)
        if month:
            parts.append(month)
        if "primera convocatoria" in normalized or ("primera" in tokens and "convocatoria" in tokens):
            parts.append("primera convocatoria")
        elif "segunda convocatoria" in normalized or ("segunda" in tokens and "convocatoria" in tokens):
            parts.append("segunda convocatoria")
        elif "tercera convocatoria" in normalized or "extraordinaria" in tokens:
            parts.append("convocatoria extraordinaria")
        if "primer" in tokens or "primero" in tokens:
            parts.append("primero")
        elif "segundo" in tokens:
            parts.append("segundo")
        elif "tercero" in tokens:
            parts.append("tercero")
        if "primer cuatrimestre" in normalized:
            parts.append("primer cuatrimestre")
        elif "segundo cuatrimestre" in normalized:
            parts.append("segundo cuatrimestre")
        degree_match = re.search(
            r"\b(?:del|de la|de|en el)\s+((?:doble\s+)?grado.+?)(?=\s+(?:y\s+(?:evaluacion|como|que dice|competencias|bibliografia|metodologia|temario|horario|aula|examen)|con\s+|como\b|explica\b|dame\b|resume\b)|$)",
            normalized,
        )
        if degree_match:
            parts.append("del " + degree_match.group(1).strip())
        return " ".join(parts)
    return question


def _is_exam_listing_query(tokens: set[str], normalized: str) -> bool:
    return bool(tokens & {"examenes"}) and (
        bool(tokens & {"junio", "febrero", "julio", "noviembre", "diciembre", "primero", "primer", "segundo", "tercero", "cuatrimestre"})
        or "primer cuatrimestre" in normalized
        or "segundo cuatrimestre" in normalized
    )


def _month_in_tokens(tokens: set[str]) -> str:
    for month in ("febrero", "junio", "julio", "noviembre", "diciembre", "septiembre", "octubre", "mayo"):
        if month in tokens:
            return month
    return ""


def _looks_professor_question(tokens: set[str], normalized: str) -> bool:
    if "guia docente" in normalized or "guias docentes" in normalized or tokens & {"guia", "guias"}:
        return False
    if tokens & {"metodologia", "metodologias", "metodo", "metodos"} or "metodologia docente" in normalized:
        return False
    return _has_professor_or_coordinator_tokens(tokens, normalized)


def _has_professor_or_coordinator_tokens(tokens: set[str], normalized: str) -> bool:
    return (
        bool(
            tokens
            & {
                "profesor",
                "profesores",
                "profesorado",
                "coordinador",
                "coordinadora",
                "coordinadores",
                "coordina",
                "departamento",
                "departamentos",
            }
        )
        or "quien da" in normalized
        or "quien imparte" in normalized
        or "quien coordina" in normalized
        or "quien es el coordinador" in normalized
        or "quien es la coordinadora" in normalized
    )


def _has_explicit_professor_request(tokens: set[str], normalized: str) -> bool:
    return (
        bool(
            tokens
            & {
                "profesor",
                "profesores",
                "profesorado",
                "coordinador",
                "coordinadora",
                "coordinadores",
                "coordina",
            }
        )
        or "quien da" in normalized
        or "quien imparte" in normalized
        or "quien coordina" in normalized
        or "quien es el coordinador" in normalized
        or "quien es la coordinadora" in normalized
    )


def _looks_academic_course_comparison(question: str, tokens: set[str], normalized: str) -> bool:
    return looks_academic_course_comparison(question)


def _academic_course_comparison_inputs(question: str) -> dict[str, object]:
    return course_comparison_inputs(question)


def _extract_academic_courses(question: str) -> tuple[str, ...]:
    return extract_academic_courses(question)
