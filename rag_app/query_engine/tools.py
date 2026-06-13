from __future__ import annotations

import re
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from rag_app.basic_answers import answer_basic_question
from rag_app.academic_course_comparison import UNSUPPORTED_COMPARISON_MESSAGE, extract_academic_courses
from rag_app.clarification import ClarificationRequest
from rag_app.config import DEFAULT_CHROMA_COLLECTION, DEFAULT_CHROMA_PERSIST_DIR, DEFAULT_SEMANTIC_MANIFEST_PATH
from rag_app.embeddings import EmbeddingSpec, default_embedding_spec
from rag_app.entity_filters import extract_subject_code, infer_titulacion_nombre
from rag_app.entity_resolution import resolve_entities as resolve_academic_entities
from rag_app.course_filters import available_academic_courses
from rag_app.guide_professors import GuideContext, default_academic_course, extract_requested_courses, find_professors_for_context
from rag_app.query_engine.models import Evidence, ToolResult
from rag_app.query_filters import build_semantic_filter_plan
from rag_app.router import is_deadline_query
from rag_app.semantic import ChromaSemanticRetriever
from rag_app.tabular import TabularResult, TabularRetriever
from rag_app.text_utils import normalize_text, tokenize


ToolCallable = Callable[[dict[str, Any], "ToolContext"], ToolResult]


@dataclass(slots=True)
class ToolContext:
    question: str
    prior_results: dict[str, ToolResult] = field(default_factory=dict)
    semantic_top_k: int = 5
    tabular_limit: int = 25
    manifest_path: Path = DEFAULT_SEMANTIC_MANIFEST_PATH
    degree: str | None = None
    degree_year: str | None = None
    where_course: str | None = None
    where_codigo: str | None = None
    where_titulacion: str | None = None


@dataclass(slots=True, frozen=True)
class RegisteredTool:
    name: str
    description: str
    call: ToolCallable


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, name: str, description: str, call: ToolCallable) -> None:
        if name in self._tools:
            raise ValueError(f"Herramienta duplicada: {name}")
        self._tools[name] = RegisteredTool(name=name, description=description, call=call)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))

    def describe(self) -> list[dict[str, str]]:
        return [{"name": tool.name, "description": tool.description} for tool in self._tools.values()]

    def get(self, name: str) -> RegisteredTool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"Herramienta no registrada: {name}") from exc


def build_default_registry(
    *,
    chroma_persist_dir: Path = DEFAULT_CHROMA_PERSIST_DIR,
    chroma_collection: str = DEFAULT_CHROMA_COLLECTION,
    embedding_spec: EmbeddingSpec | None = None,
) -> ToolRegistry:
    tabular = TabularRetriever()
    semantic = ChromaSemanticRetriever(
        persist_dir=chroma_persist_dir,
        collection_name=chroma_collection,
        embedding_spec=embedding_spec or default_embedding_spec(),
    )
    registry = ToolRegistry()
    registry.register("answer_static_app_info", "Responde informacion basica sobre el asistente.", _static_app_info)
    registry.register("answer_unsupported_comparison", "Rechaza comparaciones entre busquedas distintas sin eje de curso academico.", _unsupported_comparison)
    registry.register("resolve_entities", "Detecta asignaturas, titulaciones, cursos y ambiguedades.", _resolve_entities)
    registry.register("get_current_academic_context", "Devuelve el curso academico activo de la base tabular.", _tabular_tool(tabular, "get_current_academic_context", "curso_actual"))
    registry.register("list_titulaciones", "Lista titulaciones disponibles en la base tabular.", _tabular_tool(tabular, "list_titulaciones", "titulaciones"))
    registry.register("list_subjects", "Lista asignaturas con filtros de titulacion, curso o cuatrimestre.", _tabular_tool(tabular, "list_subjects", "asignaturas"))
    registry.register("count_subjects", "Cuenta asignaturas con filtros estructurados.", _tabular_tool(tabular, "count_subjects", "conteo_asignaturas"))
    registry.register("search_related_subjects", "Busca asignaturas relacionadas por nombre o tema en la base tabular.", _tabular_tool(tabular, "search_related_subjects", "asignaturas_relacionadas"))
    registry.register("search_calendar_events", "Busca eventos de calendario, cierres de actas, TFE, festivos y dias especiales.", _tabular_tool(tabular, "search_calendar_events", "calendario"))
    registry.register("count_calendar_events", "Cuenta eventos o dias de calendario por filtros temporales.", _tabular_tool(tabular, "count_calendar_events", "conteo_calendario"))
    registry.register("search_subjects", "Alias legacy de list_subjects.", _tabular_tool(tabular, "list_subjects", "asignaturas"))
    registry.register("search_schedules", "Busca horarios, dias, turnos y aulas.", _tabular_tool(tabular, "search_schedules", "horarios"))
    registry.register("search_exams", "Busca examenes, convocatorias, fechas, horas y aulas.", _tabular_tool(tabular, "search_exams", "examenes"))
    registry.register("search_calendar", "Alias legacy de search_calendar_events.", _tabular_tool(tabular, "search_calendar_events", "calendario"))
    registry.register("get_subject_professors", "Extrae profesorado desde la guia docente exacta de una asignatura.", _professor_tool)
    registry.register("search_guides", "Busca contenido de guias docentes.", _semantic_tool(semantic, document_type="guia_docente"))
    registry.register("search_policy", "Busca normativa y plazos documentales.", _semantic_tool(semantic, document_type=None))
    registry.register("batch_search_guides", "Busca contenido de guias para varias entidades.", _batch_semantic_tool(semantic))
    registry.register("join", "Cruza resultados previos por codigo, asignatura, titulacion o curso.", _join_results)
    registry.register("compare", "Compara resultados previos y resume diferencias.", _compare_results)
    registry.register("aggregate", "Agrega filas o evidencias previas.", _aggregate_results)
    registry.register("rank", "Ordena resultados previos por criterios simples.", _rank_results)
    registry.register("verify_coverage", "Evalua si los pasos previos son suficientes para responder.", _verify_coverage_tool)
    return registry


def _static_app_info(inputs: dict[str, Any], context: ToolContext) -> ToolResult:
    answer = answer_basic_question(context.question)
    text = answer.text if answer else "Soy un asistente academico de la ETSI-UHU basado en datos recuperados."
    evidence = Evidence(kind="system", title="Informacion del asistente", text=text)
    return ToolResult(
        tool="answer_static_app_info",
        status="ok",
        summary="Informacion basica del asistente.",
        result_type="guide_section",
        intent="general",
        data={"answer": text},
        evidence=[evidence],
        quality="exact",
        coverage="complete",
    )


def _unsupported_comparison(inputs: dict[str, Any], context: ToolContext) -> ToolResult:
    evidence = Evidence(kind="system", title="Comparacion no soportada", text=UNSUPPORTED_COMPARISON_MESSAGE)
    return ToolResult(
        tool="answer_unsupported_comparison",
        status="ok",
        summary=UNSUPPORTED_COMPARISON_MESSAGE,
        result_type="general",
        intent="compare",
        data={"answer": UNSUPPORTED_COMPARISON_MESSAGE},
        evidence=[evidence],
        quality="exact",
        coverage="complete",
    )


def _resolve_entities(inputs: dict[str, Any], context: ToolContext) -> ToolResult:
    question = str(inputs.get("question") or context.question)
    course = str(inputs.get("course") or context.where_course or "") or None
    resolved = resolve_academic_entities(question, academic_course=course, manifest_path=context.manifest_path)
    titulacion = context.where_titulacion or context.degree or resolved.degree or infer_titulacion_nombre(question, manifest_path=context.manifest_path)
    candidates = [
        {
            "codigo": item.codigo,
            "nombre": item.nombre,
            "titulacion_nombre": item.titulacion_nombre,
            "curso_academico": item.curso_academico,
            "score": item.score,
            "reason": item.reason,
        }
        for item in resolved.subject_candidates()
    ]
    titulacion = titulacion or _infer_degree_from_candidates(question, candidates)
    if titulacion:
        degree_filtered = [item for item in candidates if _degree_matches(str(item.get("titulacion_nombre") or ""), titulacion)]
        if degree_filtered:
            candidates = degree_filtered
    selected_entities = [
        {
            "codigo": item.codigo,
            "nombre": item.nombre,
            "titulacion_nombre": item.titulacion_nombre,
            "curso_academico": item.curso_academico,
            "score": item.score,
            "reason": item.reason,
        }
        for item in resolved.selected_candidates()
        if not titulacion or _degree_matches(item.titulacion_nombre, titulacion)
    ]
    selected_candidate = selected_entities[0] if len(selected_entities) == 1 else None
    entities = {
        "codigo_asignatura": extract_subject_code(question) or (selected_candidate or {}).get("codigo"),
        "codigos_asignatura": [item.get("codigo") for item in selected_entities if item.get("codigo")],
        "nombre_asignatura": (selected_candidate or {}).get("nombre"),
        "titulacion_nombre": titulacion,
        "subject_candidates": candidates,
        "entity_status": resolved.entity_status,
        "entity_mode": resolved.mode,
        "requested_mentions": [
            item.mention.to_dict()
            for item in resolved.subjects
        ],
        "entity_matches": [item.to_dict() for item in resolved.subjects],
        "unresolved_mentions": [item.to_dict() for item in resolved.unresolved_mentions],
        "topic_mentions": [item.to_dict() for item in resolved.topics],
        "entity_trace": resolved.trace,
    }
    candidates = entities["subject_candidates"]
    if len(selected_entities) >= 2:
        multi_entities = selected_entities
    elif selected_entities and _single_selected_entity_absorbs_conjunction(question, selected_entities[0]):
        multi_entities = []
    else:
        multi_entities = _multi_entity_candidates(question, candidates)
    quality = "none"
    missing: list[str] = []
    result_type = "entity_resolution"
    if resolved.entity_status == "topic_only":
        quality = "exact"
    elif resolved.entity_status == "unresolved":
        quality = "none"
        missing.extend(item.get("text", "asignatura") for item in entities["unresolved_mentions"])
    elif resolved.entity_status == "ambiguous":
        quality = "ambiguous"
        missing.append("titulacion_nombre")
    elif multi_entities:
        quality = "exact"
        result_type = "multi_entity_resolution"
    elif selected_candidate or len(candidates) == 1 or entities["codigo_asignatura"]:
        quality = "exact"
    elif len(candidates) > 1:
        quality = "ambiguous"
        missing.append("titulacion_nombre")
    elif entities["titulacion_nombre"]:
        quality = "partial"
    status = "ok" if quality in {"exact", "ambiguous"} else "partial"
    return ToolResult(
        tool="resolve_entities",
        status=status,
        summary="Entidades academicas detectadas.",
        result_type=result_type,  # type: ignore[arg-type]
        intent="general",
        data={
            "candidates": candidates,
            "selected": selected_candidate or _single_candidate(entities),
            "selected_entities": multi_entities,
            "requested_mentions": entities["requested_mentions"],
            "entity_matches": entities["entity_matches"],
            "unresolved_mentions": entities["unresolved_mentions"],
            "topic_mentions": entities["topic_mentions"],
            "entity_trace": entities["entity_trace"],
            "entity_status": resolved.entity_status,
            "entity_mode": resolved.mode,
        },
        entities=entities,
        quality=quality,  # type: ignore[arg-type]
        missing=missing,
        coverage="complete" if quality == "exact" else "partial",
    )


def _tabular_tool(tabular: TabularRetriever, tool_name: str, intent_hint: str) -> ToolCallable:
    def call(inputs: dict[str, Any], context: ToolContext) -> ToolResult:
        intent = _tabular_intent(tool_name)
        requested_courses = _academic_courses_for_query(inputs, context)
        prior_subject_entities = _subject_entities_from_prior_rows(context)
        multi_entities = _selected_entities(context) or prior_subject_entities
        selected, ambiguity = _selected_subject(context)
        if ambiguity and not multi_entities and tool_name in {"search_schedules", "search_exams"}:
            return _clarification_result(tool_name, intent, ambiguity)
        query = _query_with_hint(context.question, inputs, intent_hint, selected)
        titulacion = (
            inputs.get("titulacion_nombre")
            or (None if inputs.get("ignore_selected") else (selected or {}).get("titulacion_nombre"))
            or (None if inputs.get("ignore_selected") else _titulacion_from_prior_resolution(context))
            or context.where_titulacion
            or context.degree
        )
        titulacion = _normalize_tabular_degree_name(str(titulacion or "")) or None
        try:
            if multi_entities and tool_name in {"search_schedules", "search_exams"}:
                results = []
                per_entity_limit = max(3, int(inputs.get("limit") or context.tabular_limit))
                for entity in multi_entities[: int(inputs.get("entity_limit") or context.tabular_limit)]:
                    entity_query = _query_with_hint(context.question, inputs, intent_hint, entity)
                    entity_degree = (
                        inputs.get("titulacion_nombre")
                        or entity.get("titulacion_nombre")
                        or _titulacion_from_prior_resolution(context)
                        or context.where_titulacion
                        or context.degree
                    )
                    entity_degree = _normalize_tabular_degree_name(str(entity_degree or "")) or None
                    if requested_courses:
                        for course in requested_courses:
                            course_results = tabular.retrieve(
                                entity_query,
                                limit=per_entity_limit,
                                titulacion_nombre=str(entity_degree or "") or None,
                                preferred_course_level=str(inputs.get("course_level") or inputs.get("curso") or context.degree_year or "") or None,
                                academic_course=course,
                            )
                            results.extend(_with_course_on_tabular_results(course_results, course))
                    else:
                        results.extend(
                            tabular.retrieve(
                                entity_query,
                                limit=per_entity_limit,
                                titulacion_nombre=str(entity_degree or "") or None,
                                preferred_course_level=str(inputs.get("course_level") or inputs.get("curso") or context.degree_year or "") or None,
                                academic_course=str(inputs.get("academic_course") or context.where_course or "") or None,
                            )
                        )
            elif requested_courses:
                results = []
                for course in requested_courses:
                    course_results = tabular.retrieve(
                        query,
                        limit=int(inputs.get("limit") or context.tabular_limit),
                        titulacion_nombre=str(titulacion or "") or None,
                        preferred_course_level=str(inputs.get("course_level") or inputs.get("curso") or context.degree_year or "") or None,
                        academic_course=course,
                    )
                    results.extend(_with_course_on_tabular_results(course_results, course))
            else:
                results = tabular.retrieve(
                    query,
                    limit=int(inputs.get("limit") or context.tabular_limit),
                    titulacion_nombre=str(titulacion or "") or None,
                    preferred_course_level=str(inputs.get("course_level") or inputs.get("curso") or context.degree_year or "") or None,
                    academic_course=str(inputs.get("academic_course") or context.where_course or "") or None,
                )
        except Exception as exc:
            return ToolResult(tool=tool_name, status="failed", result_type="no_evidence", intent=intent, error=str(exc), warnings=[str(exc)], quality="none", coverage="insufficient")
        return _tabular_results_to_tool_result(
            tool_name,
            results,
            intent=intent,
            selected=None if inputs.get("ignore_selected") else selected,
            selected_entities=[] if inputs.get("ignore_selected") else multi_entities,
            requested_courses=requested_courses,
            question=context.question,
            manifest_path=context.manifest_path,
        )

    return call


def _query_with_hint(question: str, inputs: dict[str, Any], intent_hint: str, selected: dict[str, Any] | None = None) -> str:
    explicit = str(inputs.get("query") or "").strip()
    if inputs.get("ignore_selected") and explicit:
        return explicit
    selected_name = str((selected or {}).get("nombre") or (selected or {}).get("nombre_asignatura") or "").strip()
    selected_code = str((selected or {}).get("codigo") or (selected or {}).get("codigo_asignatura") or "").strip()
    subject = str(inputs.get("subject") or inputs.get("nombre_asignatura") or "").strip()
    if explicit and not selected_name and intent_hint not in {"curso_actual"}:
        return explicit
    course = str(inputs.get("academic_course") or "").strip()
    course_level = str(inputs.get("course_level") or inputs.get("curso") or "").strip()
    cuatrimestre = str(inputs.get("cuatrimestre") or "").strip()
    convocatoria = str(inputs.get("convocatoria") or "").strip()
    weekday = str(inputs.get("weekday") or inputs.get("dia_semana") or "").strip()
    month = str(inputs.get("month") or inputs.get("mes") or "").strip()
    if intent_hint == "curso_actual":
        prefix = "curso academico mas reciente cargado"
    elif intent_hint == "titulaciones":
        prefix = "lista las titulaciones"
    elif intent_hint == "conteo_asignaturas":
        prefix = "cuantas asignaturas hay"
    elif intent_hint == "conteo_calendario":
        prefix = "cuantos dias de calendario hay"
    elif intent_hint == "asignaturas_relacionadas":
        prefix = "asignaturas relacionadas"
    elif intent_hint == "examenes":
        prefix = "lista los examenes"
    elif intent_hint == "horarios":
        prefix = "que horarios hay"
    elif intent_hint == "calendario":
        prefix = "calendario academico"
    else:
        prefix = "lista asignaturas"
    parts = [prefix, selected_name or selected_code or subject, question if not selected_name else ""]
    if course:
        parts.append(f"en el curso {course}")
    if course_level:
        parts.append(f"curso {course_level}")
    if cuatrimestre:
        parts.append(f"{cuatrimestre} cuatrimestre")
    if convocatoria:
        parts.append(f"convocatoria {convocatoria}")
    if weekday:
        parts.append(weekday)
    if month:
        parts.append(month)
    return " ".join(part for part in parts if part)


def _tabular_results_to_tool_result(
    tool: str,
    results: list[TabularResult],
    *,
    intent: str,
    selected: dict[str, Any] | None,
    selected_entities: list[dict[str, Any]] | None = None,
    requested_courses: tuple[str, ...] = (),
    question: str = "",
    manifest_path: Path = DEFAULT_SEMANTIC_MANIFEST_PATH,
) -> ToolResult:
    rows: list[dict[str, Any]] = []
    evidence: list[Evidence] = []
    selected_entities = selected_entities or []
    for result in results:
        result_rows = [_normalize_tabular_row(dict(row), tool) for row in result.rows]
        if selected:
            result_rows = [row for row in result_rows if _row_matches_subject(row, selected)]
        elif selected_entities:
            result_rows = [row for row in result_rows if any(_row_matches_subject(row, entity) for entity in selected_entities)]
        result_rows = [row for row in result_rows if _row_has_required_fields(row, tool)]
        rows.extend(result_rows)
        evidence.append(Evidence(kind="tabular", title=result.title, rows=result_rows, metadata={"row_count": len(result_rows)}))
    covered_courses = _covered_courses_from_rows(rows)
    missing_courses = [course for course in requested_courses if course not in covered_courses]
    source_missing_courses: list[str] = []
    retrieval_missing_courses = list(missing_courses)
    if rows and requested_courses and tool in {"search_schedules", "search_exams"} and (selected or selected_entities):
        source_missing_courses = list(missing_courses)
        retrieval_missing_courses = []
    status = "ok" if rows and not retrieval_missing_courses else "partial"
    summary = f"{len(rows)} filas tabulares recuperadas." if rows else "No se encontraron filas tabulares."
    result_type = _result_type_for_tool(tool)
    data_key = {
        "academic_context": "context",
        "titulacion_list": "degrees",
        "schedule": "schedules",
        "exam": "exams",
        "subject_list": "subjects",
        "subject_count": "counts",
        "calendar_event": "events",
        "calendar_count": "counts",
    }.get(result_type, "rows")
    data_value: Any
    if result_type == "academic_context":
        data_value = rows[0] if rows else {}
    elif result_type in {"subject_count", "calendar_count"}:
        data_value = rows
    else:
        data_value = rows
    exact_tabular_match = bool(
        rows
        and (
            selected
            or selected_entities
            or result_type in {"academic_context", "titulacion_list", "subject_count", "calendar_event", "calendar_count"}
            or (tool == "search_schedules" and _schedule_rows_match_question(rows, question, manifest_path=manifest_path))
            or (tool == "search_exams" and _exam_rows_match_question(rows, question, manifest_path=manifest_path))
        )
    )
    return ToolResult(
        tool=tool,
        status=status,
        summary=summary,
        result_type=result_type,  # type: ignore[arg-type]
        intent=intent,  # type: ignore[arg-type]
        data={
            data_key: data_value,
            **_course_coverage_payload(
                requested_courses,
                covered_courses,
                missing_courses,
                source_missing_courses=source_missing_courses,
                retrieval_missing_courses=retrieval_missing_courses,
            ),
        },
        rows=rows,
        evidence=[item for item in evidence if item.rows],
        quality="exact" if rows and not missing_courses and exact_tabular_match else "broad" if rows else "none",
        missing=[*retrieval_missing_courses] if retrieval_missing_courses else [] if rows else [intent],
        coverage="complete" if rows and not retrieval_missing_courses else "partial" if rows else "insufficient",
    )


def _schedule_rows_match_question(rows: list[dict[str, Any]], question: str, *, manifest_path: Path) -> bool:
    normalized_question = normalize_text(question)
    if not normalized_question:
        return False
    expected_degree = infer_titulacion_nombre(question, manifest_path=manifest_path)
    for row in rows:
        subject = normalize_text(str(row.get("nombre_asignatura") or row.get("asignatura") or row.get("nombre") or ""))
        subject_tokens = [token for token in subject.split() if len(token) > 2 and token not in {"del", "las", "los", "para"}]
        if not subject_tokens or not all(token in normalized_question for token in subject_tokens):
            return False
        row_degree = str(row.get("titulacion_nombre") or row.get("titulacion") or "")
        if expected_degree and row_degree and not _degree_matches(row_degree, expected_degree):
            return False
    return True


def _exam_rows_match_question(rows: list[dict[str, Any]], question: str, *, manifest_path: Path) -> bool:
    normalized_question = normalize_text(question)
    if not normalized_question:
        return False
    expected_degree = infer_titulacion_nombre(question, manifest_path=manifest_path)
    if expected_degree:
        for row in rows:
            row_degree = str(row.get("titulacion_nombre") or row.get("titulacion") or "")
            if row_degree and not _degree_matches(row_degree, expected_degree):
                return False
    for row in rows:
        subject = normalize_text(str(row.get("nombre_asignatura") or row.get("asignatura") or row.get("nombre") or ""))
        subject_tokens = [token for token in subject.split() if len(token) > 2 and token not in {"del", "las", "los", "para"}]
        if subject_tokens and all(token in normalized_question for token in subject_tokens):
            return True
    general_listing = bool(
        {"examenes", "fechas", "lista", "listame"} & set(tokenize(question))
        and (
            {"primero", "primer", "segundo", "tercero", "cuarto", "curso", "cuatrimestre"} & set(tokenize(question))
            or {"febrero", "junio", "julio", "noviembre", "diciembre", "convocatoria", "convocatorias"} & set(tokenize(question))
        )
    )
    return general_listing


def _professor_tool(inputs: dict[str, Any], context: ToolContext) -> ToolResult:
    requested_courses = _academic_courses_for_query(inputs, context)
    unresolved = _unresolved_required_subject(context)
    if unresolved:
        return _unresolved_subject_result("get_subject_professors", "professors", unresolved, context=context, requested_courses=requested_courses)
    entities = _dedupe_logical_entities(_selected_entities(context) or _subject_entities_from_prior_rows(context))
    selected, ambiguity = _selected_subject(context)
    if ambiguity and not entities:
        return _clarification_result("get_subject_professors", "professors", ambiguity)
    if not entities and selected:
        entities = _dedupe_logical_entities([selected])
    if not entities:
        return ToolResult(
            tool="get_subject_professors",
            status="partial",
            summary="No hay una asignatura exacta resuelta para buscar profesorado.",
            result_type="insufficient",
            intent="professors",
            quality="none",
            missing=["asignatura"],
            coverage="insufficient",
        )
    courses = requested_courses or _academic_courses_for_professor_query(inputs, context, entities)
    rows: list[dict[str, Any]] = []
    evidence: list[Evidence] = []
    guides: list[dict[str, Any]] = []
    warnings: list[str] = []
    for entity in entities:
        guide_context = GuideContext(
            subject=str(entity.get("nombre") or entity.get("nombre_asignatura") or ""),
            degree=str(entity.get("titulacion_nombre") or context.where_titulacion or context.degree or ""),
            code=str(entity.get("codigo") or entity.get("codigo_asignatura") or ""),
            academic_courses=courses,
        )
        for result in find_professors_for_context(guide_context, manifest_path=context.manifest_path):
            guide_data = result.to_dict()
            guides.append(guide_data)
            warnings.extend(result.warnings)
            for professor in result.professors:
                row = professor.to_dict()
                row.update(
                    {
                        "curso_academico": result.course,
                        "codigo_asignatura": result.code,
                        "nombre_asignatura": result.subject,
                        "titulacion_nombre": result.degree,
                        "source_url": result.source_url,
                    }
                )
                rows.append(row)
            if result.raw_block:
                evidence.append(
                    Evidence(
                        kind="derived",
                        title=f"{result.code} - {result.subject} - Datos del profesorado - {result.course}",
                        text=result.raw_block,
                        metadata={
                            "curso_academico": result.course,
                            "codigo_asignatura": result.code,
                            "nombre_asignatura": result.subject,
                            "titulacion_nombre": result.degree,
                            "source_path": result.source_path,
                            "professor_count": len(result.professors),
                        },
                        rows=[
                            {
                                **professor.to_dict(),
                                "curso_academico": result.course,
                                "codigo_asignatura": result.code,
                                "nombre_asignatura": result.subject,
                                "titulacion_nombre": result.degree,
                            }
                            for professor in result.professors
                        ],
                        source_url=result.source_url,
                    )
                )
    covered_courses = _covered_courses_from_rows(rows)
    source_missing_courses = [
        _normalize_academic_course(str(item.get("curso_academico") or ""))
        for item in guides
        if item.get("curso_academico") and not item.get("source_path")
    ]
    retrieval_missing_courses = [
        course
        for course in courses
        if course not in covered_courses and course not in source_missing_courses
    ]
    missing_courses = [*source_missing_courses, *retrieval_missing_courses]
    has_professors = bool(rows)
    has_raw = any(item.get("raw_block") for item in guides)
    status = "ok" if has_professors and not retrieval_missing_courses else "partial"
    quality = "exact" if has_professors else "partial" if has_raw else "none"
    coverage = "complete" if has_professors else "partial" if has_raw else "insufficient"
    missing = [] if has_professors else ["professors"]
    return ToolResult(
        tool="get_subject_professors",
        status=status,
        summary=f"{len(rows)} profesores recuperados desde guias docentes exactas." if rows else "No se pudieron estructurar profesores desde la guia exacta.",
        result_type="professor_list" if (rows or has_raw) else "insufficient",
        intent="professors",
        data={
            "professors": rows,
            "guides": guides,
            "academic_courses": list(courses),
            **_course_coverage_payload(
                courses,
                covered_courses,
                missing_courses,
                source_missing_courses=source_missing_courses,
                retrieval_missing_courses=retrieval_missing_courses,
            ),
        },
        rows=rows,
        contexts=[{"text": item.text, "metadata": item.metadata, "source_url": item.source_url} for item in evidence],
        evidence=evidence,
        quality=quality,  # type: ignore[arg-type]
        missing=retrieval_missing_courses or missing,
        coverage="partial" if rows and retrieval_missing_courses else coverage,  # type: ignore[arg-type]
        warnings=list(dict.fromkeys(warnings)),
    )


def _academic_courses_for_professor_query(inputs: dict[str, Any], context: ToolContext, entities: list[dict[str, Any]]) -> tuple[str, ...]:
    raw = inputs.get("academic_courses") or inputs.get("courses") or inputs.get("course")
    courses: list[str] = []
    if isinstance(raw, str):
        courses.extend(extract_requested_courses(raw) or (raw.strip(),))
    elif isinstance(raw, list):
        for item in raw:
            courses.extend(extract_requested_courses(str(item)) or (str(item).strip(),))
    courses.extend(extract_requested_courses(context.question))
    if context.where_course:
        courses.append(context.where_course)
    if not courses:
        default = default_academic_course(context.manifest_path)
        if default:
            courses.append(default)
    if not courses:
        for entity in entities:
            course = str(entity.get("curso_academico") or "").strip()
            if course:
                courses.append(course)
    return tuple(dict.fromkeys(course for course in courses if course))


def _academic_courses_for_query(inputs: dict[str, Any], context: ToolContext) -> tuple[str, ...]:
    raw = inputs.get("academic_courses") or inputs.get("courses") or inputs.get("course")
    courses: list[str] = []
    if isinstance(raw, str):
        courses.extend(extract_academic_courses(raw) or extract_requested_courses(raw) or (_normalize_academic_course(raw),))
    elif isinstance(raw, list):
        for item in raw:
            courses.extend(extract_academic_courses(str(item)) or extract_requested_courses(str(item)) or (_normalize_academic_course(str(item)),))
    courses.extend(extract_academic_courses(context.question) or extract_requested_courses(context.question))
    scope = str(inputs.get("course_scope") or "").strip()
    axis = str(inputs.get("comparison_axis") or "").strip()
    if not courses and (scope == "all_available" or axis == "academic_course"):
        courses.extend(available_academic_courses(context.manifest_path))
    if not courses and context.where_course:
        courses.append(context.where_course)
    return tuple(dict.fromkeys(course for course in (_normalize_academic_course(item) for item in courses) if course))


def _normalize_academic_course(value: str | None) -> str:
    raw = str(value or "").strip()
    match = re.search(r"\b(20\d{2})\s*[-/]\s*((?:20)?\d{2})\b", raw)
    if not match:
        return raw.replace("/", "-")
    start = int(match.group(1))
    end_part = match.group(2)
    end = int(end_part) if len(end_part) == 4 else 2000 + int(end_part)
    if end != start + 1:
        return raw.replace("/", "-")
    return f"{start}-{end}"


def _with_course_on_tabular_results(results: list[TabularResult], course: str) -> list[TabularResult]:
    normalized_course = _normalize_academic_course(course)
    updated: list[TabularResult] = []
    for result in results:
        rows = []
        for row in result.rows:
            row_dict = dict(row)
            row_dict.setdefault("curso_academico", normalized_course)
            rows.append(row_dict)
        updated.append(TabularResult(result.title, rows))
    return updated


def _covered_courses_from_rows(rows: list[dict[str, Any]]) -> set[str]:
    return {
        _normalize_academic_course(str(row.get("curso_academico") or row.get("curso_lote") or ""))
        for row in rows
        if row.get("curso_academico") or row.get("curso_lote")
    }


def _covered_courses_from_evidence(evidence: list[Evidence]) -> set[str]:
    return {
        _normalize_academic_course(str(item.metadata.get("curso_academico") or ""))
        for item in evidence
        if item.metadata.get("curso_academico")
    }


def _course_coverage_payload(
    requested_courses: tuple[str, ...],
    covered_courses: set[str],
    missing_courses: list[str],
    *,
    source_missing_courses: list[str] | None = None,
    retrieval_missing_courses: list[str] | None = None,
) -> dict[str, Any]:
    if not requested_courses:
        return {}
    source_missing_courses = source_missing_courses or []
    retrieval_missing_courses = retrieval_missing_courses if retrieval_missing_courses is not None else missing_courses
    return {
        "requested_academic_courses": list(requested_courses),
        "covered_academic_courses": sorted(covered_courses),
        "missing_academic_courses": list(missing_courses),
        "source_missing_academic_courses": list(source_missing_courses),
        "retrieval_missing_academic_courses": list(retrieval_missing_courses),
    }


def _guide_manifest_docs_by_course(manifest_path: Path, selected: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    code = str((selected or {}).get("codigo") or (selected or {}).get("codigo_asignatura") or "").strip()
    degree = str((selected or {}).get("titulacion_nombre") or "").strip()
    if not code or not manifest_path.exists():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    guide_items = list((manifest.get("sources") or {}).get("guides") or manifest.get("courses") or [])
    docs: dict[str, dict[str, Any]] = {}
    for item in guide_items:
        output = item.get("output")
        if not output:
            continue
        path = Path(str(output))
        if not path.is_absolute():
            for candidate in (path, manifest_path.parent / path, manifest_path.parent.parent / path):
                if candidate.exists():
                    path = candidate
                    break
        if not path.exists():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            try:
                doc = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if str(doc.get("codigo_asignatura") or "").strip() != code:
                continue
            doc_degree = str(doc.get("titulacion_nombre") or "")
            if degree and doc_degree and not _degree_matches(doc_degree, degree):
                continue
            course = _normalize_academic_course(str(doc.get("curso_academico") or item.get("curso_academico") or item.get("course") or ""))
            if course:
                docs[course] = doc
    return docs


def _guide_document_fallback_evidence(
    manifest_path: Path,
    selected: dict[str, Any] | None,
    courses: list[str],
    *,
    intent: str,
) -> list[Evidence]:
    docs = _guide_manifest_docs_by_course(manifest_path, selected)
    evidence: list[Evidence] = []
    for course in courses:
        doc = docs.get(course)
        if not doc:
            continue
        text = _guide_document_text_for_intent(doc, intent)
        if not text:
            continue
        evidence.append(
            Evidence(
                kind="semantic",
                title=f"{doc.get('codigo_asignatura')} - {doc.get('nombre_asignatura')} - Guia docente completa - {course}",
                text=text[:2500],
                metadata={
                    "document_type": "guia_docente",
                    "curso_academico": course,
                    "codigo_asignatura": doc.get("codigo_asignatura"),
                    "nombre_asignatura": doc.get("nombre_asignatura"),
                    "titulacion_nombre": doc.get("titulacion_nombre"),
                    "seccion": "Guia docente completa",
                    "fallback_document": True,
                },
                source_url=doc.get("source_url"),
            )
        )
    return evidence


def _guide_document_text_for_intent(doc: dict[str, Any], intent: str) -> str:
    sections = doc.get("secciones") if isinstance(doc.get("secciones"), dict) else {}
    if sections:
        preferred = _guide_section_markers(intent)
        chosen = [
            str(text)
            for title, text in sections.items()
            if any(marker in normalize_text(str(title)) for marker in preferred)
        ]
        if chosen:
            return "\n\n".join(chosen)
        if len(sections) <= 6:
            return "\n\n".join(str(text) for text in sections.values())
    return str(doc.get("texto_completo_limpio") or "")


def _guide_section_markers(intent: str) -> tuple[str, ...]:
    return {
        "evaluation": ("evaluacion", "convocatoria", "criterios"),
        "bibliography": ("bibliografia", "referencias"),
        "methodology": ("metodologia", "actividades formativas"),
        "contents": ("contenido", "temario", "descripcion"),
        "competencies": ("competencia",),
        "software_tools": ("software", "herramienta"),
        "recommendations": ("recomendacion",),
    }.get(intent, ("",))


def _semantic_tool(semantic: ChromaSemanticRetriever, *, document_type: str | None) -> ToolCallable:
    def call(inputs: dict[str, Any], context: ToolContext) -> ToolResult:
        query = str(inputs.get("query") or context.question)
        effective_document_type = str(inputs.get("document_type") or document_type or "").strip() or None
        intent = str(inputs.get("intent") or _infer_guide_intent(query, document_type=effective_document_type))
        requested_courses = _academic_courses_for_query(inputs, context)
        unresolved = _unresolved_required_subject(context)
        fallback_selected = _fallback_guide_subject(context) if unresolved and effective_document_type == "guia_docente" else None
        if fallback_selected:
            unresolved = []
        if unresolved and effective_document_type == "guia_docente":
            return _unresolved_subject_result("search_guides", intent, unresolved, context=context, requested_courses=requested_courses)
        prior_subject_entities = _subject_entities_from_prior_rows(context)
        multi_entities = _selected_entities(context) or prior_subject_entities
        selected, ambiguity = _selected_subject(context)
        if fallback_selected and not selected and not multi_entities:
            selected = fallback_selected
        if ambiguity and not multi_entities and effective_document_type == "guia_docente":
            return _clarification_result("search_guides", intent, ambiguity)
        if requested_courses and effective_document_type == "guia_docente" and not selected and not multi_entities:
            return ToolResult(
                tool="search_guides",
                status="partial",
                summary="No hay una asignatura exacta resuelta para comparar guias historicas.",
                result_type="insufficient",
                intent=intent,  # type: ignore[arg-type]
                data={
                    **_course_coverage_payload(
                        requested_courses,
                        set(),
                        list(requested_courses),
                        retrieval_missing_courses=list(requested_courses),
                    )
                },
                quality="none",
                missing=["asignatura"],
                coverage="insufficient",
            )
        has_guide_availability_check = bool(
            requested_courses
            and effective_document_type == "guia_docente"
            and selected
            and not multi_entities
            and context.manifest_path.is_file()
        )
        guide_docs_by_course = _guide_manifest_docs_by_course(context.manifest_path, selected) if has_guide_availability_check else {}
        try:
            hits = []
            if requested_courses:
                per_course_top_k = max(8, int(inputs.get("top_k") or context.semantic_top_k))
                entities = multi_entities if multi_entities and effective_document_type == "guia_docente" else [selected]
                for course in requested_courses:
                    for entity in entities:
                        entity_query = _expand_semantic_query(query, intent, entity)
                        where = _semantic_where(entity_query, context, document_type=effective_document_type, selected=entity, academic_course=course)
                        hits.extend(semantic.search(entity_query, top_k=per_course_top_k, where=where))
            elif multi_entities and effective_document_type == "guia_docente":
                per_entity_top_k = max(8, int(inputs.get("top_k") or context.semantic_top_k))
                for entity in multi_entities:
                    entity_query = _expand_semantic_query(query, intent, entity)
                    where = _semantic_where(entity_query, context, document_type=effective_document_type, selected=entity)
                    hits.extend(semantic.search(entity_query, top_k=per_entity_top_k, where=where))
            else:
                expanded_query = _expand_semantic_query(query, intent, selected)
                where = _semantic_where(expanded_query, context, document_type=effective_document_type, selected=selected)
                top_k = int(inputs.get("top_k") or context.semantic_top_k)
                if effective_document_type == "guia_docente" and selected:
                    top_k = max(8, top_k)
                if effective_document_type == "plazo_interes":
                    top_k = max(12, top_k)
                hits = semantic.search(expanded_query, top_k=top_k, where=where)
        except Exception as exc:
            tool_name = "search_guides" if effective_document_type == "guia_docente" else "search_policy"
            return ToolResult(tool=tool_name, status="failed", result_type="no_evidence", intent=intent, error=str(exc), warnings=[str(exc)], quality="none", coverage="insufficient")
        evidence = [
            Evidence(
                kind="semantic",
                title=_semantic_title(hit.metadata),
                text=hit.text,
                metadata=dict(hit.metadata),
                source_url=hit.source_url or hit.source_page_url or None,
            )
            for hit in hits
            if (
                (not selected and not multi_entities)
                or (selected and _metadata_matches_subject(hit.metadata, selected))
                or any(_metadata_matches_subject(hit.metadata, entity) for entity in multi_entities)
            )
        ]
        evidence = _dedupe_evidence(evidence)
        evidence = _rerank_semantic_evidence(evidence, intent, query=query)
        aligned_evidence = _intent_aligned_semantic_evidence(evidence, intent, query=query)
        has_intent_alignment = bool(aligned_evidence) or intent in {"general", "professors", "deadline_policy"} or effective_document_type is None
        if aligned_evidence:
            evidence = aligned_evidence
        elif requested_courses and effective_document_type == "guia_docente" and selected and guide_docs_by_course and intent != "general":
            evidence = []
        contexts = [{"text": item.text, "metadata": item.metadata, "source_url": item.source_url} for item in evidence]
        signals = _signals_from_evidence(evidence, intent)
        covered_courses = _covered_courses_from_evidence(evidence)
        source_missing_courses = [
            course
            for course in requested_courses
            if has_guide_availability_check and course not in guide_docs_by_course and course not in covered_courses
        ]
        fallback_courses = [
            course
            for course in requested_courses
            if guide_docs_by_course
            and course in guide_docs_by_course
            and course not in covered_courses
        ]
        if fallback_courses:
            fallback_evidence = _guide_document_fallback_evidence(context.manifest_path, selected, fallback_courses, intent=intent)
            if fallback_evidence:
                evidence = _dedupe_evidence([*evidence, *fallback_evidence])
                contexts = [{"text": item.text, "metadata": item.metadata, "source_url": item.source_url} for item in evidence]
                signals = _signals_from_evidence(evidence, intent)
                covered_courses = _covered_courses_from_evidence(evidence)
                has_intent_alignment = True
        retrieval_missing_courses = [
            course
            for course in requested_courses
            if course not in covered_courses and course not in source_missing_courses
        ]
        missing_courses = [*source_missing_courses, *retrieval_missing_courses]
        status = "ok" if evidence and not retrieval_missing_courses else "partial"
        tool_name = "search_guides" if effective_document_type == "guia_docente" else "search_policy"
        exact_guide_match = bool(evidence and has_intent_alignment and not retrieval_missing_courses and (selected or multi_entities))
        exact_policy_match = bool(
            effective_document_type == "plazo_interes"
            and evidence
            and not retrieval_missing_courses
            and all(str(item.metadata.get("document_type") or "") == "plazo_interes" for item in evidence)
        )
        return ToolResult(
            tool=tool_name,
            status=status,
            summary=f"{len(evidence)} fragmentos semanticos recuperados." if evidence else "No se encontraron fragmentos semanticos.",
            result_type="guide_section" if evidence else "insufficient",
            intent=intent,  # type: ignore[arg-type]
            data={
                "sections": contexts,
                "signals": signals,
                **_course_coverage_payload(
                    requested_courses,
                    covered_courses,
                    missing_courses,
                    source_missing_courses=source_missing_courses,
                    retrieval_missing_courses=retrieval_missing_courses,
                ),
            },
            contexts=contexts,
            evidence=evidence,
            quality="exact" if exact_guide_match or exact_policy_match or (effective_document_type is None and evidence and not retrieval_missing_courses) else "broad" if evidence else "none",
            missing=retrieval_missing_courses if retrieval_missing_courses else [] if has_intent_alignment and evidence else [intent],
            coverage="complete" if exact_guide_match or exact_policy_match or (effective_document_type is None and evidence and not retrieval_missing_courses) else "partial" if evidence else "insufficient",
        )

    return call


def _batch_semantic_tool(semantic: ChromaSemanticRetriever) -> ToolCallable:
    def call(inputs: dict[str, Any], context: ToolContext) -> ToolResult:
        queries = _batch_queries(inputs, context)
        all_evidence: list[Evidence] = []
        warnings: list[str] = []
        for query in queries:
            where = _semantic_where(query, context, document_type="guia_docente")
            try:
                hits = semantic.search(query, top_k=int(inputs.get("top_k") or context.semantic_top_k), where=where)
            except Exception as exc:
                warnings.append(str(exc))
                continue
            for hit in hits:
                all_evidence.append(
                    Evidence(
                        kind="semantic",
                        title=_semantic_title(hit.metadata),
                        text=hit.text,
                        metadata=dict(hit.metadata),
                        source_url=hit.source_url or hit.source_page_url or None,
                    )
                )
        return ToolResult(
            tool="batch_search_guides",
            status="ok" if all_evidence else "partial",
            summary=f"{len(all_evidence)} fragmentos recuperados en busqueda batch.",
            result_type="guide_section" if all_evidence else "no_evidence",
            intent=str(inputs.get("intent") or "general"),  # type: ignore[arg-type]
            data={"sections": [{"text": item.text, "metadata": item.metadata, "source_url": item.source_url} for item in all_evidence]},
            evidence=all_evidence,
            contexts=[{"text": item.text, "metadata": item.metadata, "source_url": item.source_url} for item in all_evidence],
            quality="partial" if all_evidence else "none",
            missing=[] if all_evidence else ["guide_sections"],
            coverage="partial" if all_evidence else "insufficient",
            warnings=warnings,
        )

    return call


def _semantic_where(
    query: str,
    context: ToolContext,
    *,
    document_type: str | None,
    selected: dict[str, Any] | None = None,
    academic_course: str | None = None,
) -> dict[str, Any] | None:
    if document_type == "guia_docente" and selected:
        conditions: list[dict[str, Any]] = [{"document_type": document_type}]
        code = str(selected.get("codigo") or selected.get("codigo_asignatura") or context.where_codigo or "").strip()
        if code:
            conditions.append({"codigo_asignatura": code})
        course = academic_course or context.where_course
        if course:
            conditions.append({"curso_academico": _normalize_academic_course(course)})
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}
    plan = build_semantic_filter_plan(
        question=query,
        course=academic_course or context.where_course,
        codigo=None if document_type == "plazo_interes" else str((selected or {}).get("codigo") or context.where_codigo or "") or None,
        titulacion=None if document_type == "plazo_interes" else str((selected or {}).get("titulacion_nombre") or context.where_titulacion or context.degree or "") or None,
        manifest_path=context.manifest_path,
    )
    where = plan.where
    if document_type is None:
        return where
    condition = {"document_type": document_type}
    if not where:
        return condition
    return {"$and": [where, condition]}


def _fallback_guide_subject(context: ToolContext) -> dict[str, Any] | None:
    cleaned = _clean_guide_entity_question(context.question)
    if not cleaned or normalize_text(cleaned) == normalize_text(context.question):
        return None
    try:
        resolved = resolve_academic_entities(cleaned, academic_course=context.where_course or None, manifest_path=context.manifest_path)
    except Exception:
        return None
    titulacion = context.where_titulacion or context.degree or resolved.degree or infer_titulacion_nombre(context.question, manifest_path=context.manifest_path)
    candidates = [
        {
            "codigo": item.codigo,
            "nombre": item.nombre,
            "titulacion_nombre": item.titulacion_nombre,
            "curso_academico": item.curso_academico,
            "score": item.score,
            "reason": item.reason,
        }
        for item in (resolved.selected_candidates() or resolved.subject_candidates())
    ]
    if titulacion:
        candidates = [item for item in candidates if _degree_matches(str(item.get("titulacion_nombre") or ""), titulacion)]
    if len(candidates) == 1:
        return candidates[0]
    logical = _single_logical_entity(candidates)
    return logical


def _clean_guide_entity_question(question: str) -> str:
    cleaned = normalize_text(question)
    replacements = (
        r"\bque\s+dice\s+la\s+guia\s+sobre\s+convocatoria\s+ii\s+en\b",
        r"\bque\s+dice\s+la\s+guia\s+sobre\s+.+?\s+de\b",
        r"\bque\s+condiciones\s+pone\b",
        r"\bpara\s+hacer\s+media(?:\s+entre\s+partes)?\b",
        r"\bque\s+parte\s+de\s+.+?\s+incluye\b",
        r"\bnota\s+minima\s+.+?\bexamen\s+de\s+teoria\s+de\b",
        r"\buso\s+de\s+moviles\s+en\s+examenes\s+de\b",
    )
    for pattern in replacements:
        cleaned = re.sub(pattern, " ", cleaned)
    cleaned = re.sub(
        r"\b(?:evaluacion|evalua|evaluar|bibliografia|competencias|competencia|metodologia|temario|contenido|contenidos|practicas|guia|guias|docente|docentes|peso|nota|minima|minimo|criterios|condicion|condiciones|convocatoria|continua|unica|final|software|herramientas|movil|moviles|recomienda|recomendaciones|previas)\b",
        " ",
        cleaned,
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def _batch_queries(inputs: dict[str, Any], context: ToolContext) -> list[str]:
    raw = inputs.get("queries") or inputs.get("subjects") or []
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list) and raw:
        values = []
        for item in raw:
            if isinstance(item, dict):
                values.append(str(item.get("query") or item.get("asignatura") or item.get("nombre") or context.question))
            else:
                values.append(str(item))
        return values
    prior_rows = []
    for result in context.prior_results.values():
        prior_rows.extend(result.rows)
    queries = []
    for row in prior_rows[:20]:
        subject = row.get("asignatura") or row.get("nombre")
        if subject:
            queries.append(f"{context.question} {subject}")
    return queries or [context.question]


def _semantic_title(metadata: dict[str, Any]) -> str:
    parts = [
        str(metadata.get("codigo_asignatura") or ""),
        str(metadata.get("nombre_asignatura") or metadata.get("title") or "Documento"),
        str(metadata.get("seccion") or ""),
        str(metadata.get("curso_academico") or ""),
    ]
    return " - ".join(part for part in parts if part)


SECTION_HINTS: dict[str, tuple[str, ...]] = {
    "evaluation": (
        "8.1",
        "8.2",
        "8.3",
        "sistemas de evaluacion",
        "criterios de evaluacion",
        "evaluacion continua",
        "evaluacion unica",
        "evaluaciones y examenes",
        "evaluacion de la parte practica",
        "calificacion final",
        "convocatoria i",
        "convocatoria ii",
        "examen de practicas",
    ),
    "bibliography": ("7.1", "7.2", "bibliografia", "referencias"),
    "competencies": ("4.1", "4.2", "competencias", "competencia", "basicas", "generales", "transversales", "especificas"),
    "contents": ("1.", "temario", "contenido", "contenidos", "contenidos del programa", "descripcion de contenidos", "programa de teoria", "programa de practicas"),
    "methodology": ("5.2", "metodologias docentes", "actividades formativas"),
    "recommendations": ("recomendaciones", "requisitos previos"),
    "professors": ("datos del profesorado", "profesorado", "coordinador", "docente"),
    "software_tools": ("matlab", "software", "herramientas", "aula de informatica", "movil", "moviles", "telefono"),
    "deadline_policy": ("plazos de interes", "plazos/instrucciones", "procedimiento", "plazo", "plazos", "solicitud", "matricula"),
}


def _rerank_semantic_evidence(evidence: list[Evidence], intent: str, *, query: str = "") -> list[Evidence]:
    hints = SECTION_HINTS.get(intent)
    if not hints:
        return evidence
    query_hints = _deadline_query_hints(query) if intent == "deadline_policy" else ()
    scored: list[tuple[int, Evidence]] = []
    unscored: list[Evidence] = []
    for item in evidence:
        section = normalize_text(str(item.metadata.get("seccion") or item.title))
        text = normalize_text(item.text[:1200])
        score = 0
        for hint in hints:
            normalized_hint = normalize_text(hint)
            if normalized_hint in section:
                score += 4
            if normalized_hint in text:
                score += 1
        for hint in query_hints:
            normalized_hint = normalize_text(hint)
            if normalized_hint in section:
                score += 8
            if normalized_hint in text:
                score += 3
        if score > 0:
            scored.append((score, item))
        else:
            unscored.append(item)
    return [item for _score, item in sorted(scored, key=lambda pair: pair[0], reverse=True)] + unscored


def _intent_aligned_semantic_evidence(evidence: list[Evidence], intent: str, *, query: str = "") -> list[Evidence]:
    if intent == "deadline_policy":
        query_hints = _deadline_query_hints(query)
        if not query_hints:
            return evidence
        aligned = []
        for item in evidence:
            section = normalize_text(str(item.metadata.get("seccion") or item.title))
            text = normalize_text(item.text[:2200])
            if any(normalize_text(hint) in section or normalize_text(hint) in text for hint in query_hints):
                aligned.append(item)
        return aligned or evidence[:3]
    hints = SECTION_HINTS.get(intent)
    if not hints:
        return evidence
    aligned: list[Evidence] = []
    for item in evidence:
        section = normalize_text(str(item.metadata.get("seccion") or item.title))
        text = normalize_text(item.text[:1600])
        if any(normalize_text(hint) in section or normalize_text(hint) in text for hint in hints):
            aligned.append(item)
    return aligned


def _deadline_query_hints(query: str) -> tuple[str, ...]:
    normalized = normalize_text(query)
    hints: list[str] = []
    phrase_map = (
        ("movilidad", ("movilidad", "estudiantes de movilidad")),
        ("ano de gracia", ("matricula extraordinaria", "ano de gracia", "año de gracia")),
        ("año de gracia", ("matricula extraordinaria", "ano de gracia", "año de gracia")),
        ("modificacion de matricula", ("modificacion de matricula", "modificación de matrícula")),
        ("ampliacion de matricula", ("ampliacion de matricula", "ampliación de matrícula")),
        ("trabajo fin de grado", ("trabajo fin de grado", "tfg", "tfm")),
        ("trabajo fin de master", ("trabajo fin de master", "tfg", "tfm")),
        ("cambio de modalidad", ("cambio de modalidad", "tiempo completo", "tiempo parcial")),
        ("abandono", ("abandono del doble grado", "desistimiento de dobles titulos")),
        ("doble grado", ("abandono del doble grado", "desistimiento de dobles titulos")),
        ("anulacion", ("anulacion de matricula", "devolucion")),
        ("cambio de grupo", ("cambio de grupo", "grupo dlex", "causas tasadas", "resto de modalidades")),
        ("ordinaria iii", ("convocatoria ordinaria iii",)),
        ("tribunal de compensacion", ("tribunal de compensacion", "plazos de resolucion")),
        ("adaptacion", ("adaptacion de titulaciones", "adaptacion de grados")),
        ("continuan estudios", ("matricula alumnos que continuan estudios", "continuan estudios ya iniciados", "no estuvieron matriculados")),
        ("continúan estudios", ("matricula alumnos que continuan estudios", "continuan estudios ya iniciados", "no estuvieron matriculados")),
        ("no estuvieron matriculados", ("matricula alumnos que continuan estudios", "no estuvieron matriculados")),
    )
    for marker, values in phrase_map:
        if marker in normalized:
            hints.extend(values)
    if "nuevo ingreso" in normalized:
        hints.append("nuevo ingreso")
    if "no nuevo ingreso" in normalized:
        hints.append("no nuevo ingreso")
    if "documentacion" in normalized or "aportar" in normalized:
        hints.extend(("documentacion", "documentación", "aportar"))
    if "resolucion" in normalized or "resuelve" in normalized:
        hints.extend(("resolucion", "resolución"))
    if "via" in normalized or "formalizar" in normalized:
        hints.extend(("via", "vía", "formalizar", "clica"))
    return tuple(dict.fromkeys(hints))


def _signals_from_evidence(evidence: list[Evidence], intent: str) -> list[dict[str, Any]]:
    signals: list[dict[str, Any]] = []
    for item in evidence:
        subject = str(item.metadata.get("nombre_asignatura") or "")
        degree = str(item.metadata.get("titulacion_nombre") or "")
        course = _normalize_academic_course(str(item.metadata.get("curso_academico") or ""))
        for value, score in _extract_signal_values(item.text, intent):
            signals.append(
                {
                    "subject": subject,
                    "degree": degree,
                    "course": course,
                    "curso_academico": course,
                    "intent": intent,
                    "value": value,
                    "score": score,
                    "evidence": item.title,
                    "document_type": item.metadata.get("document_type"),
                }
            )
    return signals


def _extract_signal_values(text: str, intent: str) -> list[tuple[str, float]]:
    clean = " ".join(text.split())
    values: list[tuple[str, float]] = []
    if intent == "professors":
        for match in re.finditer(r"(?:Docente|Profesor(?:a)?|Coordinador(?:a)?)[^.;\n]{0,120}", clean, flags=re.IGNORECASE):
            values.append((match.group(0).strip(), 1.0))
    elif intent == "evaluation":
        for match in re.finditer(r"[^.]{0,80}(?:\d{1,3}\s*%|nota minima|nota mínima|m[ií]nimo|evaluaci[oó]n continua|evaluacion continua|evaluaci[oó]n unica|evaluaci[oó]n única|evaluacion unica|pr[aá]cticas?)[^.]{0,180}", clean, flags=re.IGNORECASE):
            values.append((match.group(0).strip(), 0.8))
    elif intent == "software_tools":
        for match in re.finditer(r"[^.]{0,80}(?:matlab|software|herramientas?|aula de inform[aá]tica)[^.]{0,160}", clean, flags=re.IGNORECASE):
            values.append((match.group(0).strip(), 0.8))
    elif intent in {"bibliography", "competencies", "contents", "methodology", "recommendations"}:
        preview = clean[:320].strip()
        if preview:
            values.append((preview, 0.5))
    elif intent == "deadline_policy":
        for match in re.finditer(r"[^.]{0,90}(?:plazo|del\s+\d{1,2}\s+al\s+\d{1,2}|entre\s+el\s+\d{1,2}|solicitud|clica|documentaci[oó]n|resoluci[oó]n|devoluci[oó]n)[^.]{0,220}", clean, flags=re.IGNORECASE):
            values.append((match.group(0).strip(), 0.9))
    return values[:8]


def _join_results(inputs: dict[str, Any], context: ToolContext) -> ToolResult:
    rows = _prior_rows(context)
    evidence = _prior_evidence(context)
    data = {"rows": rows, "signals": _prior_signals(context)}
    return ToolResult(tool="join", status="ok" if rows or evidence else "partial", summary="Resultados previos combinados.", result_type="general", data=data, rows=rows, evidence=evidence, quality="exact" if rows or evidence else "none", coverage="complete" if rows or evidence else "insufficient")


def _compare_results(inputs: dict[str, Any], context: ToolContext) -> ToolResult:
    evidence = _prior_evidence(context)
    signals = _prior_signals(context)
    rows = _prior_rows(context)
    requested_courses = _requested_courses_from_prior_results(context)
    source_missing_courses = _source_missing_courses_from_prior_results(context)
    retrieval_missing_courses = _retrieval_missing_courses_from_prior_results(context)
    axis = str(inputs.get("comparison_axis") or "").strip()
    if axis == "document_variant":
        return _compare_document_variants(evidence, signals)
    if axis == "academic_course" or _has_multi_course_payload(rows, evidence, signals, requested_courses):
        return _compare_by_academic_course(
            rows,
            evidence,
            signals,
            requested_courses,
            source_missing_courses=source_missing_courses,
            retrieval_missing_courses=retrieval_missing_courses,
        )
    unsupported = Evidence(kind="system", title="Comparacion no soportada", text=UNSUPPORTED_COMPARISON_MESSAGE)
    return ToolResult(
        tool="compare",
        status="partial",
        summary=UNSUPPORTED_COMPARISON_MESSAGE,
        result_type="insufficient",
        intent="compare",
        data={"answer": UNSUPPORTED_COMPARISON_MESSAGE},
        evidence=[unsupported],
        quality="none",
        coverage="insufficient",
        missing=["academic_course"],
    )


def _compare_document_variants(evidence: list[Evidence], signals: list[dict[str, Any]]) -> ToolResult:
    rows: list[dict[str, Any]] = []
    for item in evidence:
        rows.append(
            {
                "grupo": str(item.metadata.get("seccion") or item.title or "Plazos de interes"),
                "valor": item.text[:700],
                "curso_academico": item.metadata.get("curso_academico"),
                "document_type": item.metadata.get("document_type"),
            }
        )
    for signal in signals:
        value = str(signal.get("value") or "").strip()
        if value:
            rows.append(
                {
                    "grupo": str(signal.get("section") or "Plazos de interes"),
                    "valor": value,
                    "curso_academico": signal.get("curso_academico"),
                    "document_type": signal.get("document_type"),
                }
            )
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = (str(row.get("grupo") or ""), str(row.get("valor") or "")[:220])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    has_data = bool(deduped)
    return ToolResult(
        tool="compare",
        status="ok" if has_data else "partial",
        summary="Comparacion documental preparada desde Plazos de interes.",
        result_type="comparison",
        intent="compare",
        data={"comparisons": deduped, "comparison_axis": "document_variant"},
        rows=deduped,
        evidence=evidence,
        quality="exact" if has_data else "none",
        coverage="complete" if has_data else "insufficient",
        missing=[] if has_data else ["comparison"],
    )


def _compare_by_academic_course(
    rows: list[dict[str, Any]],
    evidence: list[Evidence],
    signals: list[dict[str, Any]],
    requested_courses: tuple[str, ...],
    *,
    source_missing_courses: tuple[str, ...] = (),
    retrieval_missing_courses: tuple[str, ...] = (),
) -> ToolResult:
    grouped: dict[str, dict[str, Any]] = {}
    for signal in signals:
        course = _normalize_academic_course(str(signal.get("curso_academico") or signal.get("course") or ""))
        if not course:
            continue
        grouped.setdefault(course, {"curso_academico": course, "grupo": course, "valores": []})["valores"].append(signal.get("value"))
    for row in rows:
        course = _normalize_academic_course(str(row.get("curso_academico") or row.get("curso_lote") or ""))
        if not course:
            continue
        grouped.setdefault(course, {"curso_academico": course, "grupo": course, "valores": []})["valores"].append(_compact_row(row))
    for item in evidence:
        course = _normalize_academic_course(str(item.metadata.get("curso_academico") or ""))
        if not course:
            continue
        value = str(item.metadata.get("seccion") or item.title)
        grouped.setdefault(course, {"curso_academico": course, "grupo": course, "valores": []})["valores"].append(value)
    covered_courses = set(grouped)
    source_missing = [course for course in source_missing_courses if course in requested_courses and course not in covered_courses]
    retrieval_missing = [
        course
        for course in (retrieval_missing_courses or requested_courses)
        if course in requested_courses and course not in covered_courses and course not in source_missing
    ]
    missing_courses = [*source_missing, *retrieval_missing]
    comparison_rows = [
        {"curso_academico": course, "grupo": course, "valores": list(dict.fromkeys(str(value) for value in payload["valores"] if value))[:8]}
        for course, payload in sorted(grouped.items())
    ]
    for course in source_missing:
        comparison_rows.append({"curso_academico": course, "grupo": course, "valores": ["No hay fuente historica cargada para este curso academico."]})
    for course in retrieval_missing:
        comparison_rows.append({"curso_academico": course, "grupo": course, "valores": ["La fuente existe, pero no se recupero evidencia para este curso academico."]})
    comparison_rows.sort(key=lambda row: str(row.get("curso_academico") or ""))
    has_data = bool(grouped)
    return ToolResult(
        tool="compare",
        status="ok" if has_data and not retrieval_missing else "partial",
        summary="Comparacion por curso academico preparada desde resultados previos.",
        result_type="comparison",
        data={
            "comparisons": comparison_rows,
            "comparison_axis": "academic_course",
            **_course_coverage_payload(
                requested_courses,
                covered_courses,
                missing_courses,
                source_missing_courses=source_missing,
                retrieval_missing_courses=retrieval_missing,
            ),
        },
        rows=comparison_rows,
        evidence=evidence,
        quality="exact" if has_data and not retrieval_missing else "partial" if has_data else "none",
        coverage="complete" if has_data and not retrieval_missing else "partial" if has_data else "insufficient",
        missing=retrieval_missing if retrieval_missing else [] if has_data else ["comparison"],
    )


def _requested_courses_from_prior_results(context: ToolContext) -> tuple[str, ...]:
    courses: list[str] = []
    for result in context.prior_results.values():
        raw = result.data.get("requested_academic_courses") if isinstance(result.data, dict) else None
        if isinstance(raw, list):
            courses.extend(_normalize_academic_course(str(item)) for item in raw)
    return tuple(dict.fromkeys(course for course in courses if course))


def _source_missing_courses_from_prior_results(context: ToolContext) -> tuple[str, ...]:
    return _course_list_from_prior_results(context, "source_missing_academic_courses")


def _retrieval_missing_courses_from_prior_results(context: ToolContext) -> tuple[str, ...]:
    return _course_list_from_prior_results(context, "retrieval_missing_academic_courses")


def _course_list_from_prior_results(context: ToolContext, key: str) -> tuple[str, ...]:
    courses: list[str] = []
    for result in context.prior_results.values():
        raw = result.data.get(key) if isinstance(result.data, dict) else None
        if isinstance(raw, list):
            courses.extend(_normalize_academic_course(str(item)) for item in raw)
    return tuple(dict.fromkeys(course for course in courses if course))


def _has_multi_course_payload(
    rows: list[dict[str, Any]],
    evidence: list[Evidence],
    signals: list[dict[str, Any]],
    requested_courses: tuple[str, ...],
) -> bool:
    courses = set(requested_courses)
    courses.update(_normalize_academic_course(str(row.get("curso_academico") or row.get("curso_lote") or "")) for row in rows)
    courses.update(_normalize_academic_course(str(item.metadata.get("curso_academico") or "")) for item in evidence)
    courses.update(_normalize_academic_course(str(signal.get("curso_academico") or signal.get("course") or "")) for signal in signals)
    courses.discard("")
    return len(courses) >= 2


def _aggregate_results(inputs: dict[str, Any], context: ToolContext) -> ToolResult:
    rows = _prior_rows(context)
    evidence = _prior_evidence(context)
    signals = _prior_signals(context)
    if not rows and not evidence and not signals:
        return ToolResult(tool="aggregate", status="partial", summary="No hay conjunto previo para agregar.", result_type="insufficient", data={}, quality="none", missing=["aggregate"], coverage="insufficient")
    if rows:
        subject_keys = {
            str(row.get("codigo_asignatura") or row.get("codigo") or row.get("nombre_asignatura") or row.get("asignatura") or row.get("nombre") or row)
            for row in rows
        }
        total = len(subject_keys)
    elif signals:
        total = len(signals)
    else:
        total = len(evidence)
    payload = {"total": total}
    return ToolResult(tool="aggregate", status="ok", summary=f"Total agregado: {total}.", result_type="aggregate", data=payload, rows=[payload], evidence=evidence, coverage="complete", quality="exact")


def _rank_results(inputs: dict[str, Any], context: ToolContext) -> ToolResult:
    rows = _prior_rows(context)
    if not rows:
        return ToolResult(tool="rank", status="partial", summary="No hay filas previas para ordenar.", result_type="insufficient", data={}, quality="none", missing=["rank"], coverage="insufficient")
    key = str(inputs.get("key") or _rank_key_from_question(context.question))
    ranked = sorted(rows, key=lambda row: _rank_value(row, key))
    return ToolResult(tool="rank", status="ok" if ranked else "partial", summary="Resultados ordenados.", result_type="ranked_list", data={"ranked": ranked, "key": key}, rows=ranked, quality="exact" if ranked else "none", coverage="complete" if ranked else "insufficient")


def _verify_coverage_tool(inputs: dict[str, Any], context: ToolContext) -> ToolResult:
    failed = [result for result in context.prior_results.values() if result.status == "failed"]
    weak = [
        result for result in context.prior_results.values()
        if result.tool != "verify_coverage"
        and (
            not result.has_data
            or result.coverage == "insufficient"
            or result.quality == "none"
            or result.result_type in {"insufficient", "no_evidence"}
            or _only_missing_course_rows(result)
        )
    ]
    if _prior_schedule_or_exam_answered(context):
        weak = [result for result in weak if result.tool != "resolve_entities"]
    if failed:
        return ToolResult(tool="verify_coverage", status="partial", summary="Hay pasos fallidos.", coverage="partial")
    if is_deadline_query(context.question) and not _looks_tabular_tfe_calendar_question(context.question) and not _has_deadline_policy_evidence(context):
        return ToolResult(tool="verify_coverage", status="partial", summary="Falta evidencia de PlazosInteres.", coverage="partial")
    if weak:
        return ToolResult(tool="verify_coverage", status="partial", summary="Hay pasos sin evidencia suficiente.", coverage="partial")
    return ToolResult(tool="verify_coverage", status="ok", summary="Los pasos ejecutados aportan evidencia.", coverage="complete")


def _has_deadline_policy_evidence(context: ToolContext) -> bool:
    return any(
        result.tool == "search_policy"
        and result.evidence
        and all(str(item.metadata.get("document_type") or "") == "plazo_interes" for item in result.evidence)
        for result in context.prior_results.values()
    )


def _looks_tabular_tfe_calendar_question(question: str) -> bool:
    normalized = normalize_text(question)
    tokens = set(tokenize(question))
    return bool(tokens & {"tfe", "tfg", "tfm"}) and bool(tokens & {"plazo", "plazos", "fecha", "fechas", "calendario", "curso"}) and not bool(
        tokens
        & {
            "solicitar",
            "solicitud",
            "documentacion",
            "via",
            "condicion",
            "condiciones",
            "procedimiento",
            "tramite",
            "requisito",
            "requisitos",
            "formalizar",
            "aportar",
            "resolucion",
        }
    )


def _only_missing_course_rows(result: ToolResult) -> bool:
    if result.result_type != "comparison" or not result.rows:
        return False
    found = False
    for row in result.rows:
        values = row.get("valores")
        if not isinstance(values, list) or not values:
            return False
        for value in values:
            text = normalize_text(str(value))
            if "sin evidencia recuperada" not in text:
                found = True
    return not found


def _prior_schedule_or_exam_answered(context: ToolContext) -> bool:
    return any(
        result.tool in {"search_schedules", "search_exams"}
        and result.result_type in {"schedule", "exam"}
        and result.rows
        and result.coverage == "complete"
        and result.quality in {"exact", "partial"}
        for result in context.prior_results.values()
    )


def _tabular_intent(tool_name: str) -> str:
    if tool_name in {"search_schedules"}:
        return "schedule"
    if tool_name in {"search_exams"}:
        return "exam"
    if tool_name in {"list_subjects", "list_titulaciones", "search_related_subjects"}:
        return "list"
    if tool_name in {"count_subjects", "aggregate"}:
        return "count"
    if tool_name in {"search_calendar", "search_calendar_events", "count_calendar_events", "get_current_academic_context"}:
        return "calendar"
    return "general"


def _result_type_for_tool(tool_name: str) -> str:
    if tool_name == "get_current_academic_context":
        return "academic_context"
    if tool_name == "list_titulaciones":
        return "titulacion_list"
    if tool_name == "search_schedules":
        return "schedule"
    if tool_name == "search_exams":
        return "exam"
    if tool_name in {"search_calendar", "search_calendar_events"}:
        return "calendar_event"
    if tool_name == "count_calendar_events":
        return "calendar_count"
    if tool_name == "count_subjects":
        return "subject_count"
    if tool_name in {"search_subjects", "list_subjects", "search_related_subjects"}:
        return "subject_list"
    return "general"


def _single_candidate(entities: dict[str, Any]) -> dict[str, Any] | None:
    candidates = list(entities.get("subject_candidates") or [])
    code = str(entities.get("codigo_asignatura") or "").strip()
    if code:
        for item in candidates:
            if str(item.get("codigo") or "") == code:
                return dict(item)
        return {"codigo": code, "nombre": entities.get("nombre_asignatura"), "titulacion_nombre": entities.get("titulacion_nombre")}
    if len(candidates) == 1:
        return dict(candidates[0])
    titulacion = str(entities.get("titulacion_nombre") or "")
    if titulacion and candidates:
        filtered = [item for item in candidates if _degree_matches(str(item.get("titulacion_nombre") or ""), titulacion)]
        if len(filtered) == 1:
            return dict(filtered[0])
        logical = _single_logical_entity(filtered)
        if logical:
            return logical
    logical = _single_logical_entity(candidates)
    if logical:
        return logical
    return None


def _selected_subject(context: ToolContext) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    best_entities: dict[str, Any] | None = None
    for result in context.prior_results.values():
        if result.result_type == "multi_entity_resolution":
            selected_entities = _selected_entities_from_result(result)
            logical = _single_logical_entity(selected_entities)
            if logical:
                return logical, []
            return None, []
        if result.result_type == "entity_resolution" or result.entities.get("subject_candidates"):
            best_entities = result.entities
            selected = result.data.get("selected") if isinstance(result.data, dict) else None
            if isinstance(selected, dict) and (selected.get("codigo") or selected.get("nombre")):
                return selected, []
            break
    if not best_entities:
        return None, []
    selected = _single_candidate(best_entities)
    if selected:
        return selected, []
    candidates = list(best_entities.get("subject_candidates") or [])
    if len(candidates) > 1:
        titulacion = str(context.where_titulacion or context.degree or "")
        if titulacion:
            filtered = [item for item in candidates if _degree_matches(str(item.get("titulacion_nombre") or ""), titulacion)]
            if len(filtered) == 1:
                return dict(filtered[0]), []
            logical = _single_logical_entity(filtered)
            if logical:
                return logical, []
        logical = _single_logical_entity(candidates)
        if logical:
            return logical, []
        return None, [dict(item) for item in candidates[:8]]
    return None, []


def _unresolved_required_subject(context: ToolContext) -> list[dict[str, Any]]:
    for result in context.prior_results.values():
        if result.tool != "resolve_entities":
            continue
        entity_status = str(result.entities.get("entity_status") or result.data.get("entity_status") or "")
        entity_mode = str(result.entities.get("entity_mode") or result.data.get("entity_mode") or "")
        if entity_status != "unresolved" or entity_mode == "topic_or_related_subjects":
            continue
        raw = result.entities.get("unresolved_mentions") or result.data.get("unresolved_mentions") or []
        if isinstance(raw, list):
            return [dict(item) for item in raw if isinstance(item, dict)]
    return []


def _selected_entities(context: ToolContext) -> list[dict[str, Any]]:
    for result in context.prior_results.values():
        if result.result_type != "multi_entity_resolution":
            continue
        return _selected_entities_from_result(result)
    return []


def _titulacion_from_prior_resolution(context: ToolContext) -> str | None:
    for result in context.prior_results.values():
        if result.tool != "resolve_entities":
            continue
        value = result.entities.get("titulacion_nombre")
        if value:
            return str(value)
    return None


def _normalize_tabular_degree_name(value: str) -> str:
    cleaned = re.sub(r"\s*\([^)]*\)\s*$", "", str(value or "")).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _subject_entities_from_prior_rows(context: ToolContext) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    for result in context.prior_results.values():
        if result.result_type != "subject_list":
            continue
        rows = result.rows
        if not rows and isinstance(result.data, dict):
            raw = result.data.get("subjects")
            if isinstance(raw, list):
                rows = [dict(item) for item in raw if isinstance(item, dict)]
        for row in rows:
            entity = _subject_entity_from_row(row, context)
            if entity:
                entities.append(entity)
    return _dedupe_logical_entities(entities)


def _subject_entity_from_row(row: dict[str, Any], context: ToolContext) -> dict[str, Any] | None:
    code = str(row.get("codigo_asignatura") or row.get("codigo") or "").strip()
    name = str(row.get("nombre_asignatura") or row.get("asignatura") or row.get("nombre") or "").strip()
    degree = str(row.get("titulacion_nombre") or row.get("titulacion") or context.where_titulacion or context.degree or "").strip()
    course = str(row.get("curso_academico") or row.get("curso_lote") or context.where_course or "").strip()
    if not (code or name):
        return None
    entity: dict[str, Any] = {
        "codigo": code,
        "nombre": name,
        "titulacion_nombre": degree,
    }
    if course:
        entity["curso_academico"] = course
    return entity


def _selected_entities_from_result(result: ToolResult) -> list[dict[str, Any]]:
    raw = result.data.get("selected_entities") if isinstance(result.data, dict) else None
    if isinstance(raw, list):
        return [dict(item) for item in raw if isinstance(item, dict)]
    return []


def _logical_entity_key(item: dict[str, Any]) -> tuple[str, str, str]:
    code = str(item.get("codigo") or item.get("codigo_asignatura") or "").strip()
    name = normalize_text(str(item.get("nombre") or item.get("nombre_asignatura") or ""))
    degree = normalize_text(str(item.get("titulacion_nombre") or item.get("titulacion") or ""))
    return (code, name, degree)


def _single_logical_entity(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [dict(item) for item in items if isinstance(item, dict)]
    keys = {_logical_entity_key(item) for item in candidates if any(_logical_entity_key(item))}
    if len(keys) == 1 and candidates:
        return candidates[0]
    return None


def _dedupe_logical_entities(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in items:
        key = _logical_entity_key(item)
        if key in seen:
            continue
        seen.add(key)
        result.append(dict(item))
    return result


def _unresolved_subject_result(
    tool: str,
    intent: str,
    mentions: list[dict[str, Any]],
    *,
    context: ToolContext | None = None,
    requested_courses: tuple[str, ...] = (),
) -> ToolResult:
    labels = [str(item.get("text") or item.get("normalized") or "asignatura").strip() for item in mentions]
    labels = [item for item in labels if item]
    missing = labels or ["asignatura"]
    alternatives = _course_alternatives_for_unresolved_subject(context) if context else []
    if alternatives and context and context.where_course:
        courses = sorted({str(item.get("curso_academico") or "") for item in alternatives if item.get("curso_academico")})
        subject_names = sorted({str(item.get("nombre") or item.get("nombre_asignatura") or "") for item in alternatives if item.get("nombre") or item.get("nombre_asignatura")})
        subject_text = subject_names[0] if len(subject_names) == 1 else ", ".join(missing)
        course_text = ", ".join(courses[:6])
        summary = (
            f"No encuentro {subject_text} en el curso academico {context.where_course}. "
            f"Si aparece en otros cursos cargados: {course_text}."
        )
    else:
        summary = "No se encontro una entidad academica compatible con: " + ", ".join(missing)
    course_payload = _course_coverage_payload(requested_courses, set(), list(requested_courses))
    return ToolResult(
        tool=tool,
        status="partial",
        summary=summary,
        result_type="insufficient",
        intent=intent,  # type: ignore[arg-type]
        data={"unresolved_mentions": mentions, "course_alternatives": alternatives, **course_payload},
        quality="none",
        missing=missing,
        warnings=[summary],
        coverage="insufficient",
    )


def _course_alternatives_for_unresolved_subject(context: ToolContext | None) -> list[dict[str, Any]]:
    if not context or not context.where_course:
        return []
    try:
        resolved = resolve_academic_entities(context.question, academic_course=None, manifest_path=context.manifest_path)
    except Exception:
        return []
    candidates = resolved.selected_candidates() or resolved.subject_candidates()
    alternatives: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for item in candidates:
        course = str(item.curso_academico or "").replace("/", "-")
        if not course or course == str(context.where_course).replace("/", "-"):
            continue
        key = (item.codigo, item.titulacion_nombre, course)
        if key in seen:
            continue
        seen.add(key)
        alternatives.append(
            {
                "codigo": item.codigo,
                "nombre": item.nombre,
                "titulacion_nombre": item.titulacion_nombre,
                "curso_academico": course,
                "score": item.score,
                "reason": item.reason,
            }
        )
    alternatives.sort(key=lambda item: (str(item.get("curso_academico") or ""), str(item.get("nombre") or "")))
    return alternatives[:12]


def _clarification_result(tool: str, intent: str, candidates: list[dict[str, Any]]) -> ToolResult:
    names = []
    for item in candidates[:6]:
        name = str(item.get("nombre") or item.get("nombre_asignatura") or "Asignatura")
        degree = str(item.get("titulacion_nombre") or "titulacion no indicada")
        code = str(item.get("codigo") or item.get("codigo_asignatura") or "")
        names.append(f"{name} ({degree}{', ' + code if code else ''})")
    return ToolResult(
        tool=tool,
        status="partial",
        summary="La asignatura aparece en varias titulaciones y hace falta aclaracion.",
        result_type="clarification",
        intent=intent,  # type: ignore[arg-type]
        data={"candidates": candidates, "message": "Necesito que elijas una titulacion para no mezclar resultados."},
        entities={"subject_candidates": candidates},
        quality="ambiguous",
        missing=["titulacion_nombre"],
        warnings=["Asignatura ambigua: " + "; ".join(names)],
        coverage="partial",
    )


def _normalize_tabular_row(row: dict[str, Any], tool: str) -> dict[str, Any]:
    if "codigo_asignatura" not in row and row.get("codigo"):
        row["codigo_asignatura"] = row.get("codigo")
    if "nombre_asignatura" not in row:
        row["nombre_asignatura"] = row.get("asignatura") or row.get("nombre")
    if "titulacion_nombre" not in row and row.get("titulacion"):
        row["titulacion_nombre"] = row.get("titulacion")
    if tool == "search_schedules":
        row.setdefault("tipo_dato", "horario")
    elif tool == "search_exams":
        row.setdefault("tipo_dato", "examen")
    return row


def _row_has_required_fields(row: dict[str, Any], tool: str) -> bool:
    if tool == "search_schedules":
        return bool(row.get("dia_semana") or row.get("hora_inicio") or row.get("hora_fin") or row.get("aula"))
    if tool == "search_exams":
        return bool(row.get("dia") or row.get("fecha") or row.get("fecha_cierre") or row.get("convocatoria"))
    if tool in {"search_calendar", "search_calendar_events", "count_calendar_events"}:
        return bool(
            row.get("fecha")
            or row.get("fecha_cierre")
            or row.get("fecha_ini")
            or row.get("fecha_inicio")
            or row.get("dia_num")
            or row.get("mes_texto")
            or row.get("convocatoria")
            or row.get("detalle")
            or row.get("total")
            or row.get("dias")
            or row.get("num")
        )
    return True


def _row_matches_subject(row: dict[str, Any], selected: dict[str, Any]) -> bool:
    selected_code = normalize_text(str(selected.get("codigo") or selected.get("codigo_asignatura") or ""))
    selected_name = normalize_text(str(selected.get("nombre") or selected.get("nombre_asignatura") or ""))
    selected_degree = str(selected.get("titulacion_nombre") or "")
    row_code = normalize_text(str(row.get("codigo") or row.get("codigo_asignatura") or ""))
    row_name = normalize_text(str(row.get("asignatura") or row.get("nombre") or row.get("nombre_asignatura") or ""))
    row_degree = str(row.get("titulacion") or row.get("titulacion_nombre") or "")
    code_ok = bool(selected_code and row_code and selected_code == row_code)
    name_ok = bool(selected_name and row_name and (selected_name == row_name or selected_name in row_name or row_name in selected_name))
    degree_ok = not selected_degree or not row_degree or _degree_matches(row_degree, selected_degree)
    return (code_ok or name_ok) and degree_ok


def _degree_key(value: str) -> str:
    text = normalize_text(value)
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"\b20\d{2}\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _degree_matches(candidate: str, expected: str) -> bool:
    cand = _degree_key(candidate)
    exp = _degree_key(expected)
    if "ingenieria minera" in cand and "explotacion de minas y recursos energeticos" in exp:
        return True
    if "explotacion de minas y recursos energeticos" in cand and "ingenieria minera" in exp:
        return True
    return bool(cand and exp and (cand == exp or cand in exp or exp in cand))


def _infer_degree_from_candidates(question: str, candidates: list[dict[str, Any]]) -> str | None:
    q = _degree_key(question)
    if not q:
        return None
    degrees = []
    seen = set()
    for item in candidates:
        degree = str(item.get("titulacion_nombre") or "")
        key = _degree_key(degree)
        if key and key not in seen:
            degrees.append((degree, key))
            seen.add(key)
    matches = [degree for degree, key in degrees if key in q or all(token in q for token in key.split()[-2:])]
    if len(matches) == 1:
        return matches[0]
    # Common degree mention without the parenthetical year present in metadata.
    if "ingenieria informatica" in q:
        filtered = [degree for degree, key in degrees if "ingenieria informatica" in key]
        if len(filtered) == 1:
            return filtered[0]
    return None


def _multi_entity_candidates(question: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not _looks_multi_entity_question(question):
        return []
    unique: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for item in candidates:
        name = normalize_text(str(item.get("nombre") or ""))
        if not name or name in seen_names:
            continue
        if _candidate_name_appears(question, name):
            unique.append(dict(item))
            seen_names.add(name)
    return unique if len(unique) >= 2 else []


def _looks_multi_entity_question(question: str) -> bool:
    normalized = normalize_text(question)
    tokens = set(normalized.split())
    return (
        normalized.startswith("compara ")
        or " compara " in f" {normalized} "
        or " y " in f" {normalized} "
        or " entre " in f" {normalized} "
        or bool(tokens & {"diferencia", "diferencias", "compara", "comparar", "comparame"})
    )


def _single_selected_entity_absorbs_conjunction(question: str, selected: dict[str, Any]) -> bool:
    name = normalize_text(str(selected.get("nombre") or selected.get("nombre_asignatura") or ""))
    if not name or not (" y " in f" {name} " or " e " in f" {name} "):
        return False
    return _candidate_name_appears(question, name)


def _candidate_name_appears(question: str, candidate_name: str) -> bool:
    q = normalize_text(question)
    name = normalize_text(candidate_name)
    if name and name in q:
        return True
    tokens = [token for token in name.split() if len(token) > 3]
    return bool(tokens and all(token in q for token in tokens[:3]))


def _metadata_matches_subject(metadata: dict[str, Any], selected: dict[str, Any]) -> bool:
    return _row_matches_subject(
        {
            "codigo_asignatura": metadata.get("codigo_asignatura"),
            "nombre_asignatura": metadata.get("nombre_asignatura"),
            "titulacion_nombre": metadata.get("titulacion_nombre"),
        },
        selected,
    )


def _dedupe_evidence(evidence: list[Evidence]) -> list[Evidence]:
    deduped: list[Evidence] = []
    seen: set[tuple[str, str, str]] = set()
    for item in evidence:
        key = (
            str(item.metadata.get("curso_academico") or ""),
            str(item.metadata.get("codigo_asignatura") or ""),
            str(item.metadata.get("seccion") or item.title),
            item.text[:180],
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _infer_guide_intent(query: str, *, document_type: str | None) -> str:
    if document_type is None:
        return "policy"
    tokens = set(tokenize(query))
    normalized = normalize_text(query)
    if tokens & {"metodologia", "metodologias", "metodo", "metodos"}:
        return "methodology"
    if tokens & {"profesor", "profesores", "profesorado", "imparte", "imparten", "impartieron", "coordinador"} and not (
        tokens & {"bibliografia", "evaluacion", "competencias", "metodologia", "temario", "contenido", "contenidos"}
    ):
        return "professors"
    if tokens & {"evaluacion", "evalua", "evaluar", "practicas", "examen", "continua", "minima", "minimo", "unica", "final", "peso", "media", "condicion", "condiciones"}:
        return "evaluation"
    if "hacer media" in normalized or "nota minima" in normalized or "convocatoria ii" in normalized:
        return "evaluation"
    if "bibliografia" in tokens:
        return "bibliography"
    if tokens & {"competencia", "competencias"}:
        return "competencies"
    if tokens & {"temario", "contenido", "contenidos", "parte", "incluye"}:
        return "contents"
    if tokens & {"recomienda", "recomendaciones", "previas", "antes"}:
        return "recommendations"
    if tokens & {"matlab", "software", "herramienta", "herramientas", "movil", "moviles"} or "software" in normalized:
        return "software_tools"
    return "general"


def _expand_semantic_query(query: str, intent: str, selected: dict[str, Any] | None) -> str:
    subject = str((selected or {}).get("nombre") or (selected or {}).get("nombre_asignatura") or "").strip()
    expansions = {
        "professors": "profesorado docentes coordinador profesor responsable guia docente",
        "evaluation": "sistema de evaluacion criterios evaluacion practicas examen evaluacion continua",
        "bibliography": "bibliografia basica complementaria referencias",
        "competencies": "competencias resultados aprendizaje",
        "contents": "temario contenidos programa",
        "methodology": "metodologia docente actividades formativas",
        "recommendations": "recomendaciones conocimientos previos antes de cursar",
        "software_tools": "software herramientas MATLAB programas",
    }
    parts = [query]
    if subject:
        parts.append(subject)
    if intent == "deadline_policy":
        hints = _deadline_query_hints(query)
        parts.append("plazos de interes procedimiento solicitud tramite")
        parts.extend(hints)
        return " ".join(part for part in parts if part)
    if intent in expansions:
        parts.append(expansions[intent])
    return " ".join(parts)


def _prior_rows(context: ToolContext) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for result in context.prior_results.values():
        for row in result.rows:
            key = tuple(sorted((str(k), str(v)) for k, v in row.items() if v not in (None, "")))
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
    return rows


def _prior_evidence(context: ToolContext) -> list[Evidence]:
    evidence: list[Evidence] = []
    for result in context.prior_results.values():
        evidence.extend(result.evidence)
    return evidence


def _prior_signals(context: ToolContext) -> list[dict[str, Any]]:
    signals: list[dict[str, Any]] = []
    for result in context.prior_results.values():
        raw = result.data.get("signals") if isinstance(result.data, dict) else None
        if isinstance(raw, list):
            signals.extend(item for item in raw if isinstance(item, dict))
    return signals


def _compact_row(row: dict[str, Any]) -> str:
    keys = ("curso_academico", "nombre_asignatura", "asignatura", "nombre", "convocatoria", "fecha", "dia", "mes", "hora", "dia_semana", "hora_inicio", "hora_fin", "turno", "aula")
    parts = [f"{key}: {row[key]}" for key in keys if row.get(key) not in (None, "")]
    return ", ".join(parts)


def _preview_text(text: str, *, limit: int = 240) -> str:
    clean = " ".join(text.split())
    return clean[: limit - 3].rstrip() + "..." if len(clean) > limit else clean


def _rank_key_from_question(question: str) -> str:
    normalized = normalize_text(question)
    if "fecha" in normalized or "examen" in normalized:
        return "date"
    if "hora" in normalized:
        return "time"
    if "practicas" in normalized:
        return "practice_weight"
    return "subject"


def _rank_value(row: dict[str, Any], key: str) -> tuple[str, str]:
    if key == "date":
        return (str(row.get("mes") or row.get("date") or row.get("fecha") or ""), str(row.get("dia") or ""))
    if key == "time":
        return (str(row.get("hora_inicio") or row.get("hora") or ""), str(row.get("nombre_asignatura") or row.get("asignatura") or row.get("nombre") or ""))
    return (str(row.get(key) or row.get("nombre_asignatura") or row.get("asignatura") or row.get("nombre") or ""), "")
