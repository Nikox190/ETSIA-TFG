from __future__ import annotations

# Construye filtros ChromaDB a partir de curso, asignatura, titulacion e intencion.
# Tambien genera aclaraciones cuando la entidad detectada es ambigua.
# Es el puente entre lenguaje natural y metadata del indice Chroma: document_type,
# curso_academico, codigo_asignatura y titulacion_nombre.

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_app.clarification import ClarificationOption, ClarificationRequest
from rag_app.course_filters import infer_course_filter, infer_requested_course_filter
from rag_app.entity_filters import EntityInference, infer_semantic_entities
from rag_app.router import is_deadline_query, is_document_policy_query


@dataclass(slots=True, frozen=True)
class SemanticFilterPlan:
    # where se pasa directo a ChromaSemanticRetriever.search; reasons se muestran
    # en respuestas de depuracion y ayudan al prompt LLM a entender restricciones.
    where: dict[str, object] | None
    reasons: list[str]
    clarification: ClarificationRequest | None = None


def build_semantic_where(
    *,
    question: str,
    course: str | None,
    codigo: str | None,
    titulacion: str | None,
    manifest_path: Path,
) -> tuple[dict[str, object] | None, list[str]]:
    # API legacy/simple para codigo que solo necesita where+reasons.
    plan = build_semantic_filter_plan(
        question=question,
        course=course,
        codigo=codigo,
        titulacion=titulacion,
        manifest_path=manifest_path,
    )
    return plan.where, plan.reasons


def build_semantic_filter_plan(
    *,
    question: str,
    course: str | None,
    codigo: str | None,
    titulacion: str | None,
    manifest_path: Path,
) -> SemanticFilterPlan:
    # Planificador completo usado por chat_service.py. Decide filtros de corpus,
    # entidades academicas y si hace falta pedir aclaracion antes de recuperar.
    filters: list[tuple[str, str | tuple[str, ...]]] = []
    reasons: list[str] = []
    # Plazos y normativa son corpus documentales separados de las guias docentes.
    if is_deadline_query(question):
        filters.append(("document_type", "plazo_interes"))
        reasons.append("Se filtro el corpus semantico a plazos de interes.")
        requested_course = course or infer_course_filter(question, manifest_path=manifest_path)
        # En plazos, si no se menciona curso se puede aplicar curso actual para
        # evitar mezclar plazos de anos distintos.
        if requested_course:
            filters.append(("curso_academico", requested_course))
            if course or infer_requested_course_filter(question, manifest_path=manifest_path):
                reasons.append("Se aplico el curso academico mencionado en la pregunta.")
            else:
                reasons.append("Se aplico el curso academico por defecto o inferido desde la pregunta.")
        return SemanticFilterPlan(where=compose_chroma_where(filters), reasons=reasons)

    if is_document_policy_query(question):
        filters.append(("document_type", "normativa"))
        reasons.append("Se filtro el corpus semantico a normativa.")
        requested_course = course or infer_requested_course_filter(question, manifest_path=manifest_path)
        # En normativa no se fuerza curso por defecto: muchas normas son estables
        # y filtrar por curso actual podria ocultar documentos generales.
        if requested_course:
            filters.append(("curso_academico", requested_course))
            reasons.append("Se aplico el curso academico mencionado en la pregunta.")
        return SemanticFilterPlan(where=compose_chroma_where(filters), reasons=reasons)

    if _explicit_guide_query(question):
        filters.append(("document_type", "guia_docente"))
        reasons.append("Se filtro el corpus semantico a guias docentes.")

    inferred_course = course or _infer_course_for_question(question, manifest_path=manifest_path)
    if inferred_course:
        filters.append(("curso_academico", inferred_course))
        if course:
            reasons.append("Se aplico el curso indicado manualmente.")
        else:
            reasons.append("Se aplico el curso academico por defecto o inferido desde la pregunta.")

    inferred_entities = infer_semantic_entities(
        question,
        academic_course=inferred_course,
        manifest_path=manifest_path,
    )
    # El filtro manual del usuario gana sobre la inferencia automatica.
    resolved_codigos = (codigo,) if codigo else inferred_entities.codigos_asignatura
    resolved_titulacion = titulacion or inferred_entities.titulacion_nombre
    clarification = _build_subject_clarification(
        question,
        inferred_entities,
        explicit_codigo=bool(codigo),
        explicit_titulacion=bool(titulacion),
    )
    if clarification:
        reasons.append("La asignatura detectada existe en varias titulaciones y hace falta aclaracion.")

    if resolved_codigos:
        filters.append(("codigo_asignatura", tuple(sorted(set(resolved_codigos)))))
        if codigo:
            reasons.append("Se aplico el codigo de asignatura indicado manualmente.")
        elif len(resolved_codigos) == 1:
            reasons.append("Se detecto automaticamente una asignatura compatible con la pregunta.")
        else:
            reasons.append("Se detectaron automaticamente varias asignaturas con el mismo nombre.")

    if resolved_titulacion:
        filters.append(("titulacion_nombre", resolved_titulacion))
        if titulacion:
            reasons.append("Se aplico la titulacion indicada manualmente.")
        else:
            reasons.append("Se detecto automaticamente una titulacion compatible con la pregunta.")

    return SemanticFilterPlan(
        where=compose_chroma_where(filters),
        reasons=reasons,
        clarification=clarification,
    )


def _build_subject_clarification(
    question: str,
    entities: EntityInference,
    *,
    explicit_codigo: bool,
    explicit_titulacion: bool,
) -> ClarificationRequest | None:
    # Solo pide aclaracion cuando el usuario no fijo codigo/titulacion y la
    # pregunta necesita contexto de una asignatura concreta.
    if explicit_codigo or explicit_titulacion or entities.titulacion_nombre:
        return None
    if not _needs_specific_subject_context(question):
        return None
    candidates = _unique_clarification_options(entities)
    if len({option.titulacion_nombre for option in candidates}) <= 1:
        return None
    subject_name = entities.nombre_asignatura or candidates[0].nombre_asignatura
    message = (
        f"He encontrado varias guias docentes para {subject_name}. "
        "Necesito que elijas una titulacion antes de responder."
    )
    return ClarificationRequest(
        kind="ambiguous_subject",
        question=question,
        message=message,
        options=tuple(candidates),
    )


def _unique_clarification_options(entities: EntityInference) -> list[ClarificationOption]:
    # Compacta candidatos repetidos antes de enviarlos al frontend.
    options: list[ClarificationOption] = []
    seen: set[tuple[str, str, str]] = set()
    for candidate in entities.subject_candidates:
        titulacion = candidate.titulacion_nombre.strip()
        if not titulacion:
            continue
        key = (candidate.codigo, titulacion, candidate.curso_academico or "")
        if key in seen:
            continue
        seen.add(key)
        options.append(
            ClarificationOption(
                codigo_asignatura=candidate.codigo,
                nombre_asignatura=candidate.nombre,
                titulacion_nombre=titulacion,
                curso_academico=candidate.curso_academico,
            )
        )
    return sorted(options, key=lambda item: (item.titulacion_nombre, item.codigo_asignatura))


def _explicit_guide_query(question: str) -> bool:
    # Fuerza document_type=guia_docente cuando el usuario menciona guia.
    normalized = _normalize_for_intent(question)
    return "guia" in normalized or "guia docente" in normalized


def _needs_specific_subject_context(question: str) -> bool:
    # Diferencia preguntas sobre "donde se imparte X" (pueden listar titulaciones)
    # de preguntas de contenido/evaluacion que requieren una guia concreta.
    normalized = _normalize_for_intent(question)
    if re.search(r"\b(que|cuales?)\s+(grados|titulaciones|carreras)\b.*\b(tienen|hay|imparten|ofertan)\b", normalized):
        return False
    if re.search(r"\b(donde|en que)\s+(grados|titulaciones|carreras)\b", normalized):
        return False
    semantic_markers = {
        "guia",
        "evalua",
        "evaluacion",
        "criterios",
        "nota",
        "minima",
        "practicas",
        "temario",
        "contenidos",
        "competencias",
        "bibliografia",
        "recomendaciones",
        "metodologia",
        "profesorado",
        "aprobar",
        "examen",
        "convocatoria",
        "informacion",
    }
    tokens = set(re.findall(r"[a-z0-9]+", normalized))
    return bool(tokens & semantic_markers)


def _infer_course_for_question(question: str, *, manifest_path: Path) -> str | None:
    if len(re.findall(r"\b20\d{2}\s*[-/]\s*(?:20)?\d{2}\b", _normalize_for_intent(question))) > 1:
        return None
    if _allows_multi_academic_course(question):
        return infer_requested_course_filter(question, manifest_path=manifest_path)
    return infer_course_filter(question, manifest_path=manifest_path)


def _allows_multi_academic_course(question: str) -> bool:
    normalized = _normalize_for_intent(question)
    explicit_courses = re.findall(r"\b20\d{2}\s*[-/]\s*(?:20)?\d{2}\b", normalized)
    if len(explicit_courses) > 1:
        return True
    return any(
        marker in normalized
        for marker in (
            "compara",
            "comparar",
            "comparame",
            "diferencia",
            "diferencias",
            "historico",
            "historica",
            "historial",
            "varios anos",
            "varios cursos",
            "cursos anteriores",
            "anos anteriores",
        )
    )


def _normalize_for_intent(value: str) -> str:
    import unicodedata

    text = unicodedata.normalize("NFKD", value.lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", text).strip()


def compose_chroma_where(filters: list[tuple[str, str | tuple[str, ...]]]) -> dict[str, Any] | None:
    # Chroma acepta condiciones simples o combinadas con $and/$or.
    if not filters:
        return None
    conditions = [_filter_condition(key, value) for key, value in filters]
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _filter_condition(key: str, value: str | tuple[str, ...]) -> dict[str, Any]:
    # Multiples codigos de asignatura se expresan como OR para cubrir asignaturas
    # con el mismo nombre en varias titulaciones.
    if isinstance(value, tuple):
        unique_values = tuple(dict.fromkeys(item for item in value if item))
        if len(unique_values) == 1:
            return {key: unique_values[0]}
        return {"$or": [{key: item} for item in unique_values]}
    return {key: value}
