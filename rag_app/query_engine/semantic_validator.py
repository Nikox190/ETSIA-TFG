from __future__ import annotations

import re
from dataclasses import dataclass

from rag_app.academic_course_comparison import looks_entity_only_comparison
from rag_app.basic_answers import answer_basic_question
from rag_app.query_engine.models import EngineRequest, QueryPlan
from rag_app.router import is_deadline_query
from rag_app.text_utils import normalize_text, tokenize


@dataclass(slots=True, frozen=True)
class SemanticValidationResult:
    replacement_reason: str | None = None


class PlanSemanticValidator:
    def validate(self, plan: QueryPlan, request: EngineRequest) -> SemanticValidationResult:
        normalized = normalize_text(request.question)
        tokens = set(tokenize(request.question))
        tools = {step.tool for step in plan.steps}
        intents = _hybrid_intents(tokens, normalized)
        is_hybrid = len(intents) >= 2
        static = _looks_static(request.question)
        if static and "answer_static_app_info" not in tools:
            return SemanticValidationResult("La pregunta es estatica y no debe recuperar guias ni tablas.")
        if static:
            return SemanticValidationResult()
        if not static and "answer_static_app_info" in tools and _needs_academic_data(tokens, normalized):
            return SemanticValidationResult("El plan usa respuesta estatica para una pregunta academica real.")
        deadline_policy = _needs_deadline_policy(tokens, normalized)
        if deadline_policy and "answer_unsupported_comparison" in tools:
            return SemanticValidationResult("Las comparaciones internas de plazos deben recuperarse desde PlazosInteres.")
        if deadline_policy and "search_policy" not in tools:
            return SemanticValidationResult("Las consultas de PlazosInteres deben usar search_policy.")
        if deadline_policy and tools & {
            "search_guides",
            "get_subject_professors",
            "list_titulaciones",
            "search_exams",
            "search_related_subjects",
            "search_schedules",
            "search_calendar_events",
            "count_calendar_events",
            "list_subjects",
            "count_subjects",
            "resolve_entities",
        }:
            return SemanticValidationResult("El plan envia PlazosInteres a otra familia de herramientas.")
        if looks_entity_only_comparison(request.question):
            if tools == {"answer_unsupported_comparison"}:
                return SemanticValidationResult()
            return SemanticValidationResult("Las comparaciones entre busquedas distintas no deben recuperar datos academicos.")
        if _looks_current_course(tokens, normalized) and "get_current_academic_context" not in tools:
            return SemanticValidationResult("Falta herramienta de curso academico activo.")
        if _looks_titulaciones(tokens, normalized) and "list_titulaciones" not in tools:
            return SemanticValidationResult("Las titulaciones deben consultarse con list_titulaciones.")
        calendar = _needs_calendar(tokens, normalized)
        if calendar and not tools & {"search_calendar_events", "count_calendar_events"}:
            return SemanticValidationResult("Las consultas de calendario deben usar herramientas de calendario.")
        if calendar and not is_hybrid and tools & {"search_schedules", "search_exams", "list_titulaciones", "search_guides", "search_policy"}:
            return SemanticValidationResult("El plan envia calendario a otra familia de herramientas.")
        guide_intent = _guide_intent(tokens, normalized)
        if guide_intent and "search_guides" not in tools:
            return SemanticValidationResult("Las consultas de guia docente deben usar search_guides.")
        guide_allowed_tools = {"search_guides", "resolve_entities", "verify_coverage", "compare", "aggregate", "rank"}
        if "exam" in intents:
            guide_allowed_tools.add("search_exams")
        if "schedule" in intents:
            guide_allowed_tools.add("search_schedules")
        if "calendar" in intents:
            guide_allowed_tools.update({"search_calendar_events", "count_calendar_events"})
        if "professors" in intents:
            guide_allowed_tools.add("get_subject_professors")
        if guide_intent and (tools - guide_allowed_tools):
            return SemanticValidationResult("El plan envia una pregunta de guia docente a otra familia de herramientas.")
        if _needs_exam(tokens, normalized) and "search_exams" not in tools:
            return SemanticValidationResult("Las consultas de examenes y convocatorias deben usar search_exams.")
        if _needs_exam(tokens, normalized) and not is_hybrid and tools & {"get_subject_professors", "list_subjects", "search_schedules", "search_guides"}:
            return SemanticValidationResult("El plan responde con otra herramienta a una pregunta de examenes.")
        if _needs_schedule(tokens, normalized) and "search_schedules" not in tools:
            return SemanticValidationResult("Las consultas de horario, aula, dias, horas o turnos deben usar search_schedules.")
        if _needs_schedule(tokens, normalized) and not is_hybrid and tools & {"get_subject_professors", "search_guides"}:
            return SemanticValidationResult("El plan responde con profesorado o guias a una pregunta de horario/aula.")
        if _needs_count_subjects(tokens, normalized) and not tools & {"count_subjects", "list_subjects", "search_exams", "search_schedules"}:
            return SemanticValidationResult("Falta recuperar o contar el conjunto de asignaturas.")
        if _needs_count_subjects(tokens, normalized) and "get_subject_professors" in tools:
            return SemanticValidationResult("El plan envia un conteo de asignaturas a profesorado.")
        if _needs_list_subjects(tokens, normalized) and "search_subjects" in tools:
            return SemanticValidationResult("El plan usa search_subjects generico en lugar de herramientas tabulares especificas.")
        if _needs_plain_subject_listing(tokens, normalized) and "search_related_subjects" in tools:
            return SemanticValidationResult("La pregunta pide asignaturas por curso, no una busqueda tematica.")
        if _needs_plain_subject_listing(tokens, normalized) and "get_subject_professors" in tools:
            return SemanticValidationResult("La pregunta pide listar asignaturas, no profesorado.")
        if _needs_related_subjects(tokens, normalized) and "search_related_subjects" not in tools:
            return SemanticValidationResult("Las asignaturas relacionadas deben buscarse con search_related_subjects.")
        if _needs_professors(tokens, normalized) and "get_subject_professors" not in tools:
            return SemanticValidationResult("Las consultas de profesorado deben usar get_subject_professors.")
        if guide_intent and "search_exams" in tools and "search_guides" not in tools and not _also_needs_exam(tokens, normalized):
            return SemanticValidationResult("El plan usa examenes para una pregunta de guia docente.")
        if is_hybrid or _needs_hybrid(tokens, normalized):
            missing = []
            if "exam" in intents and "search_exams" not in tools:
                missing.append("examenes")
            if "schedule" in intents and "search_schedules" not in tools:
                missing.append("horarios")
            if "guide" in intents and "search_guides" not in tools:
                missing.append("guias")
            if "professors" in intents and "get_subject_professors" not in tools:
                missing.append("profesorado")
            if "calendar" in intents and not tools & {"search_calendar_events", "count_calendar_events"}:
                missing.append("calendario")
            if missing:
                return SemanticValidationResult("El plan hibrido no cubre: " + ", ".join(missing))
        return SemanticValidationResult()


def _looks_static(question: str) -> bool:
    return answer_basic_question(question) is not None


def _needs_academic_data(tokens: set[str], normalized: str) -> bool:
    return bool(tokens & {"evaluacion", "examen", "horario", "aula", "profesor", "profesores", "profesorado", "coordinador", "coordinadora", "coordinadores", "coordina", "bibliografia", "competencias", "matlab", "asignaturas"}) or "guia" in normalized


def _looks_current_course(tokens: set[str], normalized: str) -> bool:
    return "curso academico actual" in normalized or ("curso" in tokens and "actual" in tokens)


def _looks_titulaciones(tokens: set[str], normalized: str) -> bool:
    if _needs_deadline_policy(tokens, normalized):
        return False
    return bool(tokens & {"titulacion", "titulaciones", "grados"} or "que grados" in normalized) and not bool(tokens & {"asignatura", "asignaturas", "examen", "horario", "evaluacion", "competencias", "bibliografia"})


def _needs_calendar(tokens: set[str], normalized: str) -> bool:
    if _needs_policy(tokens, normalized):
        return False
    return (
        bool(tokens & {"actas", "calendario", "festivos", "festivo", "lectivos", "lectivo", "tfe", "tfg", "tfm", "especial", "especiales"})
        or "cierre de actas" in normalized
        or "dias no lectivos" in normalized
        or "dias especiales" in normalized
    )


def _needs_policy(tokens: set[str], normalized: str) -> bool:
    if _is_calendar_closure_query(tokens, normalized) or _is_calendar_day_query(tokens, normalized):
        return False
    if _is_calendar_tfe_query(tokens, normalized) and not _has_policy_detail(tokens):
        return False
    return bool(tokens & {"matricula", "solicitud", "adaptacion", "anulacion", "movilidad", "compensacion", "normativa", "reglamento"}) or any(
        phrase in normalized
        for phrase in (
            "cambio de grupo",
            "convocatoria ordinaria iii",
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


def _needs_count_subjects(tokens: set[str], normalized: str) -> bool:
    return bool(tokens & {"cuantas", "cuantos", "porcentaje"}) and "asignatura" in normalized


def _needs_list_subjects(tokens: set[str], normalized: str) -> bool:
    return "asignatura" in normalized and bool(tokens & {"lista", "dime", "cuales", "que", "relacionadas", "relacionados"})


def _needs_related_subjects(tokens: set[str], normalized: str) -> bool:
    return "asignatura" in normalized and (
        bool(tokens & {"relacionada", "relacionadas", "relacionado", "relacionados", "sobre"})
        or "relacionadas con" in normalized
        or "relacionados con" in normalized
    )


def _needs_plain_subject_listing(tokens: set[str], normalized: str) -> bool:
    if not _needs_list_subjects(tokens, normalized) or _needs_related_subjects(tokens, normalized):
        return False
    return bool(tokens & {"primero", "primer", "segundo", "tercero", "tercer", "cuarto", "quinto", "curso", "cuatrimestre"})


def _guide_intent(tokens: set[str], normalized: str) -> bool:
    return bool(
        tokens
        & {
            "evaluacion",
            "evalua",
            "practicas",
            "competencias",
            "bibliografia",
            "temario",
            "contenido",
            "contenidos",
            "metodologia",
            "metodologias",
            "matlab",
            "software",
            "moviles",
            "movil",
            "minima",
            "minimo",
            "peso",
            "media",
            "condicion",
            "condiciones",
            "califican",
            "calificacion",
            "parte",
            "incluye",
        }
    ) or any(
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


def _needs_professors(tokens: set[str], normalized: str) -> bool:
    if _looks_titulaciones(tokens, normalized):
        return False
    if _guide_intent(tokens, normalized):
        return False
    if _needs_exam(tokens, normalized):
        return False
    if _needs_schedule(tokens, normalized):
        return False
    return (
        bool(tokens & {"profesor", "profesores", "profesorado", "docente", "docentes", "coordinador", "coordinadora", "coordinadores", "coordina", "departamento", "departamentos"})
        or "quien da" in normalized
        or "quien imparte" in normalized
        or "quien coordina" in normalized
        or "quien es el coordinador" in normalized
        or "quien es la coordinadora" in normalized
    )


def _also_needs_exam(tokens: set[str], normalized: str) -> bool:
    if _guide_intent(tokens, normalized) and not _has_official_exam_request(normalized):
        return False
    return bool(tokens & {"examen", "examenes", "junio", "febrero", "septiembre", "convocatoria"})


def _needs_exam(tokens: set[str], normalized: str) -> bool:
    if _needs_calendar(tokens, normalized):
        return False
    if _guide_intent(tokens, normalized) and not _has_official_exam_request(normalized):
        return False
    if tokens & {"plazo", "plazos", "solicitar", "solicitud", "matricula", "documentacion", "normativa", "reglamento"}:
        return False
    if tokens & {"examen", "examenes", "convocatoria", "convocatorias", "febrero", "junio", "julio", "noviembre", "diciembre"}:
        return True
    return "cuando me examino" in normalized or "fecha de examen" in normalized or "fechas de examenes" in normalized


def _hybrid_intents(tokens: set[str], normalized: str) -> set[str]:
    intents: set[str] = set()
    if _needs_calendar(tokens, normalized):
        intents.add("calendar")
    if _has_exam_request(tokens, normalized):
        intents.add("exam")
    if _has_schedule_request(tokens, normalized):
        intents.add("schedule")
    if _guide_intent(tokens, normalized):
        intents.add("guide")
    if _needs_professors(tokens, normalized) or _has_explicit_professor_request(tokens, normalized):
        intents.add("professors")
    return intents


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


def _has_exam_request(tokens: set[str], normalized: str) -> bool:
    if _needs_calendar(tokens, normalized):
        return False
    if "cuando podria examinarme" in normalized or "cuando podria examinar" in normalized:
        return True
    if _guide_intent(tokens, normalized) and not _has_official_exam_request(normalized):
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
    if tokens & {"convocatoria", "convocatorias", "junio", "febrero", "julio", "septiembre", "noviembre", "diciembre"} and not _guide_intent(tokens, normalized):
        return True
    return False


def _needs_schedule(tokens: set[str], normalized: str) -> bool:
    if _needs_calendar(tokens, normalized):
        return False
    if _guide_intent(tokens, normalized) and not _has_schedule_request(tokens, normalized):
        return False
    if _needs_exam(tokens, normalized):
        return False
    if tokens & {"horario", "horarios", "aula", "aulas", "turno", "turnos", "lunes", "martes", "miercoles", "jueves", "viernes"}:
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


def _needs_hybrid(tokens: set[str], normalized: str) -> bool:
    return " y " in normalized or " con " in normalized or bool(tokens & {"compara", "comparar"})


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
