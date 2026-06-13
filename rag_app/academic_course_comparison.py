from __future__ import annotations

import re

from rag_app.text_utils import normalize_text, tokenize


UNSUPPORTED_COMPARISON_MESSAGE = "Las comparaciones solo se permiten sobre una misma búsqueda en distintos cursos académicos; no sobre búsquedas distintas."


def extract_academic_courses(question: str) -> tuple[str, ...]:
    courses: list[str] = []
    for match in re.finditer(r"\b(20\d{2})\s*(?:[-/]\s*|\s+)((?:20)?\d{2})\b", str(question or "")):
        start = int(match.group(1))
        end_part = match.group(2)
        end = int(end_part) if len(end_part) == 4 else 2000 + int(end_part)
        if end != start + 1:
            continue
        course = f"{start}-{end}"
        if course not in courses:
            courses.append(course)
    return tuple(courses)


def looks_academic_course_comparison(question: str) -> bool:
    normalized = normalize_text(question)
    tokens = set(tokenize(question))
    if len(extract_academic_courses(question)) >= 2:
        return True
    if looks_entity_only_comparison(question):
        return False
    temporal_markers = (
        "todos los cursos",
        "los tres cursos",
        "tres cursos",
        "varios cursos",
        "cursos disponibles",
        "cursos academicos",
        "cursos cargados",
        "cursos anteriores",
        "anos anteriores",
        "curso anterior",
        "curso pasado",
        "cursos almacenados",
        "historico",
        "historica",
        "historial",
        "ha cambiado",
        "han cambiado",
        "que ha cambiado",
        "que cambio",
        "cambiado",
        "cambiaron",
        "cambios",
        "evolucionado",
        "evolucion",
        "a lo largo de los cursos",
        "desde el primer curso almacenado",
    )
    if any(marker in normalized for marker in temporal_markers):
        return True
    return bool(tokens & {"compara", "comparar", "comparame"} and tokens & {"curso", "cursos"})


def looks_entity_only_comparison(question: str) -> bool:
    normalized = normalize_text(question)
    if len(extract_academic_courses(question)) >= 2:
        return False
    temporal_terms = (
        "todos los cursos",
        "tres cursos",
        "cursos disponibles",
        "cursos academicos",
        "cursos cargados",
        "cursos almacenados",
        "a lo largo de los cursos",
        "desde el primer curso almacenado",
        "ha cambiado",
        "evolucion",
        "evolucionado",
    )
    if any(term in normalized for term in temporal_terms):
        return False
    padded = f" {normalized} "
    has_distinct_connector = any(connector in padded for connector in (" y ", " e ", " con "))
    return bool(re.search(r"\b(compara|comparar|comparame|diferencias?)\b", normalized) and has_distinct_connector)


def course_comparison_inputs(question: str) -> dict[str, object]:
    courses = extract_academic_courses(question)
    if courses:
        return {"academic_courses": list(courses), "comparison_axis": "academic_course"}
    return {"course_scope": "all_available", "comparison_axis": "academic_course"}


def strip_academic_course_comparison_noise(question: str) -> str:
    value = normalize_text(question)
    course_pattern = r"20\d{2}\s*(?:[-/]\s*|\s+)(?:20)?\d{2}"
    value = re.sub(rf"\bentre\s+{course_pattern}(?:\s*(?:,|y|e|a|hasta|al|entre)\s*{course_pattern})*", " ", value)
    value = re.sub(rf"\b{course_pattern}\b", " ", value)
    patterns = (
        r"\bdesde\s+el\s+primer\s+curso\s+almacenado\b",
        r"\ba\s+lo\s+largo\s+de\s+los\s+cursos\b",
        r"\ben\s+todos\s+los\s+cursos(?:\s+(?:disponibles|academicos|cargados))?\b",
        r"\bentre\s+todos\s+los\s+cursos(?:\s+(?:disponibles|academicos|cargados))?\b",
        r"\ben\s+los\s+tres\s+cursos(?:\s+(?:academicos|disponibles|cargados))?\b",
        r"\bentre\s+los\s+tres\s+cursos(?:\s+(?:academicos|disponibles|cargados))?\b",
        r"\ben\s+los\s+cursos(?:\s+(?:academicos|disponibles|cargados|anteriores))?(?:\s+cargados)?\b",
        r"\bentre\s+los\s+cursos(?:\s+(?:academicos|disponibles|cargados|anteriores))?(?:\s+cargados)?\b",
        r"\btodos\s+los\s+cursos(?:\s+(?:disponibles|academicos|cargados))?\b",
        r"\blos\s+tres\s+cursos(?:\s+(?:academicos|disponibles|cargados))?\b",
        r"\bcursos\s+(?:academicos|disponibles|cargados|anteriores)(?:\s+cargados)?\b",
    )
    for pattern in patterns:
        value = re.sub(pattern, " ", value)
    prefixes = (
        r"^\s*como\s+han\s+evolucionado\s+",
        r"^\s*como\s+ha\s+evolucionado\s+",
        r"^\s*como\s+han\s+cambiado\s+",
        r"^\s*como\s+ha\s+cambiado\s+",
        r"^\s*que\s+cambios\s+hay\s+en\s+",
        r"^\s*que\s+cambios\s+hay\s+",
        r"^\s*que\s+ha\s+cambiado\s+en\s+",
        r"^\s*que\s+ha\s+cambiado\s+",
        r"^\s*dime\s+las?\s+diferencias?\s+de\s+",
        r"^\s*dime\s+las?\s+diferencias?\s+en\s+",
        r"^\s*que\s+diferencias?\s+hay\s+en\s+",
        r"^\s*compara\s+",
        r"^\s*comparame\s+",
    )
    for pattern in prefixes:
        value = re.sub(pattern, "", value)
    value = re.sub(
        r"^\s*(?:la|las|el|los)?\s*"
        r"(?:evaluacion(?:\s+unica\s+final)?|criterios\s+de\s+evaluacion|"
        r"bibliografia(?:\s+(?:basica|recomendada|complementaria))?|"
        r"metodologia(?:\s+docente)?|metodologias(?:\s+docentes)?|"
        r"guia(?:\s+docente)?(?:\s+completa)?|guias(?:\s+docentes)?|"
        r"contenidos?|temario|profesorado|profesores|coordinador(?:a)?|"
        r"horarios?|aulas?|convocatorias?|examenes?|fecha\s+de\s+examen|aula\s+de\s+examen)"
        r"\s+(?:de|del|en|para|sobre)\s+",
        "",
        value,
    )
    value = re.sub(
        r"\s+en\s+(?:profesorado|profesores|evaluacion|bibliografia|metodologia|temario|contenidos?|"
        r"guia(?:\s+docente)?|horario|horarios|examen|examenes|convocatorias?|practicas)"
        r"(?:(?:\s+y\s+|\s+)(?:profesorado|profesores|evaluacion|bibliografia|metodologia|temario|contenidos?|"
        r"guia(?:\s+docente)?|horario|horarios|examen|examenes|convocatorias?|practicas))*\s*$",
        " ",
        value,
    )
    value = re.sub(r"\b(?:a|hasta|al)\s*$", " ", value)
    return re.sub(r"\s+", " ", value).strip()
